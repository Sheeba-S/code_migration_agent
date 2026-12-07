"""General-purpose behavioral parity testing harness for Py2Go migrations."""

from __future__ import annotations

import json
import re
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

PROM_SAMPLE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?|NaN|[+-]?Inf)"
)


@dataclass(frozen=True)
class ParityCaseResult:
    """Comparison result for a single behavioral test case."""

    case_id: str
    description: str
    status: str  # passed | failed | skipped_go_unavailable | python_only_passed
    python_status_code: int | None = None
    go_status_code: int | None = None
    python_metrics_count: int = 0
    go_metrics_count: int = 0
    missing_in_go: list[str] = field(default_factory=list)
    extra_in_go: list[str] = field(default_factory=list)
    mismatched_values: list[str] = field(default_factory=list)
    notes: str = ""


@dataclass
class ParityReport:
    """Aggregated behavioral parity report comparing Python and Go outputs."""

    fixture_name: str
    fixture_path: str
    overall_status: str  # passed | failed | partial | python_verified_go_skipped
    python_executed: bool
    go_executed: bool
    cases: list[ParityCaseResult] = field(default_factory=list)
    notes: str = ""


def parse_prometheus_metrics(text: str) -> dict[str, list[dict[str, Any]]]:
    """Parse Prometheus text exposition format into ``{metric_name: [{labels, value}]}``."""
    metrics: dict[str, list[dict[str, Any]]] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = PROM_SAMPLE_RE.match(line)
        if not match:
            continue
        name, labels_str, val_str = match.groups()
        labels: dict[str, str] = {}
        if labels_str:
            for pair in re.findall(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"]*)"', labels_str):
                labels[pair[0]] = pair[1]
        try:
            value: float | str = float(val_str)
        except ValueError:
            value = val_str
        metrics.setdefault(name, []).append({"labels": labels, "value": value})
    return metrics


def compare_prometheus_outputs(
    python_body: str,
    go_body: str,
    *,
    expected_metrics: list[str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Compare parsed Prometheus metric names and values between Python and Go."""
    py_metrics = parse_prometheus_metrics(python_body)
    go_metrics = parse_prometheus_metrics(go_body)

    py_names = set(py_metrics.keys())
    go_names = set(go_metrics.keys())

    if expected_metrics:
        missing_in_go = sorted(m for m in expected_metrics if m not in go_names)
    else:
        missing_in_go = sorted(py_names - go_names)
    extra_in_go = sorted(go_names - py_names)

    mismatched: list[str] = []
    for name in sorted(py_names & go_names):
        py_vals = sorted(
            (tuple(sorted(item["labels"].items())), item["value"])
            for item in py_metrics[name]
        )
        go_vals = sorted(
            (tuple(sorted(item["labels"].items())), item["value"])
            for item in go_metrics[name]
        )
        if len(py_vals) != len(go_vals):
            mismatched.append(
                f"{name}: sample count differs (py={len(py_vals)}, go={len(go_vals)})"
            )
            continue
        for (py_lbl, py_v), (go_lbl, go_v) in zip(py_vals, go_vals):
            if py_lbl != go_lbl:
                mismatched.append(f"{name}: label mismatch {py_lbl} vs {go_lbl}")
                break
            if isinstance(py_v, float) and isinstance(go_v, float):
                if abs(py_v - go_v) > 1e-6:
                    mismatched.append(f"{name}{dict(py_lbl)}: {py_v} vs {go_v}")
                    break

    return missing_in_go, extra_in_go, mismatched


def find_free_port() -> int:
    """Reserve and return an available localhost TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class MockUpstreamServer:
    """Lightweight JSON/text HTTP mock server driven by fixture endpoint definitions."""

    def __init__(self, endpoints: dict[str, dict[str, Any]]) -> None:
        self.endpoints = endpoints
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def __enter__(self) -> MockUpstreamServer:
        endpoints = self.endpoints

        class FixtureHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                path_only = self.path.split("?", 1)[0]
                spec = endpoints.get(self.path) or endpoints.get(path_only)
                if spec is None:
                    self.send_response(404)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"error":"fixture endpoint not found"}')
                    return

                status = int(spec.get("status", 200))
                body = spec.get("body", {})
                payload = (
                    body.encode("utf-8")
                    if isinstance(body, str)
                    else json.dumps(body).encode("utf-8")
                )
                content_type = spec.get("content_type", "application/json")
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self) -> None:  # noqa: N802
                self.do_GET()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


def _http_get(base_url: str, path: str, query: dict[str, str] | None = None) -> tuple[int, str]:
    qs = f"?{urlencode(query)}" if query else ""
    url = f"{base_url.rstrip('/')}{path}{qs}"
    req = Request(url, method="GET")
    try:
        with urlopen(req, timeout=10) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except HTTPError as err:
        try:
            return int(err.code), err.read().decode("utf-8", errors="replace")
        finally:
            err.close()
    except URLError as err:
        return 0, str(err)


def wait_for_http_ready(base_url: str, path: str = "/", timeout_s: float = 10.0) -> bool:
    """Poll an HTTP server until it responds or ``timeout_s`` elapses."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        status, _ = _http_get(base_url, path)
        if status > 0:
            return True
        time.sleep(0.15)
    return False


def load_parity_fixture(fixture_path: Path | str) -> dict[str, Any]:
    """Load a JSON behavioral parity fixture from disk."""
    path = Path(fixture_path)
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_fixture_parity(
    fixture_path: Path | str,
    *,
    python_base_url: str | None = None,
    go_base_url: str | None = None,
    python_caller: Callable[[dict[str, Any], int], tuple[int, str]] | None = None,
    go_caller: Callable[[dict[str, Any], int], tuple[int, str]] | None = None,
) -> ParityReport:
    """Execute behavioral parity cases against Python and/or Go using identical fixtures."""
    path = Path(fixture_path)
    fixture = load_parity_fixture(path)
    endpoints = fixture.get("mock_endpoints", {})
    cases = fixture.get("cases", [])

    case_results: list[ParityCaseResult] = []
    python_executed = bool(python_base_url or python_caller)
    go_executed = bool(go_base_url or go_caller)

    with MockUpstreamServer(endpoints) as mock_srv:
        for case in cases:
            case_id = str(case.get("id", "case"))
            desc = str(case.get("description", ""))
            req = case.get("request", {})
            req_path = str(req.get("path", "/"))
            raw_query = dict(req.get("query", {}))
            query = {
                k: str(v).replace("{{MOCK_PORT}}", str(mock_srv.port))
                for k, v in raw_query.items()
            }

            py_status: int | None = None
            py_body = ""
            if python_caller is not None:
                py_status, py_body = python_caller(case, mock_srv.port)
            elif python_base_url is not None:
                py_status, py_body = _http_get(python_base_url, req_path, query)

            go_status: int | None = None
            go_body = ""
            if go_caller is not None:
                go_status, go_body = go_caller(case, mock_srv.port)
            elif go_base_url is not None:
                go_status, go_body = _http_get(go_base_url, req_path, query)

            py_metrics = parse_prometheus_metrics(py_body) if py_body else {}
            go_metrics = parse_prometheus_metrics(go_body) if go_body else {}
            expected_status = case.get("expected_status")
            expected_metrics = case.get("expected_metrics", [])
            expected_substrings = case.get("expected_substrings", [])

            if python_executed and not go_executed:
                py_ok = (expected_status is None or py_status == expected_status) and all(
                    sub in py_body for sub in expected_substrings
                )
                if expected_metrics:
                    py_ok = py_ok and all(m in py_metrics for m in expected_metrics)
                case_results.append(
                    ParityCaseResult(
                        case_id=case_id,
                        description=desc,
                        status="python_only_passed" if py_ok else "failed",
                        python_status_code=py_status,
                        go_status_code=None,
                        python_metrics_count=len(py_metrics),
                        go_metrics_count=0,
                        notes="Python reference passed fixture; Go execution skipped (Go binary unavailable)."
                        if py_ok
                        else "Python reference failed expected fixture assertion.",
                    )
                )
                continue

            if python_executed and go_executed:
                missing_in_go, extra_in_go, mismatched = compare_prometheus_outputs(
                    py_body, go_body, expected_metrics=expected_metrics or None
                )
                sub_ok = all(sub in go_body for sub in expected_substrings)
                status_ok = py_status == go_status and (
                    expected_status is None or go_status == expected_status
                )
                passed = status_ok and sub_ok and not missing_in_go and not mismatched
                case_results.append(
                    ParityCaseResult(
                        case_id=case_id,
                        description=desc,
                        status="passed" if passed else "failed",
                        python_status_code=py_status,
                        go_status_code=go_status,
                        python_metrics_count=len(py_metrics),
                        go_metrics_count=len(go_metrics),
                        missing_in_go=missing_in_go,
                        extra_in_go=extra_in_go,
                        mismatched_values=mismatched,
                        notes="Python and Go matched on status, metrics, and assertions."
                        if passed
                        else f"Parity mismatch (status_ok={status_ok}, sub_ok={sub_ok}).",
                    )
                )
            else:
                case_results.append(
                    ParityCaseResult(
                        case_id=case_id,
                        description=desc,
                        status="skipped_go_unavailable",
                        notes="Neither Python nor Go target server was started for this case.",
                    )
                )

    statuses = {c.status for c in case_results}
    if go_executed:
        overall = "passed" if statuses == {"passed"} else ("partial" if "passed" in statuses else "failed")
    elif python_executed:
        overall = (
            "python_verified_go_skipped"
            if statuses <= {"python_only_passed"}
            else "failed"
        )
    else:
        overall = "skipped_go_unavailable"

    return ParityReport(
        fixture_name=str(fixture.get("name", path.stem)),
        fixture_path=str(path),
        overall_status=overall,
        python_executed=python_executed,
        go_executed=go_executed,
        cases=case_results,
        notes=(
            "Compared live Python and Go implementations against shared mock HTTP fixture."
            if go_executed
            else "Verified shared mock HTTP fixture against Python; Go execution skipped until Go toolchain is installed."
        ),
    )


def run_command_with_output(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    """Helper for executing CLI parity targets cleanly."""
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
