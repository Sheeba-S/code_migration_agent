"""Unit and behavioral parity tests for Py2Go."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from adapters import build_default_registry
from core.parity import (
    compare_prometheus_outputs,
    evaluate_fixture_parity,
    parse_prometheus_metrics,
)
from core.planner import build_migration_plan
from core.reporter import build_migration_report, write_migration_report
from core.repository import ClonedRepository, parse_github_url


class TestAdaptersAndPlanner(unittest.TestCase):
    def test_registry_and_github_url_parsing(self) -> None:
        reg = build_default_registry()
        self.assertIn(("python", "go"), reg.supported_pairs())
        canonical, owner, repo = parse_github_url(
            "https://github.com/prometheus-pve/prometheus-pve-exporter"
        )
        self.assertEqual(
            canonical,
            "https://github.com/prometheus-pve/prometheus-pve-exporter.git",
        )
        self.assertEqual(owner, "prometheus-pve")
        self.assertEqual(repo, "prometheus-pve-exporter")

    def test_ast_api_calls_and_dependency_waves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "src" / "demo_app"
            pkg.mkdir(parents=True)
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "config.py").write_text(
                "import yaml\ndef load_cfg(raw):\n    return yaml.safe_load(raw)\n",
                encoding="utf-8",
            )
            (pkg / "http.py").write_text(
                "from prometheus_client import Counter\n"
                "from demo_app.config import load_cfg\n"
                "class Server:\n"
                "    def handle(self):\n"
                "        c = Counter('demo_total', 'help')\n"
                "        return load_cfg('{}')\n",
                encoding="utf-8",
            )
            (root / "setup.py").write_text("from setuptools import setup\nsetup()\n", encoding="utf-8")

            reg = build_default_registry()
            src = reg.get_source("python")
            tgt = reg.get_target("go")

            scan = src.discover_files(root)
            analysis = src.analyze_repository(scan)
            plan = build_migration_plan(
                analysis,
                src,
                tgt,
                project_slug="demo_app",
                target_module_name="github.com/demo/demo_app-go",
            )

            by_src = {s.source_path: s for s in plan.steps}
            self.assertEqual(by_src["setup.py"].action, "skip")
            self.assertEqual(by_src["src/demo_app/__init__.py"].action, "skip")
            self.assertEqual(by_src["src/demo_app/config.py"].wave, 0)
            self.assertEqual(by_src["src/demo_app/http.py"].wave, 1)
            self.assertIn("demo_app.config", by_src["src/demo_app/http.py"].depends_on_modules)

            http_fa = next(f for f in analysis.files if f.relative_path == "src/demo_app/http.py")
            call_cats = {c.target: c.category for c in http_fa.api_calls}
            self.assertEqual(call_cats.get("Counter"), "metrics")


class TestGoTargetAndReporter(unittest.TestCase):
    def test_scaffold_readme_and_report_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "src_repo"
            src_dir.mkdir()
            (src_dir / "main.py").write_text("import json\ndef run():\n    return json.dumps({})\n", encoding="utf-8")
            out_dir = root / "out_go"

            reg = build_default_registry()
            src = reg.get_source("python")
            tgt = reg.get_target("go")
            scan = src.discover_files(src_dir)
            analysis = src.analyze_repository(scan)
            plan = build_migration_plan(
                analysis,
                src,
                tgt,
                project_slug="sample",
                target_module_name="github.com/acme/sample-go",
            )
            scaffolded = tgt.scaffold_project(out_dir, "github.com/acme/sample-go", analysis)
            self.assertTrue((out_dir / "go.mod").exists())
            self.assertEqual(len(scaffolded), 1)

            val = tgt.validate_project(out_dir)
            self.assertIn(val.overall_status, {"passed", "failed", "partial", "skipped_tool_missing"})

            cloned = ClonedRepository(
                url="https://github.com/acme/sample",
                owner="acme",
                repo_name="sample",
                local_path=src_dir,
                branch="main",
                commit_sha="abc1234",
                commit_message="init",
            )
            report_data = build_migration_report(
                cloned_repo=cloned,
                scan_result=scan,
                analysis=analysis,
                plan=plan,
                file_results=[],
                validation_report=val,
                parity_report=None,
                output_dir=out_dir,
                sie_embedding_model="Snowflake/snowflake-arctic-embed-l-v2.0",
                sie_rerank_model="Qwen/Qwen3-Reranker-0.6B",
                gemini_model="gemini-2.5-flash",
            )
            report_path = write_migration_report(out_dir, report_data)
            parsed = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["tool"], "Py2Go")
            self.assertEqual(parsed["source_repository"]["original_repo_modified"], False)


class TestBehavioralParity(unittest.TestCase):
    def test_prometheus_parser_and_live_http_parity(self) -> None:
        sample = (
            '# HELP demo_up Demo up gauge\n'
            '# TYPE demo_up gauge\n'
            'demo_up{node="n1"} 1.0\n'
            'demo_requests_total{code="200"} 42\n'
        )
        parsed = parse_prometheus_metrics(sample)
        self.assertEqual(parsed["demo_up"][0]["labels"], {"node": "n1"})
        self.assertEqual(parsed["demo_requests_total"][0]["value"], 42.0)

        missing, extra, mismatched = compare_prometheus_outputs(sample, sample)
        self.assertEqual((missing, extra, mismatched), ([], [], []))

        class MockPyHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                if self.path == "/":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"<h1>Proxmox VE Exporter</h1><a href='/pve'>/pve</a>")
                elif self.path == "/metrics":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(
                        b'pve_collection_duration_seconds_count{module="default"} 1\n'
                        b'pve_request_errors_total{module="default"} 0\n'
                    )
                else:
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b"Module 'nonexistent' not found in config")

        srv_py = ThreadingHTTPServer(("127.0.0.1", 0), MockPyHandler)
        srv_go = ThreadingHTTPServer(("127.0.0.1", 0), MockPyHandler)
        t_py = threading.Thread(target=srv_py.serve_forever, daemon=True)
        t_go = threading.Thread(target=srv_go.serve_forever, daemon=True)
        t_py.start()
        t_go.start()
        try:
            report = evaluate_fixture_parity(
                "fixtures/pve_exporter_parity.json",
                python_base_url=f"http://127.0.0.1:{srv_py.server_address[1]}",
                go_base_url=f"http://127.0.0.1:{srv_go.server_address[1]}",
            )
            self.assertEqual(report.overall_status, "passed")
            self.assertEqual(len(report.cases), 3)
        finally:
            srv_py.shutdown()
            srv_py.server_close()
            srv_go.shutdown()
            srv_go.server_close()


if __name__ == "__main__":
    unittest.main()
