"""Go target language adapter: mapping, scaffolding, README rendering, and validation."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from string import Template
from typing import Any

from adapters.base import (
    MigrationPattern,
    TargetLanguageAdapter,
    ValidationCommandResult,
    ValidationReport,
)
from core.analyzer import FileAnalysis, RepositoryAnalysis
from intelligence.patterns import get_python_to_go_patterns

GO_README_TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "templates" / "go_project_readme.md"

COMMON_GO_BIN_DIRS = (
    Path("C:/Program Files/Go/bin"),
    Path("C:/Go/bin"),
    Path.home() / "go" / "bin",
)

# Known common Python -> Go module hints for go.mod scaffolding (general-purpose).
PYTHON_TO_GO_MODULE_HINTS: dict[str, tuple[str, str]] = {
    "prometheus_client": ("github.com/prometheus/client_golang", "v1.20.5"),
    "yaml": ("gopkg.in/yaml.v3", "v3.0.1"),
    "pyyaml": ("gopkg.in/yaml.v3", "v3.0.1"),
}


def sanitize_go_identifier(name: str) -> str:
    """Normalize a string into a safe lowercase Go package/slug identifier."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"pkg_{cleaned}"
    return cleaned


def find_go_binary(binary_name: str = "go") -> str | None:
    """Locate ``go`` or ``gofmt`` on PATH or standard Windows/POSIX install locations."""
    found = shutil.which(binary_name)
    if found:
        return found
    suffix = ".exe" if os.name == "nt" and not binary_name.endswith(".exe") else ""
    for base_dir in COMMON_GO_BIN_DIRS:
        candidate = base_dir / f"{binary_name}{suffix}"
        if candidate.exists():
            return str(candidate)
    return None


class GoTargetAdapter(TargetLanguageAdapter):
    """Target adapter for generating and validating idiomatic Go projects."""

    language_name = "go"

    def default_patterns(self) -> list[MigrationPattern]:
        return get_python_to_go_patterns()

    def map_module_path(self, file_analysis: FileAnalysis, project_slug: str) -> str:
        """Map a Python module path to a clean Go package layout."""
        rel = Path(file_analysis.relative_path)
        stem = sanitize_go_identifier(rel.stem)
        parts = list(rel.parts)

        # Strip leading src/<pkg> wrapper if present to produce idiomatic Go layout.
        if len(parts) >= 2 and parts[0] == "src":
            parts = parts[2:] if len(parts) > 2 else parts[1:]
        elif len(parts) >= 1 and parts[0] == project_slug:
            parts = parts[1:]

        if stem in {"__main__", "main"}:
            return f"cmd/{project_slug}/main.go"

        if file_analysis.is_test:
            base_name = stem.removeprefix("test_").removesuffix("_test") or "module"
            sub_dirs = [sanitize_go_identifier(p) for p in parts[:-1] if p not in {"test", "tests"}]
            prefix = f"internal/{'/'.join(sub_dirs)}" if sub_dirs else f"internal/{project_slug}"
            return f"{prefix}/{base_name}_test.go"

        if file_analysis.is_init:
            pkg_parts = [sanitize_go_identifier(p) for p in parts[:-1]]
            if not pkg_parts:
                return f"internal/{project_slug}/package.go"
            pkg_dir = "/".join(pkg_parts)
            return f"internal/{pkg_dir}/{pkg_parts[-1]}.go"

        sub_dirs = [sanitize_go_identifier(p) for p in parts[:-1]]
        pkg_dir = "/".join(sub_dirs) if sub_dirs else sanitize_go_identifier(project_slug)
        return f"internal/{pkg_dir}/{stem}.go"

    def scaffold_project(
        self,
        output_dir: Path,
        module_name: str,
        analysis: RepositoryAnalysis,
    ) -> list[Path]:
        """Create output Go workspace directory and write ``go.mod``."""
        output_dir.mkdir(parents=True, exist_ok=True)
        go_mod_path = output_dir / "go.mod"

        require_lines: list[str] = []
        seen_mods: set[str] = set()
        for ext_dep in analysis.external_dependencies:
            hint = PYTHON_TO_GO_MODULE_HINTS.get(ext_dep.lower())
            if hint and hint[0] not in seen_mods:
                seen_mods.add(hint[0])
                require_lines.append(f"\t{hint[0]} {hint[1]}")

        lines = [f"module {module_name}", "", "go 1.22", ""]
        if require_lines:
            lines.append("require (")
            lines.extend(require_lines)
            lines.append(")")
            lines.append("")

        go_mod_path.write_text("\n".join(lines), encoding="utf-8")
        return [go_mod_path]

    def render_project_readme(self, context: dict[str, Any]) -> str:
        """Render the generated Go project's README.md from ``templates/go_project_readme.md``."""
        raw_template = GO_README_TEMPLATE_PATH.read_text(encoding="utf-8")
        return Template(raw_template).safe_substitute(context)

    def _run_cmd(
        self,
        cmd: list[str],
        cwd: Path,
        display_name: str,
    ) -> ValidationCommandResult:
        started = time.perf_counter()
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        duration_ms = int((time.perf_counter() - started) * 1000)
        return ValidationCommandResult(
            command=display_name,
            status="passed" if proc.returncode == 0 else "failed",
            exit_code=proc.returncode,
            stdout=proc.stdout.strip(),
            stderr=proc.stderr.strip(),
            duration_ms=duration_ms,
        )

    def validate_project(self, output_dir: Path) -> ValidationReport:
        """Validate generated Go code with ``gofmt``, ``go build ./...``, and ``go test -v ./...``."""
        go_exe = find_go_binary("go")
        gofmt_exe = find_go_binary("gofmt")

        if not go_exe or not gofmt_exe:
            missing = [
                name
                for name, path in (("go", go_exe), ("gofmt", gofmt_exe))
                if not path
            ]
            skipped = [
                ValidationCommandResult(
                    command=cmd,
                    status="skipped_tool_missing",
                    exit_code=None,
                    stderr=f"Go toolchain binary missing from PATH: {', '.join(missing)}",
                )
                for cmd in ("gofmt -w . && gofmt -l .", "go build ./...", "go test -v ./...")
            ]
            return ValidationReport(
                tool_available=False,
                tool_version=None,
                commands=skipped,
                overall_status="skipped_tool_missing",
                notes=(
                    "Go compiler / gofmt not found on this machine. "
                    "Install Go 1.22+ and re-run validation to execute gofmt, go build, and go test."
                ),
            )

        ver_proc = subprocess.run(
            [go_exe, "version"],
            capture_output=True,
            text=True,
            check=False,
        )
        version_str = ver_proc.stdout.strip() or None

        # Format first, then verify zero unformatted files remain.
        fmt_write = self._run_cmd([gofmt_exe, "-w", "."], output_dir, "gofmt -w .")
        fmt_check = self._run_cmd([gofmt_exe, "-l", "."], output_dir, "gofmt -l .")
        if fmt_check.status == "passed" and fmt_check.stdout:
            fmt_check = ValidationCommandResult(
                command="gofmt -l .",
                status="failed",
                exit_code=1,
                stdout=fmt_check.stdout,
                stderr="Unformatted Go files remain after gofmt -w .",
                duration_ms=fmt_check.duration_ms,
            )

        # Ensure go.sum is populated if dependencies exist (best-effort if network available).
        tidy_res = self._run_cmd([go_exe, "mod", "tidy"], output_dir, "go mod tidy")
        build_res = self._run_cmd([go_exe, "build", "./..."], output_dir, "go build ./...")
        test_res = self._run_cmd([go_exe, "test", "-v", "./..."], output_dir, "go test -v ./...")

        commands = [fmt_write, fmt_check, tidy_res, build_res, test_res]
        core_statuses = [fmt_check.status, build_res.status, test_res.status]
        if all(s == "passed" for s in core_statuses):
            overall = "passed"
        elif any(s == "passed" for s in core_statuses):
            overall = "partial"
        else:
            overall = "failed"

        return ValidationReport(
            tool_available=True,
            tool_version=version_str,
            commands=commands,
            overall_status=overall,
            notes="Executed real gofmt, go mod tidy, go build, and go test against generated Go project.",
        )
