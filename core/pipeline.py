"""End-to-end general-purpose repository migration pipeline for Py2Go."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from adapters import AdapterRegistry, ValidationReport, build_default_registry
from adapters.go_target import sanitize_go_identifier
from core.analyzer import RepositoryAnalysis
from core.parity import ParityReport, evaluate_fixture_parity
from core.planner import MigrationPlan, build_migration_plan
from core.reporter import build_migration_report, write_migration_report
from core.repository import ClonedRepository, clone_repository
from core.scanner import ScanResult
from core.translator import (
    DEFAULT_GEMINI_MODEL,
    FileMigrationResult,
    RepositoryTranslator,
)
from intelligence.sie_client import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANK_MODEL,
    SIEMigrationClient,
)

DEFAULT_OUTPUT_ROOT = Path("output")


@dataclass
class MigrationRunResult:
    """Complete result bundle returned by ``run_repository_migration``."""

    cloned_repo: ClonedRepository
    scan_result: ScanResult
    analysis: RepositoryAnalysis
    plan: MigrationPlan
    file_results: list[FileMigrationResult]
    validation_report: ValidationReport
    parity_report: ParityReport | None
    output_dir: Path
    readme_path: Path
    report_path: Path
    report_data: dict[str, Any]


def _format_file_mapping_table(file_results: list[FileMigrationResult]) -> str:
    lines = [
        "| Wave | Source File | Target File | Status | Notes |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in file_results:
        wave_str = str(r.wave) if r.wave >= 0 else "—"
        target = f"`{r.target_path}`" if r.target_path else "—"
        notes = (r.notes or r.error or "").replace("\n", " ").replace("|", "/")
        lines.append(
            f"| {wave_str} | `{r.source_path}` | {target} | `{r.status}` | {notes} |"
        )
    return "\n".join(lines)


def _format_validation_summary(validation: ValidationReport) -> str:
    lines = [
        f"- **Overall Status**: `{validation.overall_status}`",
        f"- **Go Toolchain Available**: `{validation.tool_available}`"
        + (f" (`{validation.tool_version}`)" if validation.tool_version else ""),
        "",
        "| Command | Status | Exit Code | Details |",
        "| --- | --- | --- | --- |",
    ]
    for cmd in validation.commands:
        detail = (cmd.stderr or cmd.stdout or "OK").splitlines()[0][:120]
        lines.append(
            f"| `{cmd.command}` | `{cmd.status}` | `{cmd.exit_code}` | {detail} |"
        )
    if validation.notes:
        lines.extend(["", validation.notes])
    return "\n".join(lines)


def _format_parity_summary(parity: ParityReport | None) -> str:
    if parity is None:
        return "No behavioral parity fixture was executed for this run."
    lines = [
        f"- **Fixture**: `{parity.fixture_name}` (`{parity.fixture_path}`)",
        f"- **Overall Parity Status**: `{parity.overall_status}`",
        f"- **Python Executed**: `{parity.python_executed}` | **Go Executed**: `{parity.go_executed}`",
        "",
        "| Case | Status | Py HTTP | Go HTTP | Notes |",
        "| --- | --- | --- | --- | --- |",
    ]
    for case in parity.cases:
        lines.append(
            f"| `{case.case_id}` | `{case.status}` | `{case.python_status_code}` | "
            f"`{case.go_status_code}` | {case.notes} |"
        )
    return "\n".join(lines)


def run_repository_migration(
    repo_url: str,
    *,
    source_language: str = "python",
    target_language: str = "go",
    include_tests: bool = True,
    use_reranker: bool = True,
    gemini_model: str = DEFAULT_GEMINI_MODEL,
    sie_embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    sie_rerank_model: str = DEFAULT_RERANK_MODEL,
    workspace_root: Path | str = Path("workspace"),
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    parity_fixture_path: Path | str | None = None,
    registry: AdapterRegistry | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> MigrationRunResult:
    """Run the full Py2Go migration pipeline into an isolated output project."""
    reg = registry or build_default_registry()
    source_adapter = reg.get_source(source_language)
    target_adapter = reg.get_target(target_language)

    cloned = clone_repository(repo_url, workspace_root=workspace_root, overwrite=True, depth=1)
    scan_result = source_adapter.discover_files(cloned.local_path, include_tests=include_tests)
    analysis = source_adapter.analyze_repository(scan_result)

    project_slug = sanitize_go_identifier(cloned.repo_name)
    go_module_name = f"github.com/{cloned.owner}/{cloned.repo_name}-go"
    plan = build_migration_plan(
        analysis,
        source_adapter,
        target_adapter,
        project_slug=project_slug,
        target_module_name=go_module_name,
    )

    translator = RepositoryTranslator(gemini_model=gemini_model)

    out_base = Path(output_root).resolve()
    out_base.mkdir(parents=True, exist_ok=True)
    output_dir = out_base / f"{cloned.owner}__{cloned.repo_name}-{target_language}"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with SIEMigrationClient(
        model=sie_embedding_model,
        rerank_model=sie_rerank_model,
    ) as sie:
        file_results = translator.execute_plan(
            plan=plan,
            analysis=analysis,
            target_adapter=target_adapter,
            sie_client=sie,
            output_dir=output_dir,
            use_reranker=use_reranker,
            progress_callback=progress_callback,
        )

    validation_report = target_adapter.validate_project(output_dir)

    parity_report: ParityReport | None = None
    if parity_fixture_path is not None and Path(parity_fixture_path).exists():
        testdata_dir = output_dir / "testdata"
        testdata_dir.mkdir(parents=True, exist_ok=True)
        copied_fixture = testdata_dir / Path(parity_fixture_path).name
        shutil.copy2(parity_fixture_path, copied_fixture)
        parity_report = evaluate_fixture_parity(copied_fixture)

    top_patterns = sorted(
        {
            p["pattern_id"]
            for fr in file_results
            for p in fr.retrieved_patterns
        }
    )

    readme_content = target_adapter.render_project_readme(
        {
            "project_title": f"{cloned.repo_name} ({target_language.upper()} Migration)",
            "source_repo_url": cloned.url,
            "source_branch": cloned.branch,
            "source_commit_sha": cloned.commit_sha,
            "source_language": source_language,
            "target_language": target_language,
            "go_module_name": go_module_name,
            "migrated_count": sum(1 for r in file_results if r.status == "migrated"),
            "skipped_count": sum(1 for r in file_results if r.status == "skipped"),
            "validation_status": validation_report.overall_status,
            "parity_status": parity_report.overall_status if parity_report else "not_run",
            "file_mapping_table": _format_file_mapping_table(file_results),
            "sie_embedding_model": sie_embedding_model,
            "sie_rerank_model": sie_rerank_model if use_reranker else "disabled",
            "sie_patterns_summary": ", ".join(f"`{p}`" for p in top_patterns) or "None",
            "validation_summary": _format_validation_summary(validation_report),
            "parity_summary": _format_parity_summary(parity_report),
        }
    )
    readme_path = output_dir / "README.md"
    readme_path.write_text(readme_content, encoding="utf-8")

    report_data = build_migration_report(
        cloned_repo=cloned,
        scan_result=scan_result,
        analysis=analysis,
        plan=plan,
        file_results=file_results,
        validation_report=validation_report,
        parity_report=parity_report,
        output_dir=output_dir,
        sie_embedding_model=sie_embedding_model,
        sie_rerank_model=sie_rerank_model,
        gemini_model=gemini_model,
    )
    report_path = write_migration_report(output_dir, report_data)

    return MigrationRunResult(
        cloned_repo=cloned,
        scan_result=scan_result,
        analysis=analysis,
        plan=plan,
        file_results=file_results,
        validation_report=validation_report,
        parity_report=parity_report,
        output_dir=output_dir,
        readme_path=readme_path,
        report_path=report_path,
        report_data=report_data,
    )
