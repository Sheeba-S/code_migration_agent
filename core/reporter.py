"""Machine-readable migration-report.json generator for Py2Go."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from adapters.base import ValidationReport
from core.analyzer import RepositoryAnalysis
from core.parity import ParityReport
from core.planner import MigrationPlan
from core.repository import ClonedRepository
from core.scanner import ScanResult
from core.translator import FileMigrationResult


def build_migration_report(
    *,
    cloned_repo: ClonedRepository,
    scan_result: ScanResult,
    analysis: RepositoryAnalysis,
    plan: MigrationPlan,
    file_results: list[FileMigrationResult],
    validation_report: ValidationReport,
    parity_report: ParityReport | None,
    output_dir: Path,
    sie_embedding_model: str,
    sie_rerank_model: str,
    gemini_model: str,
) -> dict[str, Any]:
    """Assemble the structured migration report dictionary."""
    migrated_count = sum(1 for r in file_results if r.status == "migrated")
    skipped_count = sum(1 for r in file_results if r.status == "skipped")
    failed_count = sum(1 for r in file_results if r.status == "failed")

    report: dict[str, Any] = {
        "tool": "Py2Go",
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_language": plan.source_language,
        "target_language": plan.target_language,
        "models": {
            "sie_embedding_model": sie_embedding_model,
            "sie_rerank_model": sie_rerank_model,
            "translation_llm": gemini_model,
        },
        "source_repository": {
            "url": cloned_repo.url,
            "owner": cloned_repo.owner,
            "repo_name": cloned_repo.repo_name,
            "branch": cloned_repo.branch,
            "commit_sha": cloned_repo.commit_sha,
            "commit_message": cloned_repo.commit_message,
            "isolated_workspace_path": str(cloned_repo.local_path),
            "original_repo_modified": False,
        },
        "output_project": {
            "output_dir": str(output_dir),
            "go_module_name": plan.target_module_name,
            "project_slug": plan.project_slug,
        },
        "analysis_summary": {
            "total_python_files": scan_result.total_files,
            "source_files": scan_result.source_file_count,
            "test_files": scan_result.test_file_count,
            "total_lines": scan_result.total_lines,
            "total_classes": analysis.total_classes,
            "total_functions_and_methods": analysis.total_functions,
            "total_async_functions": analysis.total_async_functions,
            "internal_dependency_edges": [
                {"source": src, "imports": dst}
                for src, dst in analysis.internal_edges
            ],
            "external_dependencies": analysis.external_dependencies,
            "stdlib_dependencies": analysis.stdlib_dependencies,
            "dependency_first_order": analysis.migration_order,
        },
        "migration_plan": {
            "migratable_count": plan.migratable_count,
            "skipped_count": plan.skipped_count,
            "wave_count": plan.wave_count,
            "steps": [asdict(step) for step in plan.steps],
        },
        "execution_summary": {
            "migrated": migrated_count,
            "skipped": skipped_count,
            "failed": failed_count,
            "files": [asdict(r) for r in file_results],
        },
        "validation": asdict(validation_report),
        "behavioral_parity": asdict(parity_report) if parity_report else None,
    }
    return report


def write_migration_report(output_dir: Path, report: dict[str, Any]) -> Path:
    """Write ``migration-report.json`` inside ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "migration-report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report_path
