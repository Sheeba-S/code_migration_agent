"""Python source language adapter using AST and NetworkX analysis."""

from __future__ import annotations

from pathlib import Path

from adapters.base import SourceLanguageAdapter
from core.analyzer import FileAnalysis, RepositoryAnalysis, analyze_repository
from core.scanner import ScanResult, scan_python_files

NON_MIGRATABLE_FILENAMES = frozenset({"setup.py"})


class PythonSourceAdapter(SourceLanguageAdapter):
    """Source adapter for Python repositories backed by ``ast`` analysis."""

    language_name = "python"

    def discover_files(
        self, repo_root: Path | str, *, include_tests: bool = True
    ) -> ScanResult:
        return scan_python_files(repo_root, include_tests=include_tests)

    def analyze_repository(self, scan_result: ScanResult) -> RepositoryAnalysis:
        return analyze_repository(scan_result)

    def should_migrate(self, file_analysis: FileAnalysis) -> tuple[bool, str]:
        filename = Path(file_analysis.relative_path).name
        if filename in NON_MIGRATABLE_FILENAMES:
            return False, f"Python packaging script ({filename}) is replaced by go.mod"
        if file_analysis.syntax_error:
            return False, f"Skipped due to Python syntax error: {file_analysis.syntax_error}"
        if (
            file_analysis.is_init
            and not file_analysis.classes
            and not file_analysis.functions
            and not file_analysis.imports
            and not file_analysis.globals_defined
        ):
            return False, "Empty __init__.py package marker"
        return True, ""
