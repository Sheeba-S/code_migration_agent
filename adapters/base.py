"""Abstract source and target language adapter interfaces for Py2Go."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.analyzer import FileAnalysis, RepositoryAnalysis
from core.scanner import ScanResult


@dataclass(frozen=True)
class MigrationPattern:
    """A reusable cross-language migration idiom retrieved via SIE."""

    pattern_id: str
    title: str
    category: str
    source_language: str
    target_language: str
    description: str
    source_indicators: tuple[str, ...]
    target_example: str
    guidance: str

    def to_retrieval_text(self) -> str:
        """Render a rich text representation for SIE embedding & reranking."""
        indicators = ", ".join(self.source_indicators)
        return (
            f"Pattern: {self.title} ({self.category})\n"
            f"Pair: {self.source_language} -> {self.target_language}\n"
            f"Indicators: {indicators}\n"
            f"Description: {self.description}\n"
            f"Guidance: {self.guidance}\n"
            f"Target Idiom:\n{self.target_example}"
        )


@dataclass(frozen=True)
class ValidationCommandResult:
    """Outcome of executing a single validation command (e.g. gofmt/go build/go test)."""

    command: str
    status: str  # passed | failed | skipped_tool_missing
    exit_code: int | None
    stdout: str = ""
    stderr: str = ""
    duration_ms: int = 0


@dataclass
class ValidationReport:
    """Aggregated target-language toolchain validation report."""

    tool_available: bool
    tool_version: str | None
    commands: list[ValidationCommandResult] = field(default_factory=list)
    overall_status: str = "not_run"  # passed | failed | partial | skipped_tool_missing
    notes: str = ""


class SourceLanguageAdapter(ABC):
    """Interface for analyzing repositories written in a source language."""

    language_name: str

    @abstractmethod
    def discover_files(
        self, repo_root: Path | str, *, include_tests: bool = True
    ) -> ScanResult:
        """Discover source files in ``repo_root``."""

    @abstractmethod
    def analyze_repository(self, scan_result: ScanResult) -> RepositoryAnalysis:
        """Perform structural & dependency analysis on discovered files."""

    @abstractmethod
    def should_migrate(self, file_analysis: FileAnalysis) -> tuple[bool, str]:
        """Return ``(True, '')`` if the file should be translated, else ``(False, reason)``."""


class TargetLanguageAdapter(ABC):
    """Interface for scaffolding, mapping, and validating a target language project."""

    language_name: str

    @abstractmethod
    def default_patterns(self) -> list[MigrationPattern]:
        """Return the general-purpose target idiom knowledge base for SIE retrieval."""

    @abstractmethod
    def map_module_path(self, file_analysis: FileAnalysis, project_slug: str) -> str:
        """Map a source file analysis to a relative target file path."""

    @abstractmethod
    def scaffold_project(
        self,
        output_dir: Path,
        module_name: str,
        analysis: RepositoryAnalysis,
    ) -> list[Path]:
        """Initialize target project files (e.g., go.mod) without altering source repo."""

    @abstractmethod
    def render_project_readme(self, context: dict[str, Any]) -> str:
        """Render the README.md for the generated target project."""

    @abstractmethod
    def validate_project(self, output_dir: Path) -> ValidationReport:
        """Run target toolchain validation (formatting, build, tests)."""


class AdapterRegistry:
    """Registry mapping language names to source and target adapters."""

    def __init__(self) -> None:
        self._sources: dict[str, SourceLanguageAdapter] = {}
        self._targets: dict[str, TargetLanguageAdapter] = {}

    def register_source(self, adapter: SourceLanguageAdapter) -> None:
        self._sources[adapter.language_name.lower()] = adapter

    def register_target(self, adapter: TargetLanguageAdapter) -> None:
        self._targets[adapter.language_name.lower()] = adapter

    def get_source(self, language: str) -> SourceLanguageAdapter:
        key = language.lower()
        if key not in self._sources:
            raise KeyError(f"Unsupported source language adapter: {language}")
        return self._sources[key]

    def get_target(self, language: str) -> TargetLanguageAdapter:
        key = language.lower()
        if key not in self._targets:
            raise KeyError(f"Unsupported target language adapter: {language}")
        return self._targets[key]

    def supported_pairs(self) -> list[tuple[str, str]]:
        return [
            (src, dst)
            for src in sorted(self._sources)
            for dst in sorted(self._targets)
        ]
