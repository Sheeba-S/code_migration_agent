"""Language adapter registry and built-in Python/Go adapters for Py2Go."""

from __future__ import annotations

from adapters.base import (
    AdapterRegistry,
    MigrationPattern,
    SourceLanguageAdapter,
    TargetLanguageAdapter,
    ValidationCommandResult,
    ValidationReport,
)
from adapters.go_target import GoTargetAdapter
from adapters.python_source import PythonSourceAdapter


def build_default_registry() -> AdapterRegistry:
    """Create a registry pre-populated with Python source and Go target adapters."""
    registry = AdapterRegistry()
    registry.register_source(PythonSourceAdapter())
    registry.register_target(GoTargetAdapter())
    return registry


__all__ = [
    "AdapterRegistry",
    "GoTargetAdapter",
    "MigrationPattern",
    "PythonSourceAdapter",
    "SourceLanguageAdapter",
    "TargetLanguageAdapter",
    "ValidationCommandResult",
    "ValidationReport",
    "build_default_registry",
]
