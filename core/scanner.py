"""Python file discovery for cloned repositories."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_IGNORED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        ".env",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        "node_modules",
        "build",
        "dist",
        ".eggs",
    }
)


@dataclass(frozen=True)
class DiscoveredFile:
    """Metadata for a single discovered Python file."""

    path: Path
    relative_path: str
    module_name: str
    size_bytes: int
    line_count: int
    is_test: bool
    is_init: bool


@dataclass(frozen=True)
class ScanResult:
    """Summary of all Python files discovered in a repository."""

    repo_root: Path
    files: list[DiscoveredFile]
    total_files: int
    total_lines: int
    total_bytes: int
    test_file_count: int
    source_file_count: int
    skipped_dirs: int


def _should_ignore_dir(dirname: str, ignored_dirs: frozenset[str]) -> bool:
    return dirname in ignored_dirs or dirname.endswith(".egg-info")


def _infer_module_name(relative_posix: str) -> str:
    """Infer a dotted Python module identifier from a relative POSIX path."""
    parts = list(Path(relative_posix).parts)
    if parts and parts[0] == "src" and len(parts) > 1:
        parts = parts[1:]
    if parts and parts[-1] == "__init__.py":
        parts = parts[:-1]
    elif parts:
        parts[-1] = parts[-1][:-3] if parts[-1].endswith(".py") else parts[-1]
    return ".".join(part for part in parts if part) or "__init__"


def _is_test_file(relative_posix: str) -> bool:
    parts = Path(relative_posix).parts
    filename = parts[-1] if parts else ""
    if any(part in {"test", "tests"} for part in parts[:-1]):
        return True
    return filename.startswith("test_") or filename.endswith("_test.py")


def read_python_source(path: Path) -> str:
    """Read a Python source file safely using UTF-8 with replacement fallback."""
    return path.read_text(encoding="utf-8-sig", errors="replace")


def scan_python_files(
    repo_root: Path | str,
    *,
    include_tests: bool = True,
    ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS,
) -> ScanResult:
    """Walk ``repo_root`` and discover all Python (``.py``) source files."""
    root = Path(repo_root).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Repository path does not exist: {root}")

    discovered: list[DiscoveredFile] = []
    skipped_dirs = 0

    for current_root, dirnames, filenames in os.walk(root):
        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            if _should_ignore_dir(dirname, ignored_dirs):
                skipped_dirs += 1
            else:
                kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            if not filename.endswith(".py"):
                continue

            file_path = Path(current_root) / filename
            rel_posix = file_path.relative_to(root).as_posix()
            is_test = _is_test_file(rel_posix)
            if not include_tests and is_test:
                continue

            source = read_python_source(file_path)
            line_count = len(source.splitlines()) if source else 0
            size_bytes = file_path.stat().st_size

            discovered.append(
                DiscoveredFile(
                    path=file_path,
                    relative_path=rel_posix,
                    module_name=_infer_module_name(rel_posix),
                    size_bytes=size_bytes,
                    line_count=line_count,
                    is_test=is_test,
                    is_init=(filename == "__init__.py"),
                )
            )

    discovered.sort(key=lambda f: f.relative_path)
    total_lines = sum(f.line_count for f in discovered)
    total_bytes = sum(f.size_bytes for f in discovered)
    test_count = sum(1 for f in discovered if f.is_test)

    return ScanResult(
        repo_root=root,
        files=discovered,
        total_files=len(discovered),
        total_lines=total_lines,
        total_bytes=total_bytes,
        test_file_count=test_count,
        source_file_count=len(discovered) - test_count,
        skipped_dirs=skipped_dirs,
    )
