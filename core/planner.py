"""Dependency-aware repository migration planner for Py2Go."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from adapters.base import SourceLanguageAdapter, TargetLanguageAdapter
from adapters.go_target import sanitize_go_identifier
from core.analyzer import FileAnalysis, RepositoryAnalysis


@dataclass
class MigrationStep:
    """A single ordered unit in a dependency-aware migration plan."""

    step_number: int
    wave: int
    source_path: str
    module_name: str
    target_path: str | None
    target_package: str | None
    action: str  # migrate | skip
    skip_reason: str = ""
    depends_on_modules: list[str] = field(default_factory=list)
    depends_on_target_files: list[str] = field(default_factory=list)
    imported_by_modules: list[str] = field(default_factory=list)
    line_count: int = 0
    class_count: int = 0
    function_count: int = 0
    api_call_count: int = 0


@dataclass
class MigrationPlan:
    """Complete topological migration plan for a repository."""

    source_language: str
    target_language: str
    project_slug: str
    target_module_name: str
    steps: list[MigrationStep]
    migratable_count: int
    skipped_count: int
    wave_count: int


def _derive_go_package(target_rel_path: str) -> str:
    """Return the Go package name for a target relative path."""
    path = Path(target_rel_path)
    if path.parts and path.parts[0] == "cmd":
        return "main"
    parent_name = path.parent.name if path.parent.name else "main"
    return sanitize_go_identifier(parent_name)


def build_migration_plan(
    analysis: RepositoryAnalysis,
    source_adapter: SourceLanguageAdapter,
    target_adapter: TargetLanguageAdapter,
    *,
    project_slug: str,
    target_module_name: str,
) -> MigrationPlan:
    """Build a dependency-wave migration plan from AST & NetworkX analysis."""
    slug = sanitize_go_identifier(project_slug)
    file_by_mod: dict[str, FileAnalysis] = {fa.module_name: fa for fa in analysis.files}
    graph = analysis.dependency_graph

    migratable_map: dict[str, tuple[bool, str]] = {
        fa.module_name: source_adapter.should_migrate(fa)
        for fa in analysis.files
    }
    target_path_map: dict[str, str | None] = {}
    for fa in analysis.files:
        can_migrate, _ = migratable_map[fa.module_name]
        target_path_map[fa.module_name] = (
            target_adapter.map_module_path(fa, slug) if can_migrate else None
        )

    # Avoid target file collisions if two modules map to the same Go file path.
    seen_targets: dict[str, str] = {}
    for mod in analysis.migration_order:
        tpath = target_path_map.get(mod)
        if not tpath:
            continue
        if tpath in seen_targets:
            stem = Path(tpath).stem
            parent = Path(tpath).parent.as_posix()
            suffix = sanitize_go_identifier(mod.split(".")[-1])
            tpath = f"{parent}/{stem}_{suffix}.go"
            target_path_map[mod] = tpath
        seen_targets[tpath] = mod

    wave_by_mod: dict[str, int] = {}
    steps: list[MigrationStep] = []
    step_num = 0

    for mod in analysis.migration_order:
        fa = file_by_mod.get(mod)
        if fa is None:
            continue

        can_migrate, skip_reason = migratable_map[mod]
        deps = sorted(
            dep
            for dep in graph.successors(mod)
            if dep in file_by_mod and migratable_map.get(dep, (False, ""))[0]
        )
        dependents = sorted(
            parent for parent in graph.predecessors(mod) if parent in file_by_mod
        )

        if can_migrate:
            wave = (
                max((wave_by_mod.get(dep, 0) for dep in deps), default=-1) + 1
                if deps
                else 0
            )
            wave_by_mod[mod] = wave
        else:
            wave = -1

        step_num += 1
        target_path = target_path_map.get(mod)
        steps.append(
            MigrationStep(
                step_number=step_num,
                wave=wave,
                source_path=fa.relative_path,
                module_name=mod,
                target_path=target_path,
                target_package=_derive_go_package(target_path) if target_path else None,
                action="migrate" if can_migrate else "skip",
                skip_reason=skip_reason,
                depends_on_modules=deps,
                depends_on_target_files=[
                    target_path_map[d] for d in deps if target_path_map.get(d)
                ],
                imported_by_modules=dependents,
                line_count=fa.line_count,
                class_count=len(fa.classes),
                function_count=len(fa.functions) + sum(len(c.methods) for c in fa.classes),
                api_call_count=len(fa.api_calls),
            )
        )

    migratable_count = sum(1 for s in steps if s.action == "migrate")
    skipped_count = len(steps) - migratable_count
    max_wave = max((s.wave for s in steps if s.wave >= 0), default=-1)

    return MigrationPlan(
        source_language=source_adapter.language_name,
        target_language=target_adapter.language_name,
        project_slug=slug,
        target_module_name=target_module_name,
        steps=steps,
        migratable_count=migratable_count,
        skipped_count=skipped_count,
        wave_count=max_wave + 1 if max_wave >= 0 else 0,
    )
