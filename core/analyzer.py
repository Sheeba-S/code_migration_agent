"""Python AST and dependency-graph analysis for Py2Go."""

from __future__ import annotations

import ast
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx

from core.scanner import DiscoveredFile, ScanResult, read_python_source

STDLIB_MODULES: frozenset[str] = getattr(sys, "stdlib_module_names", frozenset())


@dataclass(frozen=True)
class ImportRecord:
    """Represents a single import statement extracted from AST."""

    module: str
    names: tuple[str, ...]
    is_from: bool
    level: int
    lineno: int
    resolved_internal: str | None = None
    category: str = "external"  # internal | stdlib | external


@dataclass(frozen=True)
class FunctionRecord:
    """Represents a top-level function or class method extracted from AST."""

    name: str
    args: tuple[str, ...]
    return_annotation: str | None
    is_async: bool
    decorators: tuple[str, ...]
    docstring: str | None
    lineno: int
    end_lineno: int


@dataclass(frozen=True)
class CallRecord:
    """Represents a function or API call extracted from AST."""

    target: str
    root_name: str
    lineno: int
    category: str = "unknown"  # http | metrics | cli | config | io | stdlib | external | internal | unknown


@dataclass(frozen=True)
class ClassRecord:
    """Represents a Python class definition extracted from AST."""

    name: str
    bases: tuple[str, ...]
    decorators: tuple[str, ...]
    methods: tuple[FunctionRecord, ...]
    docstring: str | None
    lineno: int
    end_lineno: int


@dataclass
class FileAnalysis:
    """Structured AST analysis for a single Python file."""

    relative_path: str
    module_name: str
    line_count: int
    size_bytes: int
    is_test: bool
    is_init: bool
    docstring: str | None = None
    imports: list[ImportRecord] = field(default_factory=list)
    classes: list[ClassRecord] = field(default_factory=list)
    functions: list[FunctionRecord] = field(default_factory=list)
    api_calls: list[CallRecord] = field(default_factory=list)
    globals_defined: list[str] = field(default_factory=list)
    migration_signals: dict[str, int] = field(default_factory=dict)
    syntax_error: str | None = None
    embedding_text: str = ""


@dataclass
class RepositoryAnalysis:
    """Aggregated AST and dependency-graph analysis for an entire repository."""

    repo_root: Path
    files: list[FileAnalysis]
    dependency_graph: nx.DiGraph
    internal_edges: list[tuple[str, str]]
    external_dependencies: list[str]
    stdlib_dependencies: list[str]
    migration_order: list[str]
    total_classes: int
    total_functions: int
    total_async_functions: int
    syntax_error_count: int


def _safe_unparse(node: ast.AST | None) -> str | None:
    if node is None:
        return None
    try:
        return ast.unparse(node)
    except Exception:
        return None


def _extract_function(node: ast.FunctionDef | ast.AsyncFunctionDef) -> FunctionRecord:
    args: list[str] = []
    for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
        ann = _safe_unparse(arg.annotation)
        args.append(f"{arg.arg}: {ann}" if ann else arg.arg)
    if node.args.vararg:
        args.append(f"*{node.args.vararg.arg}")
    if node.args.kwarg:
        args.append(f"**{node.args.kwarg.arg}")

    decorators = tuple(
        d for d in (_safe_unparse(dec) for dec in node.decorator_list) if d
    )
    return FunctionRecord(
        name=node.name,
        args=tuple(args),
        return_annotation=_safe_unparse(node.returns),
        is_async=isinstance(node, ast.AsyncFunctionDef),
        decorators=decorators,
        docstring=ast.get_docstring(node),
        lineno=node.lineno,
        end_lineno=getattr(node, "end_lineno", node.lineno) or node.lineno,
    )


def _extract_class(node: ast.ClassDef) -> ClassRecord:
    bases = tuple(b for b in (_safe_unparse(base) for base in node.bases) if b)
    decorators = tuple(
        d for d in (_safe_unparse(dec) for dec in node.decorator_list) if d
    )
    methods = tuple(
        _extract_function(child)
        for child in node.body
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
    )
    return ClassRecord(
        name=node.name,
        bases=bases,
        decorators=decorators,
        methods=methods,
        docstring=ast.get_docstring(node),
        lineno=node.lineno,
        end_lineno=getattr(node, "end_lineno", node.lineno) or node.lineno,
    )


def _resolve_relative_import(
    current_module: str,
    is_init: bool,
    module: str | None,
    level: int,
) -> str:
    """Resolve a Python relative import to a dotted module path."""
    parts = current_module.split(".") if current_module != "__init__" else []
    if not is_init and parts:
        parts = parts[:-1]
    ascend = max(0, level - 1)
    if ascend and ascend <= len(parts):
        parts = parts[: len(parts) - ascend]
    elif ascend > len(parts):
        parts = []
    if module:
        parts.extend(module.split("."))
    return ".".join(part for part in parts if part)


def _match_internal_module(
    candidate: str,
    imported_names: tuple[str, ...],
    internal_modules: set[str],
) -> str | None:
    """Match an import target against known repository modules."""
    if candidate in internal_modules:
        return candidate
    for name in imported_names:
        sub = f"{candidate}.{name}" if candidate else name
        if sub in internal_modules:
            return sub
    # Walk up parent packages if a submodule symbol was imported.
    prefix = candidate
    while "." in prefix:
        prefix = prefix.rsplit(".", 1)[0]
        if prefix in internal_modules:
            return prefix
    return None


def _extract_call_target(node: ast.AST) -> str | None:
    """Resolve a dotted call expression name such as ``requests.get`` or ``app.run``."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _extract_call_target(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    if isinstance(node, ast.Call):
        inner = _extract_call_target(node.func)
        return f"{inner}()" if inner else None
    return None


def _categorize_call(
    target: str,
    root_name: str,
    import_lookup: dict[str, tuple[str, str]],
) -> str:
    """Classify an AST call expression by library/domain role."""
    lower = target.lower()
    if any(tok in lower for tok in ("http", "request", "session", "urlopen", "wsgi", "werkzeug", "flask", "fastapi")):
        return "http"
    if any(tok in lower for tok in ("prometheus", "gauge", "counter", "histogram", "summary", "metric", "registry")):
        return "metrics"
    if any(tok in lower for tok in ("argparse", "argumentparser", "click", "add_argument", "parse_args")):
        return "cli"
    if any(tok in lower for tok in ("yaml", "json", "toml", "configparser", "dotenv", "getenv")):
        return "config"
    if root_name in import_lookup:
        return import_lookup[root_name][0]
    return "local"


def _extract_api_calls(
    tree: ast.AST,
    imports: list[ImportRecord],
) -> list[CallRecord]:
    """Walk AST to extract unique-per-line API and library call sites."""
    import_lookup: dict[str, tuple[str, str]] = {}
    for imp in imports:
        top_pkg = imp.module.split(".")[0] if imp.module else ""
        if imp.is_from:
            for name in imp.names:
                import_lookup[name] = (imp.category, imp.module)
        elif top_pkg:
            import_lookup[top_pkg] = (imp.category, imp.module)
            for alias in imp.names:
                import_lookup[alias] = (imp.category, imp.module)

    calls: list[CallRecord] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        target = _extract_call_target(node.func)
        if not target:
            continue
        root_name = target.split(".")[0].removesuffix("()")
        category = _categorize_call(target, root_name, import_lookup)
        calls.append(
            CallRecord(
                target=target,
                root_name=root_name,
                lineno=node.lineno,
                category=category,
            )
        )
    calls.sort(key=lambda c: (c.lineno, c.target))
    return calls


def _collect_migration_signals(tree: ast.AST) -> dict[str, int]:
    """Count Python language features relevant to Go translation planning."""
    counts: Counter[str] = Counter()
    for node in ast.walk(tree):
        if isinstance(node, (ast.AsyncFunctionDef, ast.Await, ast.AsyncFor, ast.AsyncWith)):
            counts["async_constructs"] += 1
        elif isinstance(node, (ast.Yield, ast.YieldFrom)):
            counts["generators"] += 1
        elif isinstance(node, ast.Try):
            counts["try_except"] += 1
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            counts["context_managers"] += 1
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            counts["comprehensions"] += 1
        elif isinstance(node, ast.Lambda):
            counts["lambdas"] += 1
        elif isinstance(node, ast.Raise):
            counts["raises"] += 1
    return dict(counts)


def _build_embedding_text(analysis: FileAnalysis) -> str:
    """Create a concise, information-dense text representation for SIE encoding."""
    parts: list[str] = [
        f"File: {analysis.relative_path}",
        f"Module: {analysis.module_name}",
    ]
    if analysis.docstring:
        parts.append(f"Docstring: {analysis.docstring.strip().splitlines()[0]}")
    if analysis.imports:
        imp_mods = sorted({imp.module for imp in analysis.imports if imp.module})
        parts.append(f"Imports: {', '.join(imp_mods[:20])}")
    if analysis.classes:
        class_summaries = [
            f"{cls.name}({', '.join(cls.bases)})" if cls.bases else cls.name
            for cls in analysis.classes
        ]
        parts.append(f"Classes: {', '.join(class_summaries)}")
        method_names = list(
            dict.fromkeys(
                f"{cls.name}.{m.name}"
                for cls in analysis.classes
                for m in cls.methods
            )
        )
        if method_names:
            parts.append(f"Methods: {', '.join(method_names[:25])}")
    if analysis.functions:
        fn_names = list(
            dict.fromkeys(
                f"{'async ' if fn.is_async else ''}{fn.name}({', '.join(fn.args)})"
                for fn in analysis.functions
            )
        )
        parts.append(f"Functions: {', '.join(fn_names[:20])}")
    if analysis.api_calls:
        notable_calls = list(
            dict.fromkeys(
                f"{c.target}[{c.category}]"
                for c in analysis.api_calls
                if c.category != "local"
            )
        )
        if notable_calls:
            parts.append(f"API Calls: {', '.join(notable_calls[:25])}")
    if analysis.migration_signals:
        sigs = ", ".join(f"{k}={v}" for k, v in sorted(analysis.migration_signals.items()))
        parts.append(f"Signals: {sigs}")
    return "\n".join(parts)


def analyze_file(
    discovered: DiscoveredFile,
    *,
    internal_modules: set[str] | None = None,
) -> FileAnalysis:
    """Parse and analyze a single discovered Python file."""
    known_internal = internal_modules or set()
    source = read_python_source(discovered.path)
    analysis = FileAnalysis(
        relative_path=discovered.relative_path,
        module_name=discovered.module_name,
        line_count=discovered.line_count,
        size_bytes=discovered.size_bytes,
        is_test=discovered.is_test,
        is_init=discovered.is_init,
    )

    try:
        tree = ast.parse(source, filename=discovered.relative_path)
    except SyntaxError as exc:
        analysis.syntax_error = f"Line {exc.lineno}: {exc.msg}"
        analysis.embedding_text = _build_embedding_text(analysis)
        return analysis

    analysis.docstring = ast.get_docstring(tree)
    analysis.migration_signals = _collect_migration_signals(tree)

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_pkg = alias.name.split(".")[0]
                resolved = _match_internal_module(alias.name, (), known_internal)
                category = (
                    "internal"
                    if resolved
                    else ("stdlib" if top_pkg in STDLIB_MODULES else "external")
                )
                analysis.imports.append(
                    ImportRecord(
                        module=alias.name,
                        names=(alias.asname or alias.name,),
                        is_from=False,
                        level=0,
                        lineno=node.lineno,
                        resolved_internal=resolved,
                        category=category,
                    )
                )
        elif isinstance(node, ast.ImportFrom):
            raw_mod = node.module or ""
            target_mod = (
                _resolve_relative_import(
                    discovered.module_name,
                    discovered.is_init,
                    node.module,
                    node.level,
                )
                if node.level > 0
                else raw_mod
            )
            imported_names = tuple(alias.name for alias in node.names)
            resolved = _match_internal_module(
                target_mod, imported_names, known_internal
            )
            top_pkg = target_mod.split(".")[0] if target_mod else ""
            if resolved or node.level > 0:
                category = "internal"
            elif top_pkg in STDLIB_MODULES:
                category = "stdlib"
            else:
                category = "external"

            analysis.imports.append(
                ImportRecord(
                    module=target_mod or raw_mod,
                    names=imported_names,
                    is_from=True,
                    level=node.level,
                    lineno=node.lineno,
                    resolved_internal=resolved,
                    category=category,
                )
            )
        elif isinstance(node, ast.ClassDef):
            analysis.classes.append(_extract_class(node))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            analysis.functions.append(_extract_function(node))
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    analysis.globals_defined.append(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            analysis.globals_defined.append(node.target.id)

    analysis.api_calls = _extract_api_calls(tree, analysis.imports)
    analysis.embedding_text = _build_embedding_text(analysis)
    return analysis


def _compute_migration_order(graph: nx.DiGraph) -> list[str]:
    """Order modules so dependencies appear before dependents when possible.

    Graph edges point ``importer -> imported``. We reverse edges to compute
    dependency-first topological order, condensing cycles if present.
    """
    if graph.number_of_nodes() == 0:
        return []

    dep_first = graph.reverse(copy=True)
    if nx.is_directed_acyclic_graph(dep_first):
        return list(nx.topological_sort(dep_first))

    condensed = nx.condensation(dep_first)
    order: list[str] = []
    for scc_id in nx.topological_sort(condensed):
        members = sorted(condensed.nodes[scc_id]["members"])
        order.extend(members)
    return order


def analyze_repository(scan_result: ScanResult) -> RepositoryAnalysis:
    """Run AST analysis across all scanned Python files and build the dependency graph."""
    internal_modules = {f.module_name for f in scan_result.files}
    file_analyses = [
        analyze_file(f, internal_modules=internal_modules)
        for f in scan_result.files
    ]

    graph = nx.DiGraph()
    for fa in file_analyses:
        graph.add_node(
            fa.module_name,
            relative_path=fa.relative_path,
            line_count=fa.line_count,
            classes=len(fa.classes),
            functions=len(fa.functions),
            is_test=fa.is_test,
        )

    external_deps: set[str] = set()
    stdlib_deps: set[str] = set()
    internal_edges_set: set[tuple[str, str]] = set()

    for fa in file_analyses:
        for imp in fa.imports:
            if imp.category == "internal" and imp.resolved_internal:
                if imp.resolved_internal != fa.module_name:
                    graph.add_edge(fa.module_name, imp.resolved_internal)
                    internal_edges_set.add((fa.module_name, imp.resolved_internal))
            elif imp.category == "stdlib" and imp.module:
                stdlib_deps.add(imp.module.split(".")[0])
            elif imp.category == "external" and imp.module:
                external_deps.add(imp.module.split(".")[0])

    total_classes = sum(len(fa.classes) for fa in file_analyses)
    total_functions = sum(
        len(fa.functions) + sum(len(c.methods) for c in fa.classes)
        for fa in file_analyses
    )
    total_async = sum(
        sum(1 for fn in fa.functions if fn.is_async)
        + sum(1 for c in fa.classes for m in c.methods if m.is_async)
        for fa in file_analyses
    )
    syntax_errors = sum(1 for fa in file_analyses if fa.syntax_error is not None)

    return RepositoryAnalysis(
        repo_root=scan_result.repo_root,
        files=file_analyses,
        dependency_graph=graph,
        internal_edges=sorted(internal_edges_set),
        external_dependencies=sorted(external_deps),
        stdlib_dependencies=sorted(stdlib_deps),
        migration_order=_compute_migration_order(graph),
        total_classes=total_classes,
        total_functions=total_functions,
        total_async_functions=total_async,
        syntax_error_count=syntax_errors,
    )
