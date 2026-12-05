"""Py2Go — Autonomous Multi-Language Repository Migration Agent Dashboard."""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import streamlit as st

from adapters import ValidationReport, build_default_registry
from adapters.go_target import sanitize_go_identifier
from core.analyzer import FileAnalysis, RepositoryAnalysis
from core.parity import ParityReport
from core.pipeline import MigrationRunResult, run_repository_migration
from core.planner import MigrationPlan, build_migration_plan
from core.repository import ClonedRepository, RepositoryError, clone_repository
from core.scanner import ScanResult
from core.translator import DEFAULT_GEMINI_MODEL, TranslationConfigurationError
from intelligence.sie_client import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANK_MODEL,
    EmbeddingStats,
    SIEConfigurationError,
    SIEMigrationClient,
)

st.set_page_config(
    page_title="Py2Go — Autonomous Repository Migration Agent",
    page_icon="🦫",
    layout="wide",
)

DEFAULT_DEMO_REPO = "https://github.com/prometheus-pve/prometheus-pve-exporter"
DEFAULT_FIXTURE_PATH = "fixtures/pve_exporter_parity.json"


def _format_signals(signals: dict[str, int]) -> str:
    if not signals:
        return "—"
    return ", ".join(f"{k}: {v}" for k, v in sorted(signals.items()))


def _build_dot_graph(analysis: RepositoryAnalysis) -> str:
    """Build a DOT directed graph string for Streamlit's client-side Graphviz viewer."""
    lines = [
        "digraph Dependencies {",
        '  rankdir="LR";',
        '  node [shape=box, style="rounded,filled", fillcolor="#F1F5F9", fontname="Helvetica", fontsize=10];',
        '  edge [color="#64748B"];',
    ]
    for node in sorted(analysis.dependency_graph.nodes):
        safe_node = node.replace('"', '\\"')
        lines.append(f'  "{safe_node}";')
    for src, dst in analysis.internal_edges:
        safe_src = src.replace('"', '\\"')
        safe_dst = dst.replace('"', '\\"')
        lines.append(f'  "{safe_src}" -> "{safe_dst}";')
    lines.append("}")
    return "\n".join(lines)


def _run_analysis_only(
    repo_url: str,
    *,
    source_lang: str,
    target_lang: str,
    include_tests: bool,
    use_sie: bool,
    use_reranker: bool,
) -> None:
    registry = build_default_registry()
    source_adapter = registry.get_source(source_lang)
    target_adapter = registry.get_target(target_lang)

    with st.status("Running Py2Go ingestion, AST analysis & planning...", expanded=True) as status:
        st.write("Cloning public GitHub repository into isolated workspace...")
        cloned = clone_repository(repo_url, overwrite=True, depth=1)

        st.write(f"Discovering {source_lang} files in `{cloned.owner}/{cloned.repo_name}`...")
        scan_result = source_adapter.discover_files(cloned.local_path, include_tests=include_tests)

        st.write("Running AST analysis (imports, classes, functions, API calls) & NetworkX graph...")
        repo_analysis = source_adapter.analyze_repository(scan_result)

        slug = sanitize_go_identifier(cloned.repo_name)
        go_mod_name = f"github.com/{cloned.owner}/{cloned.repo_name}-go"
        plan = build_migration_plan(
            repo_analysis,
            source_adapter,
            target_adapter,
            project_slug=slug,
            target_module_name=go_mod_name,
        )

        embeddings = None
        embedding_stats: EmbeddingStats | None = None
        pattern_matches: dict[str, list[dict[str, object]]] = {}

        if use_sie and repo_analysis.files:
            st.write("Calling Superlinked SIE Serverless for embeddings & pattern reranking...")
            patterns = target_adapter.default_patterns()
            with SIEMigrationClient() as sie:
                texts = [fa.embedding_text for fa in repo_analysis.files]
                embeddings = sie.embed_texts(texts, is_query=False)
                pat_emb = sie.embed_texts([p.to_retrieval_text() for p in patterns], is_query=False)
                dims = int(embeddings.shape[1]) if embeddings.size else 0
                embedding_stats = EmbeddingStats(
                    model=sie.model,
                    base_url=sie.base_url,
                    item_count=len(texts),
                    dimensions=dims,
                )
                for fa in repo_analysis.files:
                    hits = sie.retrieve_and_rerank_patterns(
                        fa.embedding_text,
                        patterns,
                        pattern_embeddings=pat_emb,
                        candidate_k=5,
                        top_k=3,
                        use_reranker=use_reranker,
                    )
                    pattern_matches[fa.relative_path] = [asdict(h) for h in hits]

        status.update(label="Analysis & migration plan ready", state="complete", expanded=False)

    st.session_state["cloned_repo"] = cloned
    st.session_state["scan_result"] = scan_result
    st.session_state["repo_analysis"] = repo_analysis
    st.session_state["migration_plan"] = plan
    st.session_state["doc_embeddings"] = embeddings
    st.session_state["embedding_stats"] = embedding_stats
    st.session_state["pattern_matches"] = pattern_matches
    st.session_state.pop("migration_run", None)
    st.session_state.pop("search_results", None)


def _run_full_migration(
    repo_url: str,
    *,
    source_lang: str,
    target_lang: str,
    include_tests: bool,
    use_reranker: bool,
    gemini_model: str,
    fixture_path: str,
) -> None:
    progress_bar = st.progress(0.0, text="Starting repository migration...")

    def on_progress(idx: int, total: int, src_path: str) -> None:
        frac = min(1.0, idx / max(1, total))
        progress_bar.progress(frac, text=f"Translating [{idx}/{total}]: {src_path}")

    with st.status("Executing end-to-end Py2Go migration...", expanded=True) as status:
        st.write("Cloning, analyzing AST, planning dependency waves, querying SIE, and translating with Gemini...")
        result = run_repository_migration(
            repo_url,
            source_language=source_lang,
            target_language=target_lang,
            include_tests=include_tests,
            use_reranker=use_reranker,
            gemini_model=gemini_model,
            parity_fixture_path=fixture_path if fixture_path.strip() else None,
            progress_callback=on_progress,
        )
        status.update(
            label=f"Migration generated at {result.output_dir.name}",
            state="complete",
            expanded=False,
        )

    progress_bar.empty()

    pattern_matches = {
        fr.source_path: fr.retrieved_patterns
        for fr in result.file_results
        if fr.retrieved_patterns
    }
    st.session_state["cloned_repo"] = result.cloned_repo
    st.session_state["scan_result"] = result.scan_result
    st.session_state["repo_analysis"] = result.analysis
    st.session_state["migration_plan"] = result.plan
    st.session_state["pattern_matches"] = pattern_matches
    st.session_state["migration_run"] = result
    st.session_state.pop("search_results", None)

    if result.analysis.files:
        try:
            with SIEMigrationClient() as sie:
                emb = sie.embed_texts(
                    [fa.embedding_text for fa in result.analysis.files],
                    is_query=False,
                )
                st.session_state["doc_embeddings"] = emb
                st.session_state["embedding_stats"] = EmbeddingStats(
                    model=sie.model,
                    base_url=sie.base_url,
                    item_count=len(result.analysis.files),
                    dimensions=int(emb.shape[1]) if emb.size else 0,
                )
        except Exception:
            pass


def _render_sidebar() -> dict[str, object]:
    registry = build_default_registry()
    pairs = registry.supported_pairs()
    pair_labels = [f"{src} -> {dst}" for src, dst in pairs]

    with st.sidebar:
        st.title("Py2Go")
        st.caption("General-Purpose Repository Migration Agent")
        st.divider()

        selected_pair = st.selectbox("Language Adapter Pair", options=pair_labels, index=0)
        source_lang, target_lang = [part.strip() for part in selected_pair.split("->")]

        repo_url = st.text_input(
            "Public GitHub Repository URL",
            value=DEFAULT_DEMO_REPO,
            placeholder="https://github.com/owner/repo",
        )
        include_tests = st.checkbox("Include source test files", value=True)
        use_reranker = st.checkbox(
            f"Enable SIE Reranker ({DEFAULT_RERANK_MODEL})",
            value=True,
        )
        gemini_model = st.selectbox(
            "Translation Model (Gemini)",
            options=[DEFAULT_GEMINI_MODEL, "gemini-2.5-pro"],
            index=0,
        )
        fixture_path = st.text_input(
            "Behavioral Parity Fixture (optional)",
            value=DEFAULT_FIXTURE_PATH if Path(DEFAULT_FIXTURE_PATH).exists() else "",
        )

        col_a, col_b = st.columns(2)
        analyze_clicked = col_a.button("Analyze & Plan", width="stretch")
        migrate_clicked = col_b.button("Migrate Repo", type="primary", width="stretch")

        st.divider()
        st.subheader("Superlinked SIE")
        st.caption(f"Embed: `{DEFAULT_EMBEDDING_MODEL}`\n\nRerank: `{DEFAULT_RERANK_MODEL}`")
        if st.button("Verify SIE Connection", width="stretch"):
            try:
                with SIEMigrationClient() as sie:
                    stats = sie.verify_connection()
                st.success(f"SIE Online ({stats.dimensions}-dim vectors)")
            except Exception as exc:
                st.error(f"SIE check failed: {exc}")

    return {
        "source_lang": source_lang,
        "target_lang": target_lang,
        "repo_url": repo_url,
        "include_tests": include_tests,
        "use_reranker": use_reranker,
        "gemini_model": gemini_model,
        "fixture_path": fixture_path,
        "analyze_clicked": analyze_clicked,
        "migrate_clicked": migrate_clicked,
    }


def _render_overview_tab(
    cloned: ClonedRepository,
    scan: ScanResult,
    analysis: RepositoryAnalysis,
    plan: MigrationPlan | None,
    emb_stats: EmbeddingStats | None,
    run_res: MigrationRunResult | None,
) -> None:
    st.subheader(f"{cloned.owner}/{cloned.repo_name}")
    st.caption(
        f"Branch: `{cloned.branch}` · Commit: `{cloned.commit_sha}` · "
        f"Isolated Source Workspace: `{cloned.local_path}`"
    )
    if run_res:
        st.success(
            f"Separate target Go project generated at `{run_res.output_dir}` "
            f"(original repository untouched)."
        )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Python Files", scan.total_files)
    c2.metric("Lines of Code", f"{scan.total_lines:,}")
    c3.metric("Classes", analysis.total_classes)
    c4.metric("Functions & Methods", analysis.total_functions)
    c5.metric("Dependency Waves", plan.wave_count if plan else "—")
    c6.metric("SIE Vector Dim", emb_stats.dimensions if emb_stats else "—")

    if plan:
        st.markdown("#### Dependency-Aware Migration Plan")
        plan_rows = [
            {
                "Step": step.step_number,
                "Wave": str(step.wave) if step.wave >= 0 else "Skip",
                "Action": step.action,
                "Source File": step.source_path,
                "Target Go File": step.target_path or "—",
                "Package": step.target_package or "—",
                "Depends On": ", ".join(step.depends_on_modules) or "Leaf",
                "Reason / APIs": step.skip_reason or f"{step.api_call_count} API calls",
            }
            for step in plan.steps
        ]
        st.dataframe(pd.DataFrame(plan_rows), width="stretch", hide_index=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### External Dependencies")
        st.write(", ".join(f"`{d}`" for d in analysis.external_dependencies) or "None")
    with col_right:
        st.markdown("#### Standard Library Dependencies")
        st.write(", ".join(f"`{d}`" for d in analysis.stdlib_dependencies) or "None")


def _render_ast_tab(analysis: RepositoryAnalysis) -> None:
    if not analysis.files:
        st.info("No Python files discovered.")
        return

    rows = [
        {
            "File": fa.relative_path,
            "Module": fa.module_name,
            "Lines": fa.line_count,
            "Classes": len(fa.classes),
            "Top Functions": len(fa.functions),
            "API Calls": len(fa.api_calls),
            "Imports": len(fa.imports),
            "Signals": _format_signals(fa.migration_signals),
        }
        for fa in analysis.files
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.divider()
    file_map: dict[str, FileAnalysis] = {fa.relative_path: fa for fa in analysis.files}
    selected_path = st.selectbox("Inspect File AST & API Calls", options=list(file_map.keys()))
    selected = file_map[selected_path]

    if selected.docstring:
        st.markdown(f"**Docstring:** {selected.docstring}")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Classes & Functions**")
        for cls in selected.classes:
            bases = f"({', '.join(cls.bases)})" if cls.bases else ""
            methods = ", ".join(dict.fromkeys(m.name for m in cls.methods))
            st.markdown(f"- `class {cls.name}{bases}`: {methods or 'no methods'}")
        for fn in selected.functions:
            prefix = "async def " if fn.is_async else "def "
            st.markdown(f"- `{prefix}{fn.name}({', '.join(fn.args)})` (L{fn.lineno}–{fn.end_lineno})")
        if not selected.classes and not selected.functions:
            st.caption("No classes or top-level functions.")

    with col2:
        st.markdown("**AST API Calls**")
        if selected.api_calls:
            call_df = pd.DataFrame(
                [
                    {"Line": c.lineno, "Category": c.category, "Call": c.target}
                    for c in selected.api_calls[:80]
                ]
            )
            st.dataframe(call_df, width="stretch", hide_index=True, height=240)
        else:
            st.caption("No API calls detected.")

    with st.expander("SIE Embedding Input Summary", expanded=False):
        st.code(selected.embedding_text, language="text")


def _render_dependency_tab(analysis: RepositoryAnalysis) -> None:
    graph = analysis.dependency_graph
    if graph.number_of_nodes() == 0:
        st.info("No modules in dependency graph.")
        return

    node_rows = [
        {
            "Module": node,
            "Depends On (Out-Degree)": graph.out_degree(node),
            "Imported By (In-Degree)": graph.in_degree(node),
            "Lines": graph.nodes[node].get("line_count", 0),
        }
        for node in sorted(graph.nodes)
    ]
    st.dataframe(pd.DataFrame(node_rows), width="stretch", hide_index=True)

    if analysis.internal_edges:
        st.markdown("#### Internal Dependency Graph")
        if graph.number_of_nodes() <= 45:
            st.graphviz_chart(_build_dot_graph(analysis), width="stretch")
        else:
            edge_df = pd.DataFrame(analysis.internal_edges, columns=["Source", "Imports"])
            st.dataframe(edge_df, width="stretch", hide_index=True)


def _render_sie_tab(analysis: RepositoryAnalysis) -> None:
    pattern_matches: dict[str, list[dict[str, object]]] = st.session_state.get("pattern_matches", {})
    if pattern_matches:
        st.markdown("#### SIE Retrieved & Reranked Go Idiom Context per Module")
        rows = []
        for src_path, hits in pattern_matches.items():
            for rank, hit in enumerate(hits, start=1):
                rows.append(
                    {
                        "Source Module": src_path,
                        "Rank": rank,
                        "Go Pattern": hit["pattern_id"],
                        "Title": hit["title"],
                        "Embedding Score": hit["embedding_score"],
                        "Rerank Score": hit["rerank_score"],
                        "Reranked": hit["reranked"],
                    }
                )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Semantic Code Search Across Repository Modules")
    embeddings = st.session_state.get("doc_embeddings")
    emb_stats: EmbeddingStats | None = st.session_state.get("embedding_stats")
    if embeddings is None or emb_stats is None:
        st.info("Run **Analyze & Plan** or **Migrate Repo** to populate SIE module vectors.")
        return

    with st.form("sie_semantic_search_form"):
        query = st.text_input(
            "Natural Language Query",
            placeholder="e.g., Prometheus HTTP metrics handler and YAML config loader",
        )
        top_k = st.slider(
            "Top results",
            min_value=1,
            max_value=min(15, len(analysis.files)),
            value=min(5, len(analysis.files)),
        )
        submitted = st.form_submit_button("Search with SIE", type="primary")

    if submitted and query.strip():
        docs = [
            {
                "relative_path": fa.relative_path,
                "module_name": fa.module_name,
                "embedding_text": fa.embedding_text,
            }
            for fa in analysis.files
        ]
        try:
            with SIEMigrationClient() as sie:
                st.session_state["search_results"] = sie.rank_documents(
                    query, docs, doc_embeddings=embeddings, top_k=top_k
                )
        except Exception as exc:
            st.error(f"SIE search failed: {exc}")

    for rank, item in enumerate(st.session_state.get("search_results", []), start=1):
        with st.container(border=True):
            st.markdown(
                f"**#{rank} `{item['relative_path']}`** (`{item['module_name']}`) — "
                f"Similarity: `{item['similarity_score']:.4f}`"
            )
            st.code(item["embedding_text"], language="text")


def _build_project_zip(output_dir: Path) -> bytes:
    """Create an in-memory zip archive of all files in the generated Go project."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(output_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(output_dir).as_posix())
    return buf.getvalue()


def _render_output_tab(run_res: MigrationRunResult | None) -> None:
    if run_res is None:
        st.info(
            "Click **Migrate Repo** in the sidebar to translate the repository into an isolated "
            "Go project, validate with `gofmt`/`go build`/`go test`, and generate `migration-report.json`."
        )
        return

    val: ValidationReport = run_res.validation_report
    parity: ParityReport | None = run_res.parity_report
    migrated_files = [r for r in run_res.file_results if r.status == "migrated" and r.target_path]
    failed_files = [r for r in run_res.file_results if r.status == "failed"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Migrated Files", len(migrated_files))
    c2.metric("Failed Files", len(failed_files))
    c3.metric("Go Validation", val.overall_status)
    c4.metric("Parity Check", parity.overall_status if parity else "not_run")

    if failed_files:
        first_err = failed_files[0].error or "Unknown translation error"
        st.error(
            f"{len(failed_files)} file(s) failed during translation, so Go source files were not generated for them. "
            f"First error: {first_err}"
        )

    st.caption(f"Output directory: `{run_res.output_dir}`")

    file_status_df = pd.DataFrame(
        [
            {
                "Wave": str(r.wave) if r.wave >= 0 else "—",
                "Source File": r.source_path,
                "Target Go File": r.target_path or "—",
                "Test File": r.test_file_path or "—",
                "Status": r.status,
                "Details": (r.error or r.notes or "")[:200],
            }
            for r in run_res.file_results
        ]
    )
    st.dataframe(file_status_df, width="stretch", hide_index=True)

    st.markdown("#### Go Toolchain Validation (`gofmt`, `go build`, `go test`)")
    if not val.tool_available:
        st.warning(val.notes)
    val_df = pd.DataFrame(
        [
            {
                "Command": cmd.command,
                "Status": cmd.status,
                "Exit Code": str(cmd.exit_code) if cmd.exit_code is not None else "—",
                "Duration (ms)": cmd.duration_ms,
                "Output / Error": (cmd.stderr or cmd.stdout or "OK")[:250],
            }
            for cmd in val.commands
        ]
    )
    st.dataframe(val_df, width="stretch", hide_index=True)

    if parity:
        st.markdown("#### Behavioral Parity Results")
        st.caption(parity.notes)
        parity_df = pd.DataFrame(
            [
                {
                    "Case": c.case_id,
                    "Status": c.status,
                    "Python HTTP": str(c.python_status_code) if c.python_status_code is not None else "—",
                    "Go HTTP": str(c.go_status_code) if c.go_status_code is not None else "—",
                    "Notes": c.notes,
                }
                for c in parity.cases
            ]
        )
        st.dataframe(parity_df, width="stretch", hide_index=True)

    st.markdown("#### Generated Go Files")
    if migrated_files:
        selected_go = st.selectbox(
            "Preview Generated Go File",
            options=[r.target_path for r in migrated_files],
        )
        go_file_path = run_res.output_dir / selected_go
        if go_file_path.exists():
            st.code(go_file_path.read_text(encoding="utf-8"), language="go")
    else:
        st.warning("No `.go` files were generated in this run. Check the error details above.")

    col_dl1, col_dl2, col_dl3 = st.columns(3)
    with col_dl1:
        st.download_button(
            "Download Go Project (.zip)",
            data=_build_project_zip(run_res.output_dir),
            file_name=f"{run_res.output_dir.name}.zip",
            mime="application/zip",
            width="stretch",
        )
    with col_dl2:
        st.download_button(
            "Download migration-report.json",
            data=json.dumps(run_res.report_data, indent=2),
            file_name="migration-report.json",
            mime="application/json",
            width="stretch",
        )
    with col_dl3:
        st.download_button(
            "Download Generated Go README.md",
            data=run_res.readme_path.read_text(encoding="utf-8"),
            file_name="README.md",
            mime="text/markdown",
            width="stretch",
        )


def main() -> None:
    st.title("Py2Go: Autonomous Repository Migration Agent")
    st.caption(
        "Dependency-aware multi-language code migration powered by AST analysis, NetworkX, Superlinked SIE, and Gemini."
    )

    cfg = _render_sidebar()

    if cfg["analyze_clicked"]:
        try:
            _run_analysis_only(
                str(cfg["repo_url"]),
                source_lang=str(cfg["source_lang"]),
                target_lang=str(cfg["target_lang"]),
                include_tests=bool(cfg["include_tests"]),
                use_sie=True,
                use_reranker=bool(cfg["use_reranker"]),
            )
        except (RepositoryError, SIEConfigurationError, FileNotFoundError) as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")

    if cfg["migrate_clicked"]:
        try:
            _run_full_migration(
                str(cfg["repo_url"]),
                source_lang=str(cfg["source_lang"]),
                target_lang=str(cfg["target_lang"]),
                include_tests=bool(cfg["include_tests"]),
                use_reranker=bool(cfg["use_reranker"]),
                gemini_model=str(cfg["gemini_model"]),
                fixture_path=str(cfg["fixture_path"]),
            )
        except (RepositoryError, SIEConfigurationError, TranslationConfigurationError) as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Migration failed: {exc}")

    cloned: ClonedRepository | None = st.session_state.get("cloned_repo")
    scan: ScanResult | None = st.session_state.get("scan_result")
    analysis: RepositoryAnalysis | None = st.session_state.get("repo_analysis")
    plan: MigrationPlan | None = st.session_state.get("migration_plan")
    emb_stats: EmbeddingStats | None = st.session_state.get("embedding_stats")
    run_res: MigrationRunResult | None = st.session_state.get("migration_run")

    if not cloned or not scan or not analysis:
        st.info(
            "Enter a public GitHub repository URL in the sidebar and click "
            "**Analyze & Plan** or **Migrate Repo** to begin."
        )
        return

    tab_overview, tab_ast, tab_deps, tab_sie, tab_output = st.tabs(
        [
            "Overview & Plan",
            "AST & API Calls",
            "Dependency Graph",
            "SIE Retrieval & Search",
            "Go Output, Validation & Report",
        ]
    )
    with tab_overview:
        _render_overview_tab(cloned, scan, analysis, plan, emb_stats, run_res)
    with tab_ast:
        _render_ast_tab(analysis)
    with tab_deps:
        _render_dependency_tab(analysis)
    with tab_sie:
        _render_sie_tab(analysis)
    with tab_output:
        _render_output_tab(run_res)


if __name__ == "__main__":
    main()
