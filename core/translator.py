"""Gemini-powered dependency-aware repository translator guided by SIE retrieval."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from adapters.base import MigrationPattern, TargetLanguageAdapter
from core.analyzer import FileAnalysis, RepositoryAnalysis
from core.planner import MigrationPlan, MigrationStep
from core.scanner import read_python_source
from intelligence.sie_client import RetrievedPattern, SIEMigrationClient

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


class TranslationConfigurationError(ValueError):
    """Raised when GEMINI_API_KEY is missing or translation configuration is invalid."""


class _GeneratedGoPayload(BaseModel):
    go_code: str = Field(description="Complete, compilable Go source file without placeholders or stubs.")
    test_code: str = Field(default="", description="Complete Go unit test file or empty string.")
    notes: str = Field(description="1-3 sentences summarizing the Go design and SIE patterns applied.")


@dataclass
class FileMigrationResult:
    """Outcome of migrating (or skipping) a single repository file."""

    source_path: str
    module_name: str
    target_path: str | None
    target_package: str | None
    wave: int
    status: str  # migrated | skipped | failed
    notes: str = ""
    test_file_path: str | None = None
    retrieved_patterns: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


def _strip_code_fences(raw: str) -> str:
    """Remove accidental markdown code fences if present."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    return text.strip()


def _normalize_go_imports(go_code: str) -> str:
    """Ensure bare domain-qualified Go import paths inside import blocks are double-quoted."""
    lines = go_code.splitlines()
    in_import_block = False
    fixed: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped == "import (":
            in_import_block = True
            fixed.append(line)
            continue
        if in_import_block and stripped == ")":
            in_import_block = False
            fixed.append(line)
            continue
        if (
            in_import_block
            and stripped
            and not stripped.startswith(('"', "//", "_ ", ". "))
            and "/" in stripped
            and " " not in stripped
        ):
            indent = line[: len(line) - len(line.lstrip())]
            fixed.append(f'{indent}"{stripped}"')
            continue
        fixed.append(line)
    return "\n".join(fixed)


def _summarize_generated_go(go_code: str, max_chars: int = 3500) -> str:
    """Keep generated Go dependency context compact and focused on exported symbols."""
    if len(go_code) <= max_chars:
        return go_code
    lines = go_code.splitlines()
    kept = [
        line
        for line in lines
        if line.startswith(("package ", "type ", "func ", "const ", "var ", "//"))
        or "struct {" in line
        or "interface {" in line
    ]
    summary = "\n".join(kept)
    if len(summary) > max_chars:
        return summary[:max_chars] + "\n// ... truncated ..."
    return summary


def _format_sie_context(patterns: list[RetrievedPattern]) -> str:
    if not patterns:
        return "No external Go patterns retrieved."
    blocks: list[str] = []
    for idx, pat in enumerate(patterns, start=1):
        rerank_info = (
            f"rerank_score={pat.rerank_score:.4f} ({pat.rerank_model})"
            if pat.reranked and pat.rerank_score is not None
            else "rerank=not_applied"
        )
        blocks.append(
            f"[Pattern {idx}: {pat.title} | id={pat.pattern_id} | "
            f"embed_score={pat.embedding_score:.4f} | {rerank_info}]\n"
            f"Guidance: {pat.guidance}\n"
            f"Reference Idiom:\n{pat.target_example}"
        )
    return "\n\n".join(blocks)


def _format_dependency_context(
    step: MigrationStep,
    generated_files: dict[str, str],
    go_module_name: str,
) -> str:
    if not step.depends_on_target_files:
        return "None (this is a leaf module with no internal migrated dependencies)."
    sections: list[str] = []
    for rel_go_path in step.depends_on_target_files:
        code = generated_files.get(rel_go_path)
        if not code:
            continue
        pkg_dir = Path(rel_go_path).parent.as_posix()
        import_path = f"{go_module_name}/{pkg_dir}" if pkg_dir != "." else go_module_name
        sections.append(
            f"### Dependency File: `{rel_go_path}` (Go import path: `\"{import_path}\"`)\n"
            f"```go\n{_summarize_generated_go(code)}\n```"
        )
    return "\n\n".join(sections) if sections else "None"


def _build_translation_prompt(
    *,
    step: MigrationStep,
    file_analysis: FileAnalysis,
    python_source: str,
    plan: MigrationPlan,
    retrieved_patterns: list[RetrievedPattern],
    generated_files: dict[str, str],
) -> str:
    """Construct the dependency-aware, SIE-guided migration prompt for Gemini."""
    target_path = step.target_path or ""
    pkg_dir = Path(target_path).parent.as_posix()
    import_path = f"{plan.target_module_name}/{pkg_dir}" if pkg_dir != "." else plan.target_module_name

    # Provide full target package map so cross-package imports never hallucinate paths.
    package_map = "\n".join(
        f"- `{s.module_name}` -> `{s.target_path}` (package `{s.target_package}`, import `\"{plan.target_module_name}/{Path(s.target_path).parent.as_posix()}\"`)"
        for s in plan.steps
        if s.action == "migrate" and s.target_path
    )

    ast_overview = (
        f"Source Path: {file_analysis.relative_path}\n"
        f"Python Module: {file_analysis.module_name}\n"
        f"Dependency Wave: {step.wave}\n"
        f"Classes: {', '.join(c.name for c in file_analysis.classes) or 'None'}\n"
        f"Functions: {', '.join(f.name for f in file_analysis.functions) or 'None'}\n"
        f"Imports: {', '.join(i.module for i in file_analysis.imports) or 'None'}\n"
        f"API Calls: {', '.join(dict.fromkeys(c.target for c in file_analysis.api_calls[:30])) or 'None'}\n"
        f"Signals: {file_analysis.migration_signals or '{}'}"
    )

    return f"""You are Py2Go, a principal Go systems engineer migrating a Python repository to idiomatic, compilable Go.

## Target Assignment
- Go Module Name: `{plan.target_module_name}`
- Target File Path: `{target_path}`
- Target Go Package: `{step.target_package}`
- Import Path of This Package: `"{import_path}"`

## Repository Package Map (Authoritative)
{package_map}

## AST Structural Analysis
{ast_overview}

## Already-Migrated Internal Dependencies (Reuse Exact Exported Symbols & Signatures!)
{_format_dependency_context(step, generated_files, plan.target_module_name)}

## Superlinked SIE Retrieved & Reranked Go Idiom Patterns
{_format_sie_context(retrieved_patterns)}

## Original Python Source (`{file_analysis.relative_path}`)
```python
{python_source}
```

## Migration Requirements
1. Write complete, idiomatic, compilable Go 1.22 code for `{target_path}` using `package {step.target_package}`.
2. NEVER output placeholders, stubs, or comments like `// Go code goes here` or `// TODO`. Implement every class, function, method, flag, and error branch in the Python file completely.
3. All Go import paths MUST be valid double-quoted strings (for example `"gopkg.in/yaml.v3"`).
4. Reuse the exact exported types, constructors, and functions from the already-migrated dependency files listed above; do NOT redeclare types owned by another package.
5. Only import external Go modules that are standard library, inside `{plan.target_module_name}/...`, `github.com/prometheus/client_golang/...`, or `gopkg.in/yaml.v3`. Avoid unnecessary third-party libraries (prefer standard `net/http`, `encoding/json`, `flag`, `log/slog`, `crypto/tls`, `net/url`).
6. Ensure all imports and variables are used (Go fails to compile unused imports/variables).
7. Preserve behavioral semantics (CLI flags, HTTP routes/status codes, config parsing, metric names/labels/values, error handling).
8. If this file contains core business logic, config parsing, HTTP handlers, or collectors (not a tiny 5-line entrypoint), also provide a focused, self-contained `test_code` (using `testing` and `net/http/httptest` where applicable, in `package {step.target_package}`) that compiles and runs offline without real network calls. Otherwise leave `test_code` as `""`.

Return strict JSON with keys:
- `go_code` (string): complete Go source file content
- `test_code` (string): complete Go test file content or `""`
- `notes` (string): 1-3 concise sentences explaining the Go design and which SIE patterns guided it
"""


class RepositoryTranslator:
    """Executes a dependency-aware repository migration using SIE + Gemini."""

    def __init__(
        self,
        *,
        gemini_api_key: str | None = None,
        gemini_model: str = DEFAULT_GEMINI_MODEL,
    ) -> None:
        load_dotenv(override=True)
        resolved_key = (
            (gemini_api_key or os.getenv("GEMINI_API_KEY") or "")
            .strip()
            .strip('"')
            .strip("'")
        )
        if not resolved_key:
            raise TranslationConfigurationError(
                "GEMINI_API_KEY is missing. Set it in your .env file before running translation."
            )
        self.gemini_model = gemini_model
        self._genai_client = genai.Client(api_key=resolved_key)

    def _generate_go_module(self, prompt: str, *, max_attempts: int = 4) -> dict[str, str]:
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                response = self._genai_client.models.generate_content(
                    model=self.gemini_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=_GeneratedGoPayload,
                        temperature=0.1,
                    ),
                )
                raw_text = (response.text or "").strip()
                payload = json.loads(raw_text)
                go_code = _normalize_go_imports(
                    _strip_code_fences(str(payload.get("go_code", "")))
                )
                if (
                    not go_code
                    or "// Go code goes here" in go_code
                    or not go_code.lstrip().startswith("package ")
                ):
                    raise ValueError("Gemini returned incomplete or stubbed go_code")
                return {
                    "go_code": go_code,
                    "test_code": _strip_code_fences(str(payload.get("test_code", ""))),
                    "notes": str(payload.get("notes", "")).strip(),
                }
            except Exception as exc:
                last_exc = exc
                msg = str(exc).upper()
                is_transient = any(
                    tok in msg
                    for tok in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "STUBBED", "INCOMPLETE")
                )
                if attempt < max_attempts and is_transient:
                    time.sleep(2.0 ** attempt)
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def execute_plan(
        self,
        *,
        plan: MigrationPlan,
        analysis: RepositoryAnalysis,
        target_adapter: TargetLanguageAdapter,
        sie_client: SIEMigrationClient,
        output_dir: Path,
        use_reranker: bool = True,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> list[FileMigrationResult]:
        """Translate all planned modules in dependency order into ``output_dir``."""
        target_adapter.scaffold_project(
            output_dir, plan.target_module_name, analysis
        )

        patterns: list[MigrationPattern] = target_adapter.default_patterns()
        pattern_embeddings = sie_client.embed_texts(
            [p.to_retrieval_text() for p in patterns],
            is_query=False,
        )

        file_by_mod = {fa.module_name: fa for fa in analysis.files}
        generated_files: dict[str, str] = {}
        results: list[FileMigrationResult] = []
        total_steps = len(plan.steps)

        for idx, step in enumerate(plan.steps, start=1):
            if progress_callback:
                progress_callback(idx, total_steps, step.source_path)

            if step.action == "skip":
                results.append(
                    FileMigrationResult(
                        source_path=step.source_path,
                        module_name=step.module_name,
                        target_path=None,
                        target_package=None,
                        wave=step.wave,
                        status="skipped",
                        notes=step.skip_reason,
                    )
                )
                continue

            fa = file_by_mod[step.module_name]
            src_file = analysis.repo_root / fa.relative_path
            python_source = read_python_source(src_file)

            retrieved = sie_client.retrieve_and_rerank_patterns(
                fa.embedding_text,
                patterns,
                pattern_embeddings=pattern_embeddings,
                candidate_k=5,
                top_k=3,
                use_reranker=use_reranker,
            )
            retrieved_dicts = [asdict(r) for r in retrieved]

            prompt = _build_translation_prompt(
                step=step,
                file_analysis=fa,
                python_source=python_source,
                plan=plan,
                retrieved_patterns=retrieved,
                generated_files=generated_files,
            )

            try:
                generated = self._generate_go_module(prompt)
                go_code = generated["go_code"]
                if not go_code:
                    raise ValueError("Gemini returned empty go_code")

                assert step.target_path is not None
                out_file = output_dir / step.target_path
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_text(go_code + "\n", encoding="utf-8")
                generated_files[step.target_path] = go_code

                test_rel_path: str | None = None
                test_code = generated["test_code"]
                if test_code and not step.target_path.endswith("_test.go"):
                    test_rel_path = step.target_path[:-3] + "_test.go"
                    test_file = output_dir / test_rel_path
                    test_file.write_text(test_code + "\n", encoding="utf-8")

                results.append(
                    FileMigrationResult(
                        source_path=step.source_path,
                        module_name=step.module_name,
                        target_path=step.target_path,
                        target_package=step.target_package,
                        wave=step.wave,
                        status="migrated",
                        notes=generated["notes"],
                        test_file_path=test_rel_path,
                        retrieved_patterns=retrieved_dicts,
                    )
                )
            except Exception as exc:
                err_text = str(exc)
                if any(
                    tok in err_text
                    for tok in ("API_KEY_INVALID", "API key not valid", "PERMISSION_DENIED")
                ):
                    raise TranslationConfigurationError(
                        "Gemini rejected GEMINI_API_KEY (API key not valid). "
                        "Check GEMINI_API_KEY in your .env file and restart or re-run."
                    ) from exc
                results.append(
                    FileMigrationResult(
                        source_path=step.source_path,
                        module_name=step.module_name,
                        target_path=step.target_path,
                        target_package=step.target_package,
                        wave=step.wave,
                        status="failed",
                        error=err_text,
                        retrieved_patterns=retrieved_dicts,
                    )
                )

        return results
