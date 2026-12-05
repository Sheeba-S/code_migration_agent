# Py2Go — Autonomous Repository-Level Code Migration Agent

- **Workflow**: Clone public repository into isolated workspace -> AST & NetworkX dependency-wave analysis -> Superlinked SIE embedding retrieval + cross-encoder reranking -> Dependency-ordered Gemini translation into a separate Go project -> Toolchain validation (`gofmt`, `go build`, `go test`) & behavioral parity fixture check -> `migration-report.json` + generated `README.md`.
- **Input**: A public GitHub repository URL (first live demonstration: [`prometheus-pve/prometheus-pve-exporter`](https://github.com/prometheus-pve/prometheus-pve-exporter)), optional behavioral parity JSON fixture, and source/target language adapter pair (`python -> go`).
- **Action**: Parses Python ASTs (imports, classes, functions, API calls, language signals), builds a topological dependency plan with NetworkX, retrieves and reranks idiomatic Go patterns from Superlinked SIE Serverless, feeds dependency signatures + SIE context to Gemini to synthesize a standalone Go project in `output/`, validates with Go tooling, and emits `migration-report.json`.
- **Proof**: Verified end-to-end against `prometheus-pve/prometheus-pve-exporter` with real SIE Serverless embeddings (`Snowflake/snowflake-arctic-embed-l-v2.0`), real SIE reranking (`Qwen/Qwen3-Reranker-0.6B`), real Gemini translation (`gemini-2.5-flash`), automated unit & parity fixture tests, and transparent machine-readable output in `migration-report.json`.

---

## Problem

Migrating a production service from Python to Go is rarely a file-by-file syntax translation problem. Real repositories contain cross-module dependencies, runtime configuration loaders, HTTP routing frameworks, Prometheus metric collectors, and dynamic idioms (`try/except`, generators, inheritance) that break if translated in isolation without architectural context.

## Solution

**Py2Go** is a general-purpose, dependency-aware repository migration agent. Python-to-Go is the first implemented language pair, built behind extensible `SourceLanguageAdapter` and `TargetLanguageAdapter` interfaces so additional source and target languages can be plugged in without rewriting the orchestration engine.

Every migration runs against an **isolated workspace clone** (`workspace/`) and writes into a **separate output project** (`output/<owner>__<repo>-go/`), ensuring the original repository is never modified.

## Architecture

```text
GitHub URL
   │
   ▼
core/repository.py ──► Isolated Clone (workspace/)
   │
   ▼
adapters/python_source.py + core/scanner.py + core/analyzer.py
   │   • Python AST: imports, classes, functions, API calls, signals
   │   • NetworkX DiGraph: internal module edges & leaf-first topological order
   ▼
core/planner.py
   │   • Dependency waves (Tier 0 leaves -> Tier N entrypoints)
   │   • Target Go path & package mapping via TargetLanguageAdapter
   ▼
intelligence/sie_client.py + intelligence/patterns.py
   │   • Stage 1: Dense retrieval via SIE Serverless (Snowflake/snowflake-arctic-embed-l-v2.0)
   │   • Stage 2: Cross-encoder reranking via SIE score (Qwen/Qwen3-Reranker-0.6B)
   ▼
core/translator.py (Google Gemini)
   │   • Translates wave-by-wave using already-migrated Go dependency signatures
   │   • Guided by SIE-reranked Go idioms
   ▼
Separate Output Project (output/<owner>__<repo>-go/)
   ├── go.mod, cmd/..., internal/...
   ├── README.md (generated from templates/go_project_readme.md)
   ├── migration-report.json (core/reporter.py)
   └── Validation & Parity (gofmt, go build, go test, core/parity.py)
```

### Key Modules

- `adapters/base.py`: `SourceLanguageAdapter`, `TargetLanguageAdapter`, `AdapterRegistry`, `MigrationPattern`, `ValidationReport`.
- `adapters/python_source.py`: Python source adapter powered by `core/scanner.py` and `core/analyzer.py`.
- `adapters/go_target.py`: Go target adapter (`go.mod` scaffolding, Go package mapping, generated `README.md` rendering, and `gofmt`/`go build`/`go test` execution).
- `core/analyzer.py`: Python AST parser extracting imports (`internal`, `stdlib`, `external`), classes, methods, functions, categorized API calls (`http`, `metrics`, `cli`, `config`), migration signals, and a `networkx.DiGraph`.
- `core/planner.py`: Computes topological dependency waves so leaf modules are translated before callers.
- `intelligence/sie_client.py`: Superlinked SIE Serverless client performing real dense encoding and `client.score(...)` reranking.
- `intelligence/patterns.py`: Domain-agnostic Python-to-Go idiom corpus (`net/http`, `client_golang`, `gopkg.in/yaml.v3`, `flag`, `errors`, `log/slog`, `httptest`, structs/interfaces).
- `core/translator.py`: Dependency-aware Gemini translator injecting SIE context and already-migrated Go dependency code.
- `core/parity.py`: Mock-upstream HTTP & Prometheus exposition parity harness comparing Python and Go behavior against identical JSON fixtures.
- `core/reporter.py`: Generates `migration-report.json` with full telemetry.
- `app.py`: Interactive Streamlit dashboard.

## How Superlinked SIE Is Used

Py2Go performs **real SIE Serverless inference** (never mocked):

1. **Module Representation**: Each Python file's AST summary (imports, classes, functions, categorized API calls, and structural signals) is formatted into a semantic query document.
2. **Dense Retrieval**: `SIEMigrationClient.embed_texts` encodes both repository modules and the Go idiom pattern corpus using `Snowflake/snowflake-arctic-embed-l-v2.0` (1024-dim L2-normalized vectors).
3. **Cross-Encoder Reranking**: `SIEMigrationClient.retrieve_and_rerank_patterns` sends the top dense candidates to `SIEClient.score` with `Qwen/Qwen3-Reranker-0.6B`.
4. **Prompt Grounding**: The top reranked Go patterns and scores are injected directly into Gemini's translation prompt and logged into `migration-report.json`.

## Installation

### Prerequisites

- Python 3.11+ (tested on Python 3.14)
- Git
- Go 1.22+ (`go` and `gofmt` on `PATH` for live Go compilation/testing validation)
- Superlinked SIE API key and Google Gemini API key

### Setup

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt  # or: sie-sdk streamlit python-dotenv GitPython networkx google-genai

# 3. Configure credentials (never commit .env)
Copy-Item .env.example .env
# Populate SIE_API_KEY, SIE_BASE_URL=https://api.superlinked.com, and GEMINI_API_KEY
```

## Running the Dashboard & First Demonstration

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

1. Keep the default demo URL `https://github.com/prometheus-pve/prometheus-pve-exporter` (a real Python Proxmox VE Prometheus exporter).
2. Click **Analyze & Plan** to inspect AST API calls, NetworkX dependency waves, and live SIE embedding + reranking scores.
3. Click **Migrate Repo** to synthesize a separate Go exporter project under `output/prometheus-pve__prometheus-pve-exporter-go/`, generate its `README.md` and `migration-report.json`, and run validation.

## Validation & Behavioral Parity

- **Toolchain Validation** (`adapters/go_target.py`): Runs `gofmt -w .`, `gofmt -l .`, `go mod tidy`, `go build ./...`, and `go test -v ./...`. If Go is not installed on the host, the validator explicitly reports `skipped_tool_missing` and never fabricates passing results.
- **Behavioral Parity** (`core/parity.py` & `fixtures/pve_exporter_parity.json`): Starts an ephemeral mock HTTP upstream serving identical JSON payloads and compares HTTP status codes, Prometheus metric names/labels/values, and substring assertions across Python and Go implementations.
- **Py2Go Test Suite**:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Roadmap

- Add automated compiler-error repair loop (feeding `go build` / `go test` diagnostics back into Gemini for self-healing iterations).
- Add additional `SourceLanguageAdapter` implementations (TypeScript/Node.js, Ruby) and `TargetLanguageAdapter` implementations (Rust, TypeScript).
- Expand `core/parity.py` with automated CLI golden-output diffing and live container-based target execution.
