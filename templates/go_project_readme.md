# $project_title

> Generated automatically by **Py2Go** from `$source_repo_url` (`$source_branch` @ `$source_commit_sha`).
> Original source repository was preserved untouched in an isolated clone workspace.

## Migration Overview

| Field | Value |
| --- | --- |
| Source Repository | `$source_repo_url` |
| Source Language | `$source_language` |
| Target Language | `$target_language` |
| Go Module | `$go_module_name` |
| Migrated Modules | `$migrated_count` |
| Skipped Modules | `$skipped_count` |
| Validation Status | `$validation_status` |
| Behavioral Parity | `$parity_status` |

## Project Structure

$file_mapping_table

## Superlinked SIE Context Used

- **Embedding Model**: `$sie_embedding_model`
- **Reranker Model**: `$sie_rerank_model`
- **Top Patterns Retrieved**: $sie_patterns_summary

## Build, Format & Test

```bash
# Format all Go sources
gofmt -w .

# Resolve Go module dependencies (if network enabled)
go mod tidy

# Compile the Go project
go build ./...

# Run unit & behavioral parity tests
go test -v ./...
```

## Validation Summary

$validation_summary

## Behavioral Parity Testing

$parity_summary

## Full Machine-Readable Report

See [`migration-report.json`](./migration-report.json) for the complete dependency plan, SIE retrieval/reranking scores, per-file translation metadata, and validation logs.
