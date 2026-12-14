# Architecture Overview

## Design Philosophy

Project Evidence Lab separates **deterministic software engineering** from **AI reasoning**:

- **Deterministic layers (Milestone 1 — implemented):** URL validation, commit SHA resolution, bounded in-memory archive unpacking, Python AST parsing, Global Repository Inventory generation, deterministic `evidence_id` assignment, and commit-pinned GitHub permalink generation.
- **Intelligence & Evaluation layers (Milestones 2–3 — planned):** Hybrid lexical + AST-symbol retrieval, Pydantic-constrained Gemini claim auditing, deterministic citation reference validation, adaptive technical defence, targeted intervention + single-gap reassessment, and 3-condition (`B0`/`B1`/`S1`) experimental benchmarking.

## Consolidated 6-Module Architecture

1. `core/schemas.py` — Pydantic v2 data contracts (`IngestionLimits`, `EvidenceChunk`, `GlobalRepoInventory`, `IngestionSummary`).
2. `core/ingestion.py` — Approved-host HTTP client with manual redirect validation, bounded streaming download, and in-memory ZIP security checks.
3. `core/evidence.py` — Python AST extractor, safe text-chunking fallback, Markdown section splitter, dependency manifest parser (`pyproject.toml`, `requirements*.txt`, `setup.py`), and permalink builder.
4. `core/llm.py` *(Milestone 2)* — Configurable `google-genai` client (`MODEL_ID`, default `gemini-4-hydrogen` subject to live API verification).
5. `core/pipeline.py` *(Milestone 2)* — Hybrid retrieval, Claim Auditor, deterministic citation validator, Adaptive Assessor, Evaluator, and single-gap Reassessment.
6. `core/report.py` *(Milestone 3)* — JSON and self-contained HTML capability evidence report generator.

## Important Technical Boundaries

- A **Global AST Inventory** reduces retrieval blind spots (especially for negative or cross-file claims), **but cannot prove functionality is absent** (e.g., unsupported languages, dynamic imports, or files excluded due to size limits).
- **Deterministic citation validation** guarantees structural reference validity (`evidence_id`, file path, line range, and commit permalink exist in the indexed snapshot). It **does not** prove that the cited code semantically supports an AI judgment.
- **Prompt injection** inside untrusted repository text cannot be eliminated purely by prompt delimiters or JSON schemas; repository content is treated as untrusted data, model tool execution is disabled, and outputs undergo deterministic validation.
