# Architecture Overview

## Design Philosophy

Project Evidence Lab separates **deterministic software engineering** from **AI reasoning**:

- **Deterministic layers:** URL validation, optional commit-pinned SHA resolution (`commit_sha`), bounded in-memory archive unpacking, Python AST parsing, Global Repository Inventory (`snapshot_id` + `evidence_index_id` scoped), secret redaction at model-input/export boundaries, hybrid TF-IDF + AST-symbol/alias retrieval, deterministic citation validation, and bounded assessment session limits (`max_questions=3`, `max_follow_ups=2`, cumulative `max_model_calls=25`).
- **AI reasoning layers:** Structured JSON-Schema-constrained calls via `google-genai` Interactions API (`gemini-3.5-flash-lite` verified live default, configurable via `MODEL_ID` and `thinking_level`) for Claim Auditing, Adaptive Question Generation, Rubric-Based Answer Evaluation, Follow-Ups, and Single-Gap Reassessment—with all tool execution (web browsing, code execution, filesystem access) disabled.
- **UI, Reporting & Evaluation layers:** 4-screen Streamlit frontend (`app.py`) defaulting to Cached Demonstration Mode, failing closed when `APP_ACCESS_CODE` is unset, XSS-escaped HTML/JSON report export (`core/report.py`), and 3-condition (`B0`/`B1`/`S1`) held-out experimental benchmarking (`evaluation/run_benchmark.py`).

## Consolidated 6-Module Architecture

1. `core/schemas.py` — Strict Pydantic v2 contracts (`ConfigDict(extra="forbid")` on LLM outputs) covering ingestion, retrieval, claim audits, citations, rubrics, evaluations, and reports.
2. `core/ingestion.py` — Approved-host HTTP client with manual redirect validation, optional pinned `commit_sha` archive download, bounded streaming, and in-memory ZIP security checks.
3. `core/evidence.py` — Snapshot-isolated Python AST extractor (distinguishing runtime, optional, and dev dependencies), safe fallback chunker, `sanitize_text_for_model` secret redaction, `HybridEvidenceRetriever` (identifier splitting + TF-IDF + AST symbol/import alias boosts + context budget), and compact Global Inventory prompt formatter.
4. `core/llm.py` — Configurable `GeminiStructuredClient` (`google-genai` Interactions API) with key-safe error handling, bounded retries, instance-tagged unique `call_id`s, cumulative `prior_calls_used` request budgeting across multiple client instances (counting failed attempts and retries), token/latency telemetry, reference cost estimation, and explicit `MockStructuredClient` (`is_mock=True`).
5. `core/pipeline.py` — `validate_evidence_references`, `audit_claim` (with max 1 bounded repair attempt), `generate_questions` (frozen rubrics before answers), `evaluate_answer` (prompt-injection-resistant grading), and `AssessmentSession` (enforcing follow-up cap = 2 and single-gap reassessment).
6. `core/report.py` — JSON and self-contained, HTML-escaped capability evidence report generator restricting all links to `https://github.com`.

## Important Technical Boundaries

- A **Global AST Inventory** reduces retrieval blind spots, **but cannot prove functionality is absent** (e.g., unsupported languages, dynamic imports, or files excluded due to size limits).
- **Deterministic citation validation** guarantees structural reference validity (`evidence_id`, `snapshot_id`, `evidence_index_id`, model visibility, file path, line range, and commit permalink). It **does not** prove that the cited code semantically supports an AI judgment.
- **Prompt injection** inside untrusted repository text or student answers cannot be eliminated purely by delimiters or JSON schemas; untrusted inputs are isolated inside explicit tags, model tool capabilities are disabled, and outputs undergo strict schema and citation validation.
