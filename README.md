# Project Evidence Lab

**From project submissions to demonstrable human capability.**

Project Evidence Lab is an evidence-grounded technical claim auditing and capability assessment system built for the Atrisi **Amplify with AI** 7-day builder challenge (4-day execution sprint).

## Capabilities Implemented (Milestones 1–3)

1. **Deterministic Ingestion & AST Evidence Extraction (`core/ingestion.py`, `core/evidence.py`):**
   - Validates public GitHub repository URLs and resolves exact commit SHAs via approved HTTPS GitHub endpoints.
   - Unpacks repository archives purely in memory with compressed/uncompressed bounds, path-traversal rejection, symlink skipping, secret/binary exclusion, and boundary secret redaction.
   - Extracts Python AST imports/aliases, classes, methods, functions, documentation sections, and runtime/optional/dev dependency manifests into deterministic `snapshot_id` + `evidence_index_id` scoped chunks with commit-pinned GitHub permalinks.
2. **Intelligence Engine & Deterministic Validation (`core/llm.py`, `core/pipeline.py`):**
   - Hybrid TF-IDF + identifier-splitting + AST-symbol/import retrieval with strict context-budget enforcement.
   - Structured Gemini reasoning (`google-genai` Interactions API, `gemini-3.5-flash-lite` verified live) with `ConfigDict(extra="forbid")` schemas and deterministic citation validation.
   - Bounded adaptive technical defence (`<=3` initial questions with frozen rubrics hidden prior to submission, rubric-based `0–4` grading, `<=2` follow-ups, optional single-gap reassessment).
3. **4-Screen Streamlit Application & Reporting (`app.py`, `core/report.py`):**
   - **Screen 1 — Project Intake:** Cached Demonstration mode (default for public visitors) + server-protected Live Repository Analysis with duplicate-rerun and session-budget guards.
   - **Screen 2 — Evidence Intelligence:** Repository coverage, dependency roles, claim classifications, source excerpts, and commit-pinned GitHub links.
   - **Screen 3 — Adaptive Technical Defence:** Evidence-grounded questions, hidden rubrics pre-submission, live evaluation, adaptive follow-ups, and single-gap reassessment.
   - **Screen 4 — Capability Evidence Report:** XSS-escaped self-contained HTML and sanitized JSON downloadable reports.

> **Important Scope Notice:** Project Evidence Lab connects static repository evidence with rubric-based technical defence. It does not establish individual authorship, detect cheating, or make automated hiring decisions.

## Local Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Configure local secrets (gitignored) for live analysis (GEMINI_API_KEY + APP_ACCESS_CODE)
./scripts/configure_gemini_key.command

# Run automated unit & UI integration tests
pytest -v

# Regenerate pinned held-out snapshots & reproduce the B0 / B1 / S1 benchmark
python -m evaluation.run_benchmark --claims evaluation/heldout_claims.json --prepare-snapshots
python -m evaluation.run_benchmark --claims evaluation/heldout_claims.json --out-dir outputs

# Or ingest each held-out repository individually at its exact pinned commit SHA:
# python cli_ingest.py https://github.com/theskumar/python-dotenv --commit 4fbc6ff07215367ece731006855e732d1405992c --out outputs/heldout_dotenv.json
# python cli_ingest.py https://github.com/nanotaboada/python-samples-fastapi-restful --commit 9cd33172d9238ad945cd0f7eda8bde30fb6c8666 --out outputs/heldout_fastapi.json

# Launch the 4-screen Streamlit interface
streamlit run app.py
```

## Documentation

- [Architecture](docs/architecture.md)
- [Limitations & Security Boundaries](docs/limitations.md)
- [Development Progress Log](docs/PROGRESS.md)
