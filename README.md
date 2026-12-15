# Project Evidence Lab

**Project Evidence Lab is a repository-grounded technical claim-auditing and formative assessment system that helps learners and mentors convert project claims into traceable evidence, technical defence and targeted learning interventions.**

Built for the Atrisi **Amplify with AI** 7-day builder challenge (4-day execution sprint) and designed as a potential **complementary component to Atrisi's existing assessment ecosystem**, not as a replacement for human mentors or institutional workflows.

## Core Capabilities

1. **Deterministic Ingestion & AST Evidence Extraction (`core/ingestion.py`, `core/evidence.py`):**
   - Validates public HTTPS GitHub URLs and resolves exact (or caller-pinned) commit SHAs via approved GitHub API/archive hosts with manual redirect checking.
   - Unpacks repository archives purely in memory with compressed (`15 MB`), uncompressed (`30 MB`), per-file (`100 KB`), and file-count (`150`) limits, zip-slip rejection, symlink skipping, secret/binary exclusion, and boundary secret redaction.
   - Extracts Python AST imports/aliases, classes, methods, functions, documentation headings, and runtime/optional/dev dependency manifests into deterministic `snapshot_id` + `evidence_index_id` scoped chunks with commit-pinned GitHub permalinks.
2. **Intelligence Engine & Deterministic Validation (`core/llm.py`, `core/pipeline.py`):**
   - Hybrid TF-IDF + identifier-splitting + AST-symbol/import retrieval within strict character budgets (`LLMContextBudgetError`).
   - Structured JSON-Schema reasoning via `google-genai` Interactions API (`gemini-3.5-flash-lite`, configurable via `MODEL_ID`) with disabled model tool execution, unique instance-tagged `call_id`s, and cumulative multi-client session request budgeting (`MAX_SESSION_MODEL_CALLS = 25`, counting failed attempts and retries).
   - Bounded formative defence (`<=3` core questions with frozen 0–4 rubrics hidden pre-submission, `<=2` adaptive follow-ups, optional single-gap reassessment).
3. **4-Screen Streamlit Application & Report Export (`app.py`, `core/report.py`):**
   - **Screen 1 — Project Intake:** Cached Demonstration mode (default, zero API spend) + Live Repository Analysis (**fails closed** unless both `GEMINI_API_KEY` and `APP_ACCESS_CODE` are configured server-side).
   - **Screen 2 — Evidence Intelligence:** Repository coverage, dependency roles, claim classifications, source excerpts, and commit-pinned GitHub links.
   - **Screen 3 — Adaptive Technical Defence:** Evidence-grounded questions, hidden rubrics pre-submission, live evaluation, adaptive follow-ups, and single-gap reassessment updating live report telemetry.
   - **Screen 4 — Capability Evidence Report:** XSS-escaped self-contained HTML and sanitized JSON downloadable capability reports.

## Prepared Live Demonstration (`pallets/itsdangerous`)

Beyond the cached `dbader/schedule` walkthrough, a verified live-demo repository is prepared for interactive testing:
- **Repository:** `https://github.com/pallets/itsdangerous` (BSD-3-Clause, verified at commit `672971d66a2ef9f85151e53283113f33d642dabd`)
- **Claims (`evaluation/live_demo_itsdangerous.json`):**
  1. *(Supported)* `TimestampSigner.unsign checks signature age against max_age and raises SignatureExpired when expired.`
  2. *(Contradicted)* `HMACAlgorithm uses SHA-512 as its default_digest_method out of the box.`
  3. *(Insufficient Evidence)* `The repository includes side-channel timing benchmarks proving verify_signature resists remote network jitter attacks.`

## Benchmark Summary & Explicit Disclosures

In a frozen 3-condition evaluation across `12` source-verified held-out claims (`theskumar/python-dotenv`, `nanotaboada/python-samples-fastapi-restful`) using `gemini-3.5-flash-lite` (`thinking_level="medium"`):
- **B0 (Ungrounded):** `5/12` accuracy (`0.4167`), Macro F1 `0.3111`, `0` failures.
- **B1 (Naive Alphabetical Context, 18K chars):** `5/12` accuracy (`0.4167`), Macro F1 `0.3443`, `70,784` input tokens, `0` failures.
- **S1 (Project Evidence Lab):** `12/12` accuracy (`1.0000`), Macro F1 `1.0000`, Recall@5 `0.95`, `49,457` input tokens (`-30.1%` vs. B1), `0` citation/execution failures.

**Important Disclosures & Non-Claims:**
- **Not World-First Innovation:** Repository-based portfolio analysis and automated viva questioning exist in prior art (e.g., HackerRank, CodeSignal, Project Viva, ProofFolio). This system combines explicit claim auditing, index-pinned structural citation validation, bounded defence, and single-gap reassessment.
- **No General 100% Accuracy Claim:** Results come from small-scale evaluations (`9` dev claims on 1 repo; `12` held-out claims across 2 Python repos) with observed latency variance (`4.3s–70.4s`) and do not establish general production accuracy.
- **Unvalidated Educational Outcomes:** The 0–4 formative rubric weights, learning interventions, and illustrative mentor time assumptions are not psychometrically or longitudinally validated.
- **No Authorship or Automated Grading:** Static repository inspection does not prove individual authorship, detect cheating, provide validated automated grading, or replace human mentor review.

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
- [Limitations, Prior Art & Security Boundaries](docs/limitations.md)
- [Development Progress Log](docs/PROGRESS.md)
