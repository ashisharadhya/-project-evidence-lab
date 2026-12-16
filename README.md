# Project Evidence Lab

**Project Evidence Lab is a repository-grounded technical claim-auditing and formative assessment system that helps learners and mentors convert project claims into traceable evidence, technical defence and targeted learning interventions.**

Core closed-loop workflow: **Claim → Evidence → Defence → Intervention → Reassessment**.

> **Atrisi Positioning Notice:** Built for the Atrisi **Amplify with AI** 7-day builder challenge (executed in a 4-day sprint) and designed as a **potential complementary component** to Atrisi's existing student capability and institutional assessment ecosystem—not a replacement. Atrisi has **not** requested, endorsed, or agreed to adopt this product.

---

## 1. Problem Statement & Target Users

Generative AI and AI coding tools allow students to assemble impressive software portfolios rapidly, making it difficult for evaluators to distinguish between:
1. Features a student claims to have built vs. what the repository source actually implements.
2. Superficial library imports or documentation text vs. executable logic and test/benchmark evidence.
3. Surface-level project polish vs. genuine student technical understanding.

**Target Users:**
- **Learners / Students:** Verify that project claims match actual code before placements/vivas and identify concrete learning gaps via targeted interventions.
- **Faculty Mentors & Placement Evaluators:** Inspect source-pinned evidence excerpts and structured formative defence records instead of manually reading entire student repositories from scratch.

---

## 2. Actual Differentiation & Prior Art Context

Repository-grounded assessment and portfolio verification already exist in prior art—including industry coding platforms (**HackerRank**, **CodeSignal**) and AI portfolio/viva tools (**Project Viva**, **ProofFolio**). Project Evidence Lab does **not** claim world-first innovation. Its practical engineering differentiation lies in combining:
1. **Explicit Technical Claim Auditing** (`supported` / `contradicted` / `insufficient_evidence` separated cleanly from `execution_error` and `validation_failed`).
2. **Commit-Pinned & Index-Versioned Citation Validation** (every citation checked deterministically against `visible_ids`, `snapshot_id`, `evidence_index_id`, file line counts, and regenerated `https://github.com/...` permalinks).
3. **Conservative Epistemic Discipline** (imports != usage, test files != passing tests, README assertions != implementation, absence of retrieved evidence != proof of non-existence).
4. **Connected Formative Assessment** (frozen 0–4 rubrics hidden pre-submission, bounded adaptive follow-ups `<=2`, targeted interventions, and single-gap reassessment).

---

## 3. System Architecture & Workflow

```mermaid
flowchart TB
    U["Learner / Mentor UI (Streamlit 4 Screens)"] -->|"Cached Mode (Default)"| DEMO["demo/cached_schedule_demo.json (0 API Calls)"]
    U -->|"Live Mode (APP_ACCESS_CODE + Quotas)"| ING["core/ingestion.py (HTTPS GitHub Only, In-Memory ZIP, Bounds)"]
    ING --> EV["core/evidence.py (AST Inventory, Fallback Chunker, Secret Redaction)"]
    EV --> RET["HybridEvidenceRetriever (TF-IDF + Identifier Split + AST Symbols)"]
    RET --> PIPE["core/pipeline.py (Budgeted Prompts & Citation Validator)"]
    PIPE <-->|"JSON Schema / Zero Tools"| LLM["core/llm.py (gemini-3.5-flash-lite via google-genai)"]
    PIPE --> REP["core/report.py (XSS-Safe HTML & Sanitized JSON Exports)"]
```

```mermaid
flowchart LR
    C["1. Claim Intake"] --> E["2. Commit-Pinned Evidence & Audit"]
    E --> D["3. Hidden-Rubric Defence"]
    D --> I["4. Gap & Learning Intervention"]
    I --> R["5. Single-Gap Reassessment & Report"]
```

### Technology Stack (Pinned Tested Versions on Python 3.12.3)

| Layer | Implementation |
| :--- | :--- |
| Frontend & State | `streamlit==1.68.0` |
| Data Contracts | `pydantic==2.14.4` (`ConfigDict(extra="forbid")` on AI outputs) |
| AI SDK & Model | `google-genai==3.9.0` (`interactions.create`, `gemini-3.5-flash-lite`, `thinking_level="medium"`) |
| HTTP & Archive | `httpx==0.29.0` + stdlib `zipfile`, `ast`, `tomllib` |
| Hybrid Retrieval | `scikit-learn==1.10.0` (TF-IDF) + AST symbol/alias signals |
| Verification | `pytest==9.2.0` (`56` automated tests) |

---

## 4. Installation, Configuration & Running Locally

### Installation
```bash
git clone <repository-url> project-evidence-lab
cd project-evidence-lab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Environment & Secrets Configuration (Never Commit Credentials)
Create a gitignored `.env` (see [`.env.example`](.env.example)) or Streamlit Cloud Secrets (see [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example)):
- `ENABLE_LIVE_INFERENCE`: Keep `false` (or unset) on public deployments so the app defaults strictly to **Cached Demonstration Mode** with live inference disabled. Set `true` only on controlled single-process instances.
- `GEMINI_API_KEY`: Google AI Studio key (used only when live inference is enabled).
- `APP_ACCESS_CODE`: **Required** server passcode whenever `ENABLE_LIVE_INFERENCE=true`; Live mode fails closed when unset.
- `MODEL_ID`: `gemini-3.5-flash-lite` (default verified model).
- `APP_MAX_MODEL_CALLS`: Single-process reservation cap (default `120`; combined with `MAX_SESSION_MODEL_CALLS = 25` and `MAX_LIVE_RUNS_PER_SESSION = 2`). Note: process-local memory resets on restart and does not coordinate across multi-worker instances.
- `GITHUB_TOKEN`: Optional read-only GitHub token to raise API limits from `60/hr` to `5,000/hr`.

### Run Automated Tests & Launch UI
```bash
# Run full automated test suite (56 tests)
.venv/bin/pytest -v

# Launch 4-screen Streamlit interface
.venv/bin/streamlit run app.py
```

---

## 5. Demonstration Instructions

1. **Cached Demonstration Mode (Default, Instant, Zero API Calls):**
   - Click **Load Cached Demonstration** on Screen 1 to inspect the pre-computed `dbader/schedule@82a43db1` assessment across all 4 screens and export HTML/JSON reports.
2. **Live Demonstration Scenario (`pallets/itsdangerous`):**
   - Verified scenario stored in [`evaluation/live_demo_itsdangerous.json`](evaluation/live_demo_itsdangerous.json) (commit `672971d66a2ef9f85151e53283113f33d642dabd`):
     - **Supported:** `TimestampSigner.unsign checks signature age against max_age and raises SignatureExpired when expired.`
     - **Contradicted:** `HMACAlgorithm uses SHA-512 as its default_digest_method out of the box.`
     - **Insufficient Evidence:** `The repository includes side-channel timing benchmarks proving verify_signature resists remote network jitter attacks.`

---

## 6. Benchmark Methodology, Results & Limitations

Using frozen prompts and `gemini-3.5-flash-lite` (`thinking_level="medium"`) across **12 manually verified held-out claims** (`theskumar/python-dotenv`, `nanotaboada/python-samples-fastapi-restful`):

| Condition | Accuracy | Macro F1 | Citation Validity | Recall@5 | Failures | Avg Latency | Input Tokens | Paid Est. (USD) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **B0** (Ungrounded) | `5/12` (`0.4167`) | `0.3111` | N/A | N/A | `0` | `20,712.15 ms` | `1,550` | `$0.021164` |
| **B1** (Naive Alphabetical Full-Context, 18K chars) | `5/12` (`0.4167`) | `0.3443` | `1.0` | N/A | `0` | `19,335.14 ms` | `70,784` | `$0.048464` |
| **S1** (Project Evidence Lab) | **`12/12` (`1.0000`)** | **`1.0000`** | `1.0` | `0.95` | `0` | `28,349.06 ms` | `49,457` (`-30.13%` vs. B1) | `$0.034589` (`-28.63%` vs. B1) |

- **Latency Trade-Off:** S1 increased average claim latency by **+46.62%** vs. B1 (`28.35s` vs. `19.34s`) due to larger structured rubric/citation prompts and per-call API variance (`4.3s–70.4s`).
- **Reproducibility Commands (exact pinned commits):**
  ```bash
  .venv/bin/python -m evaluation.run_benchmark --claims evaluation/heldout_claims.json --prepare-snapshots
  .venv/bin/python -m evaluation.run_benchmark --claims evaluation/heldout_claims.json --out-dir outputs
  # Individual pinned ingestion:
  # .venv/bin/python cli_ingest.py https://github.com/theskumar/python-dotenv --commit 4fbc6ff07215367ece731006855e732d1405992c --out outputs/heldout_dotenv.json
  # .venv/bin/python cli_ingest.py https://github.com/nanotaboada/python-samples-fastapi-restful --commit 9cd33172d9238ad945cd0f7eda8bde30fb6c8666 --out outputs/heldout_fastapi.json
  ```

---

## 7. Security, Limitations & Future Institutional Pilot Proposal

- **Security & Privacy:** Approved HTTPS GitHub hosts only; `follow_redirects=False`; in-memory ZIP limits (`15 MB` compressed / `30 MB` uncompressed / `150` files / `100 KB` file cap); zero execution of untrusted code; disabled LLM tools; regex secret redaction at boundaries (defense-in-depth, not guaranteed exhaustive); public deployments default to Cached Demo with live inference disabled (`ENABLE_LIVE_INFERENCE=false`); fail-closed `APP_ACCESS_CODE`; single-process `@st.cache_resource` slot reservation (does not coordinate across multiple workers or survive restarts) + session budgets; XSS-escaped HTML exports.
- **Limitations & Non-Claims:** Small benchmark (`12` held-out + `9` dev claims); `B1` is a deliberately naive alphabetical baseline; structural citation validation does not prove semantic correctness; Python/Markdown/manifests only; rubric scores, learning outcomes, and mentor time-savings assumptions remain **unvalidated**; system does **not** verify authorship, detect cheating, or replace human mentors.
- **Future Institutional Pilot Proposal:** A bounded opt-in pilot with a small cohort of mentors and learners (e.g., 20–30 capstone repositories) comparing mentor triage time, human agreement with claim classifications, and pre/post-reassessment provisional rubric score progression—before any institutional workflow integration.

## Documentation Index

- [`docs/architecture.md`](docs/architecture.md)
- [`docs/limitations.md`](docs/limitations.md)
- [`docs/PROGRESS.md`](docs/PROGRESS.md)
- [`docs/SUBMISSION_GUIDE.md`](docs/SUBMISSION_GUIDE.md)
