# Development Progress Log

## Project Location
- Persistent workspace: `/Users/ashish/Projects/project-evidence-lab`
- Git local checkpoint for Milestone 1 (`d5cbfca`); `.gitignore` excludes `.venv/`, `.env`, `.env.*`, secrets, `__pycache__/`, `.pytest_cache/`, and `outputs/`.

## Completed Tasks
### Milestone 1 & Regression Fixes
- [x] Persistent workspace, Git init, isolated Python 3.12.3 `.venv`.
- [x] `core/schemas.py`, `core/ingestion.py`, `core/evidence.py`, `cli_ingest.py`.
- [x] `dbader/schedule` (`82a43db1b938d8fdf60103bd41f329e06c8d3651`) snapshot (`202` chunks, `snapshot_id=565f2c24576e`, `evidence_index_id=4e849da2985d0b48`).

### Milestone 2 — Intelligence Engine & Live Verification (COMPLETE)
- [x] Fixed all 5 code-audit bugs (`repair_prompt` evidence visibility, explicit context budgeting + 1st-chunk cap, full-boundary credential sanitization incl. `AQ.` keys, hardened line/permalink/snapshot validation, deterministic `evidence_index_id` versioning) + secondary reliability telemetry & ID checks.
- [x] Configured `GEMINI_API_KEY` securely in gitignored `.env` (`chmod 600`) via interactive hidden-input script (`scripts/configure_gemini_key.command`).
- [x] Verified **`gemini-3.5-flash-lite`** via `google-genai 3.9.0` `interactions.create` (`thinking_level="medium"`): `9/9` development claims on `dbader/schedule`, `0` validation failures, `0` execution errors, `3` live technical questions with frozen rubrics, answer evaluations (`4/4`, `0/4`, `2/4`, score-manipulation rejected `0/4`), and adaptive follow-up `Q1_F1`.
- [x] Milestone 2 test suite: `46 passed in 2.16s`.

### Milestone 3 — Product Interface, Integration & Benchmarking (COMPLETE Locally)
- [x] Implemented `core/report.py` (`build_html_report`, `export_report_json`, `safe_github_href`) with HTML XSS escaping, secret redaction, cached-demo labeling, and `https://github.com`-only link filtering.
- [x] Implemented institutional 4-screen Streamlit frontend `app.py` (`1. Intake`, `2. Evidence`, `3. Defence`, `4. Report`) + `.streamlit/config.toml` + `.streamlit/secrets.toml.example` + sanitized `demo/cached_schedule_demo.json`.
  - Cached Demonstration mode enabled by default and explicitly badged as cached (`NOT LIVE INFERENCE`).
  - Live mode protected by server-side `GEMINI_API_KEY`, optional `APP_ACCESS_CODE` (`hmac.compare_digest`), `@st.cache_data` snapshot caching, and `last_run_fingerprint` duplicate-rerun protection.
  - Pre-submission rubrics remain hidden; single-gap reassessment supported.
- [x] Verified live UI in browser across both Cached Demo and Live Gemini (`dbader/schedule`, 2 claims) flows; verified invalid URL error handling and report downloads; saved screenshots under `outputs/screenshots/` (`screen1_intake.png`, `screen1_invalid_url_error.png`, `screen2_evidence.png`, `screen3_defence.png`, `screen4_report.png`).
- [x] Ran frozen 3-condition held-out benchmark (`evaluation/heldout_claims.json`, `12` source-verified claims across `theskumar/python-dotenv` and `nanotaboada/python-samples-fastapi-restful`, `gemini-3.5-flash-lite`, `thinking_level="medium"`, `outputs/benchmark_results.json`, `outputs/benchmark_summary.csv`):
  - **B0 (Ungrounded LLM):** `5/12` accuracy (`0.4167`), Macro F1 `0.3111`, False-Supported `0.0`, Failures `0`, Avg Latency `20,712.15 ms`, Input Tokens `1,550`, Paid Est `$0.021164`.
  - **B1 (Naive Alphabetical Full-Context, 18K chars):** `5/12` accuracy (`0.4167`), Macro F1 `0.3443`, False-Supported `0.0` (`1` false contradiction on `H_FA_6`), Citation Validity `1.0`, Failures `0`, Avg Latency `19,335.14 ms`, Input Tokens `70,784`, Paid Est `$0.048464`.
  - **S1 (Project Evidence Lab):** **`12/12` accuracy (`1.0000`)**, **Macro F1 `1.0000`**, False-Supported `0.0`, Structural Citation Validity `1.0`, Retrieval Recall@5 `0.95` (`100%` human-confirmed semantic relevance across all `11` cited IDs), Failures `0`, Avg Latency `28,349.06 ms`, Input Tokens `49,457` (`30.1%` fewer than B1), Paid Est `$0.034589` (`28.6%` cheaper than B1).
- [x] Executed full automated test suite after all edits: **`55 passed in 4.32s`** (`outputs/pytest_results.txt`), covering unit, regression, fail-closed auth, cumulative multi-client API budget, unique call IDs, `_refresh_report_object()` telemetry recomputation, pinned commit ingestion, HTML/JSON sanitization, Streamlit `AppTest`, and benchmark metric tests.
- [x] Pre-deployment security & reproducibility audit fixes verified (`55/55` tests + live browser check of fail-closed `APP_ACCESS_CODE` gate and `200 OK` HTML report download):
  - Live mode now fails closed whenever `APP_ACCESS_CODE` is unset on Screen 1 and Screen 3.
  - Cumulative session request budget (`session_model_calls_used`, `MAX_SESSION_MODEL_CALLS=25`) tracks all Screen 1, Screen 3, follow-up, reassessment, retry, and failed attempts via `prior_calls_used`.
  - `_refresh_report_object()` recomputes `call_metrics`, `total_latency_ms`, `total_input_tokens`, `total_output_tokens`, `total_thought_tokens`, `estimated_paid_usd`, and `redaction_notices` after Screen 3 updates.
  - `GeminiStructuredClient` and `MockStructuredClient` emit globally unique instance-tagged `call_id`s (`call_001_<tag>`).
  - `cli_ingest.py --commit` and `evaluation/run_benchmark.py --prepare-snapshots` regenerate exact pinned held-out snapshots cleanly.
  - `requirements.txt` pins exact tested dependency versions (`pydantic==2.14.4`, `httpx==0.29.0`, `pytest==9.2.0`, `google-genai==3.9.0`, `scikit-learn==1.10.0`, `streamlit==1.68.0`).
- [x] Updated `README.md`, `docs/architecture.md`, `docs/limitations.md`, and packaged sanitized `outputs/milestone3_review_package.zip`.

## Benchmark Repositories Recorded (Held-Out Untouched During Development)
1. **Development:** `dbader/schedule` (`MIT`, `master`, `82a43db1b938d8fdf60103bd41f329e06c8d3651`)
2. **Held-out #1:** `theskumar/python-dotenv` (`BSD-3-Clause`, `main`, `4fbc6ff07215367ece731006855e732d1405992c`)
3. **Held-out #2:** `nanotaboada/python-samples-fastapi-restful` (`MIT`, `master`, `9cd33172d9238ad945cd0f7eda8bde30fb6c8666`)

## Next Milestone (Deployment / Publication — Awaiting User Auth & Approval)
- Push clean local commit on `main` to a GitHub repository, connect to Streamlit Community Cloud (`app.py`), configure server secrets (`GEMINI_API_KEY`, `APP_ACCESS_CODE`, `MODEL_ID="gemini-3.5-flash-lite"`), verify live deployment in a clean browser, and finalize pitch slides/demo video.
