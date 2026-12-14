# Development Progress Log

## Project Location
- Persistent workspace: `/Users/ashish/Projects/project-evidence-lab`
- Git initialized locally; `.gitignore` excludes `.venv/`, `.env*`, secrets, `__pycache__/`, `.pytest_cache/`, and `outputs/`.

## Completed Tasks (Milestone 1)
- [x] Independent strategic, market, technical, and research methodology review.
- [x] Persistent workspace setup, local Git initialization, isolated Python 3.12.3 `.venv`, and `requirements.txt`.
- [x] Implemented `core/schemas.py`, `core/ingestion.py`, `core/evidence.py`, `cli_ingest.py`, and `pyproject.toml`.
- [x] Implemented and executed 31 deterministic unit tests in `tests/test_ingestion_and_evidence.py` (`31 passed in 0.57s` / `0.48s` via `pytest -q`).
- [x] Executed live GitHub smoke test on `dbader/schedule` (`82a43db1b938d8fdf60103bd41f329e06c8d3651`) and exported inspectable JSON to `outputs/smoke_test_schedule.json`.
- [x] Verified exact line-range correspondence against `raw.githubusercontent.com` for sample evidence chunks (`E044`, `E052`, `E100`).
- [x] Selected and recorded 3 permissively licensed public Python benchmark repositories (1 dev + 2 held-out, contents of held-out repos not yet inspected to avoid leakage).

## Benchmark Repositories Selected (Metadata Verified)
1. **Development Repository:** `https://github.com/dbader/schedule` — License: `MIT`, Branch: `master`, Commit SHA: `82a43db1b938d8fdf60103bd41f329e06c8d3651`
2. **Held-Out Evaluation Repository #1:** `https://github.com/theskumar/python-dotenv` — License: `BSD-3-Clause`, Branch: `main`, Commit SHA: `4fbc6ff07215367ece731006855e732d1405992c`
3. **Held-Out Evaluation Repository #2:** `https://github.com/nanotaboada/python-samples-fastapi-restful` — License: `MIT`, Branch: `master`, Commit SHA: `9cd33172d9238ad945cd0f7eda8bde30fb6c8666`

## Milestone 1 Verification Results
- **Unit tests:** `31 passed` (`pytest -v` and `pytest -q` inside `.venv`).
- **Live smoke test (`dbader/schedule`):**
  - Commit SHA: `82a43db1b938d8fdf60103bd41f329e06c8d3651`
  - Files discovered: `32` | Analysed: `23` | Excluded: `9` (`unsupported_file_type`)
  - Parse failures: `0`
  - Evidence chunks generated: `199`
  - Network requests: `4` (`2` API calls to `api.github.com` + `1` 302 redirect + `1` archive download from `codeload.github.com`)
  - Processing time: `1.437s` (second run with `--with-tests`, `2.011s` first run)

## Known Issues & Limitations
- Only `.py`, `.md`, `.rst`, `README*`, and common Python manifests (`requirements*.txt`, `pyproject.toml`, `setup.py`, `setup.cfg`, `Pipfile`, `environment.y*ml`) are extracted; `.rst` files currently do not extract RST underline headings into `symbols` (chunked safely in 50-line windows instead).
- Nested functions/classes inside a `ClassDef` or inside another `FunctionDef` are included in the enclosing chunk rather than split into separate child chunks.
- `GEMINI_API_KEY` is not yet configured and `google-genai` is not yet installed (deferred to Milestone 2).

## Pending Tasks (Milestone 2+)
- **Milestone 2:** Securely configure `GEMINI_API_KEY`, install `google-genai` and `scikit-learn` into `.venv`, run live structured-output smoke test (`gemini-4-hydrogen` or verified fallback), implement `core/llm.py` and `core/pipeline.py` (hybrid retrieval, Claim Auditor, deterministic citation validator, Adaptive Assessor, Evaluator, single-gap Reassessment).
- **Milestone 3:** Streamlit 4-screen UI, cached Demo Mode + server-side access protection, `core/report.py`, and `B0`/`B1`/`S1` benchmark execution.
- **Milestone 4:** Deployment verification, documentation freeze, 8-slide deck, and <2-min backup demo video.
