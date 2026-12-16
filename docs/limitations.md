# Known Limitations, Prior Art & Security Controls

## Positioning & Non-Claims

Project Evidence Lab is a **repository-grounded technical claim-auditing and formative assessment system** designed as a potential **complementary aid** to human mentors and existing institutional ecosystems (such as Atrisi), **not** as an automated replacement for human evaluation.

Accordingly, Project Evidence Lab explicitly does **not** claim:
- World-first innovation or absence of prior art.
- General `100%` classification or retrieval accuracy across arbitrary repositories.
- Proof of individual authorship or cheating/AI-usage detection.
- Psychometrically validated automated grading or autonomous hiring/placement decisions.

## Prior Art Context

Technical assessment, portfolio inspection, and repository-grounded viva workflows have established prior art across industry platforms and tooling—including coding assessment platforms (e.g., HackerRank, CodeSignal) and AI-assisted viva/portfolio tools (e.g., Project Viva, ProofFolio). Rather than claiming an unprecedented category, Project Evidence Lab focuses on combining five bounded engineering controls in one open, reproducible workflow:
1. Explicit claim-by-claim classification (`supported` / `contradicted` / `insufficient_evidence`).
2. Snapshot- and evidence-index-pinned structural citation validation.
3. Unrevealed pre-submission 0–4 formative rubrics.
4. Targeted learning interventions + bounded single-gap reassessment (`<=2` follow-ups).
5. Reproducible comparative evaluation (`B0` vs. `B1` vs. `S1`) separating execution errors from semantic classifications.

## Security Controls Enforced (Milestones 1–4 Prep)

1. **Approved Hosts & Manual Redirects:** Outbound ingestion requests are restricted to approved HTTPS GitHub hosts with manual `follow_redirects=False` validation.
2. **No Untrusted Code Execution or Model Tools:** Repository code is parsed statically via `ast.parse` and `tomllib.loads` only; Gemini calls disable web browsing, code execution, and filesystem tools.
3. **In-Memory Archive Guards:** 15 MB compressed, 30 MB cumulative uncompressed, 100 KB per-file, 150 files max, zip-slip rejection, and symlink skipping.
4. **Secret Exclusion & Boundary Redaction:** `.env*`, `*.pem`, `*.key`, `secrets.*`, and binaries are excluded at ingestion; `sanitize_text_for_model` additionally detects and redacts common embedded credentials (`AIza...`, `AQ....`, `ghp_...`, `github_pat_...`, `sk-...`, `AKIA...`, `Bearer ...`, query `key=`/`token=` params, private keys, hardcoded `api_key`/`password` literals) across submitted claims, student answers, repository inventory/evidence, model outputs, validation errors, exceptions, and exported HTML/JSON reports—emitting only `RedactionNotice` metadata without raw secret values.
   - *Explicit caveat:* Regex-based detection is a defense-in-depth safeguard and **cannot guarantee removal of every possible secret format**.
5. **Explicit Context Budgeting & Prompt Visibility:** `build_budgeted_evidence_prompt` constructs prompts within `input_context_char_budget` by packing complete evidence blocks and returns the exact `visible_ids` actually included. `core/llm.py` refuses oversized prompts (`LLMContextBudgetError`) instead of silently slicing them, and `HybridEvidenceRetriever` strictly enforces `max_context_chars` including on the first chunk.
6. **Hardened Citation, Snapshot & Index Validation:**
   - `evidence_index_id` fingerprints the exact `(evidence_id, file_path, start_line, end_line, evidence_type, content_hash)` mapping + chunking configuration alongside `snapshot_id`.
   - `validate_evidence_references` and `validate_loaded_snapshot` verify IDs against `visible_ids`, `snapshot_id`, `evidence_index_id`, `inventory` file line counts, excerpt line counts, and regenerated `https://github.com/...` permalinks.
   - Structural validation confirms consistency against the loaded snapshot; it does **not** constitute independent proof of source authenticity or semantic evidence relevance.
   - Repair prompts include actual complete source evidence blocks and validate against the repair prompt's actual `visible_ids`.
7. **Fail-Closed Access Control & Process-Level Quota Boundaries:** `GEMINI_API_KEY`, `APP_ACCESS_CODE`, and `ENABLE_LIVE_INFERENCE` stay strictly server-side in gitignored `.env` / host secrets, never printed or logged. Public deployments default strictly to Cached Demonstration Mode (`demo/cached_schedule_demo.json`, badged `NOT LIVE INFERENCE`) with **live inference disabled** (`ENABLE_LIVE_INFERENCE` unset or `false`). Live Repository Analysis, Screen 3 submissions, and reassessments fail closed unless BOTH `ENABLE_LIVE_INFERENCE=true` and `APP_ACCESS_CODE` (`hmac.compare_digest`) are configured, enforce duplicate-rerun fingerprinting, assign instance-unique `call_id`s across clients, and atomically reserve slots in a single-process `@st.cache_resource` counter (`APP_MAX_MODEL_CALLS=120`) alongside per-session limits (`25` calls).
   - *Explicit process-level quota limitation:* In-memory `@st.cache_resource` reservation coordinates concurrent threads only within a **single Python server process**. It **does not coordinate across multiple worker processes or horizontally scaled containers, and resets on container restarts/redeploys**—which is why public deployments keep live inference disabled unless distributed persistence is added.
8. **Report Export Hardening:** `core/report.py` HTML-escapes all untrusted titles, descriptions, claims, repository excerpts, model explanations, and student answers (`html.escape(..., quote=True)`), strips/blocks non-`https://github.com` links (`safe_github_href`), and re-runs `sanitize_text_for_model` before export.

## Analytical, Benchmark & Educational Limitations

- **Unvalidated Educational Outcomes:** The 0–4 rubric descriptors, formative recommendations, single-gap reassessment workflow, and illustrative mentor time/ROI calculations have **not** been validated in a classroom study, comparative pedagogy experiment, or psychometric reliability audit. All scores remain provisional formative indicators subject to human mentor review.
- **Benchmark Sample Size & Naive B1 Scope:** The held-out benchmark evaluated `12` claims across `2` Python repositories (`theskumar/python-dotenv`, `nanotaboada/python-samples-fastapi-restful`), alongside `9` development claims on `dbader/schedule`. While S1 achieved `12/12` (`1.0000` Macro F1) vs. `5/12` for both B0 (`0.3111` Macro F1) and B1 (`0.3443` Macro F1), a 12-claim benchmark is a small-scale controlled evaluation rather than proof of general production accuracy or universal `100%` reliability. Additionally, B1 packed repository files alphabetically within an 18,000-char cap (which on `python-dotenv` filled entirely with `CHANGELOG.md` and `README.md`, illustrating why naive alphabetical truncation misses implementation files).
- **Live Model Availability & Latency Variance (Timeout Behavior):** During live API verification (`gemini-3.5-flash-lite`, `google-genai 3.9.0`, `interactions.create`, `thinking_level="medium"`), individual calls succeeded cleanly across development, benchmark, and user-acceptance runs, though per-call latency varied noticeably (`4.3s` to `70.4s` in benchmarks; benchmark average `28.35s`/claim for S1 vs. `20.71s` B0 and `19.34s` B1; and `101.94s` on `claim_audit:C3` during live `pallets/itsdangerous` acceptance testing despite `timeout_seconds=45.0`). Inspection of `google-genai 3.9.0` (`GeminiNextGenInteractions.create`) confirms `timeout=45.0` sets an `interactions.create` continuation/hop deadline while `genai.Client(api_key=...)` retains default `http_options` (per-attempt socket timeout + internal SDK HTTP retries), so a stalled or internally retried SDK hop can exceed `45.0s` before returning control to `GeminiStructuredClient`.
- **Automated Verification Bounds:** The `59` `pytest` tests verify deterministic engineering, fail-closed `ENABLE_LIVE_INFERENCE` / `APP_ACCESS_CODE`, cumulative multi-client budgets, atomic slot reservation, unique `call_id`s, `_refresh_report_object()` telemetry updates, `0/4` HTML reassessment formatting, and report sanitization using synthetic fixtures / mocked SDK responses. Live browser checks (`localhost:8509`, `localhost:8512`) and personal acceptance testing (`localhost:8501`) verified the end-to-end UI workflows.
- **Language Coverage:** Only Python (`.py`), Markdown/reStructuredText (`.md`, `.rst`, `README*`), and Python dependency manifests are indexed.
- **Static Analysis Only:** Static inspection cannot prove runtime execution, test pass/fail status, throughput benchmarks, or individual student authorship/honesty.
- **Prompt Injection Defense Boundary:** Tag delimiters, system-instruction separation, tool removal, strict `ConfigDict(extra="forbid")` schemas, ID consistency checks, and citation validation reduce injection risk but do not provide complete immunity.
