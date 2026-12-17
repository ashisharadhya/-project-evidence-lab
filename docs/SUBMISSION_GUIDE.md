# Atrisi Amplify with AI — Submission & Presentation Kit

## 1. Challenge Requirements Audit
- **Verified from `atrisi.org` public descriptions (`VERIFIED`):** The Amplify Builder Challenge expects four public artifacts: (1) a **GitHub Repository** with clear README and runnable code, (2) a **Live Application URL**, (3) a **Short Demo Video**, and (4) a **Written Reflection**.
- **Cohort-specific details (`UNKNOWN`):** Exact cohort submission form field names and exact video duration cap depend on your active cohort portal (assumed target: **90–120 seconds**). Always review and submit manually under your own account.

## 2. Concise Submission Metadata
- **Project Title:** Project Evidence Lab
- **Positioning Statement:** Project Evidence Lab is a repository-grounded technical claim-auditing and formative assessment system that helps learners and mentors convert project claims into traceable evidence, technical defence and targeted learning interventions.
- **Core Workflow:** `Claim → Evidence → Defence → Intervention → Reassessment`
- **Role Relative to Atrisi:** Complementary evidence and formative-defence layer for project portfolios and mentor review workflows (not a replacement for human mentors or institutional platforms).

## 3. Demonstration Video Script (~95 seconds — Single End-to-End Flow)
*(Note on transparent editing: End-to-end live Gemini execution took `109.3s` across `7` API calls, which exceeds a concise 90–120s demo budget. Record the complete live execution honestly and use transparently edited or accelerated footage with visible time-cut/speed labels — e.g., `[Real 109.3s inference — waiting periods trimmed]` — never presenting trimmed waits as instantaneous.)*

- **[0:00–0:15] Problem & Hook:**
  "AI makes it easy to generate impressive code repositories, but harder for mentors and learners to verify what a project actually implements and what the builder truly understands. Project Evidence Lab doesn't ask whether you used AI—it connects technical claims directly to source-pinned code evidence and targeted technical defence."
- **[0:15–0:35] Intake & Evidence Audit (Screens 1–2):**
  *(Show Screen 1 with `https://github.com/pallets/itsdangerous` and 3 claims, then Screen 2.)*
  "We ingest the public repository in memory at its pinned commit SHA without executing untrusted code. Claim 1 on `TimestampSigner.unsign` is classified **Supported** with clickable commit-pinned line links; Claim 2 claiming `HMACAlgorithm` defaults to SHA-512 is **Contradicted** by `signer.py` (`_lazy_sha1`); Claim 3 on side-channel network-jitter benchmarks stays **Insufficient Evidence** rather than guessing."
- **[0:35–1:05] Defence, Intervention & Reassessment (Screen 3):**
  *(Show `Q1` before submission, submit partial answer, show 0/4 score + intervention + hidden rubric revealed, then show `0/4 → 3/4` reassessment.)*
  "Notice expected rubric criteria remain hidden before submission. When a learner gives an incomplete answer on `HMACAlgorithm`, the system scores against a frozen 0–4 rubric, issues a specific code-level intervention and follow-up question, and allows a single-gap reassessment where the provisional rubric assessment score improves from 0/4 to 3/4."
- **[1:05–1:25] Final Report, Controls & Benchmarks (Screen 4):**
  *(Scroll Screen 4 telemetry + HTML/JSON downloads.)*
  "The final capability report preserves full token/latency telemetry, human-review boundaries—making clear it does not prove authorship or automate hiring—and exports sanitized HTML and JSON reports. Across 12 held-out benchmark claims, grounded retrieval + citation validation reached 12/12 vs. 5/12 for naive baselines while reducing input tokens by 30.13%."
- **[1:25–1:35] Closing:**
  "Built as an open, inspectable complementary module for mentor workflows and career readiness ecosystems like Atrisi. Thank you."

## 4. Builder Reflection
- **Key Architectural Decisions:** Separated deterministic software engineering (in-memory ZIP limits, AST symbol inventory, snapshot/index fingerprinting, structural citation validation) from bounded AI reasoning (`gemini-3.5-flash-lite` structured JSON outputs with tool execution disabled). Replaced naive full-context packing with hybrid TF-IDF + AST symbol/alias retrieval.
- **Challenges & Fixes:** Initial candidate Gemini 4/3.8 preview identifiers timed out or returned `503 UNAVAILABLE` during live API probing, resolved cleanly via systematic smoke testing and keeping `MODEL_ID` configurable (`gemini-3.5-flash-lite`). Independent adversarial reviews caught repair-prompt context gaps, pre-truncation ID tracking, telemetry gaps in `_refresh_report_object()`, fail-open behavior when `APP_ACCESS_CODE` was unset, session-only vs. process-wide quotas, and HTML `0/4` score display formatting—each fixed and covered by regression tests (`59 passed`).
- **Lessons Learned & Future Improvements:** Structural citation validation guarantees traceability to supplied chunks but not semantic truth; small held-out benchmarks quantify baseline gains (`12/12` vs `5/12`) without proving classroom efficacy. Future work includes multi-language AST parsers (TypeScript/Java), opt-in mentor validation trials, and persistent institutional audit logs.

## 5. Technical Interview Q&A Prep (Concise Answers)
1. **Why hybrid TF-IDF + AST symbols instead of a vector database?**
   Exact symbol/import matching handles camelCase/snake_case and dependency names cleanly within a 4-day lightweight Python stack with zero external infrastructure or embedding latency, while remaining easy to swap later.
2. **Does deterministic citation validation prove the AI is right?**
   No. It guarantees *structural traceability* (the cited `evidence_id` exists in the exact `snapshot_id`/`evidence_index_id`, was visible inside that prompt's character budget, and links to valid regenerated GitHub lines). Semantic accuracy must still be audited via evaluation and human review.
3. **Why did Naive Baseline `B1` score `5/12` despite receiving `18,000` chars of code?**
   Alphabetical file packing filled the budget with `CHANGELOG.md` and `README.md` before reaching `src/dotenv/main.py` or `pyproject.toml`, and over-interpreted changelog notes (`H_FA_6`). Targeted retrieval solves context starvation while cutting input tokens by `30.13%`.
4. **How do you prevent unauthorized quota drain on a public Streamlit Cloud deployment?**
   Public deployments default strictly to Cached Demonstration Mode (`0` API calls) with live inference disabled (`ENABLE_LIVE_INFERENCE=false`). Live mode only unlocks when both `ENABLE_LIVE_INFERENCE=true` and `APP_ACCESS_CODE` (`hmac.compare_digest`) are configured, guarded by per-session (`25` calls) and single-process atomic slot reservation (`@st.cache_resource`, `120` calls). Because process-level memory resets on restart and does not coordinate across distributed workers, live inference stays disabled publicly without an external quota store.
5. **Can this detect AI-generated cheating or establish student authorship?**
   No—by explicit design. Static repository inspection cannot establish who typed the code, and rubrics are unvalidated formative aids requiring human mentor review.

## 6. Security Audit Summary
- Git history & tracked file regex scan (`45` tracked files): zero real credentials committed; `.env`, `.streamlit/secrets.toml`, `.venv/`, `.pytest_cache/`, raw repo dumps, and `.zip` archives excluded via `.gitignore`.
- **Fail-closed live gate & single-process quota limits:** `ENABLE_LIVE_INFERENCE=false` by default (public deployment runs Cached Demonstration Mode only); `APP_ACCESS_CODE` fail-closed check + atomic `@st.cache_resource` single-process slot reservation (`120` calls) + per-session (`25` calls) + unique instance-tagged `call_id`s verified by automated tests. Process-level memory does not coordinate across multiple workers or survive restarts.
- In-memory ZIP bounds (`15 MB` compressed / `30 MB` uncompressed / `150` files), zip-slip & symlink rejection, approved HTTPS GitHub hosts (`follow_redirects=False`), disabled model tools, regex boundary secret redaction, and XSS-escaped HTML exports.

## 7. Final Submission Checklist
- [x] `59/59` automated tests passing (`outputs/pytest_results.txt`)
- [x] Live browser QA & personal live acceptance walkthrough completed (`pallets/itsdangerous` + Cached Demo + HTML/JSON downloads)
- [x] Pushed clean repository to GitHub (`https://github.com/ashisharadhya/-project-evidence-lab`, `main`)
- [ ] **Update GitHub About** (Description, deployed URL, topics)
- [ ] **Deploy & verify cached-only app** on Streamlit Community Cloud (`main` → `app.py`, `ENABLE_LIVE_INFERENCE = false`, no `GEMINI_API_KEY`)
- [ ] **Record 90–120s demo video** (transparently edited live footage + Cached Demo) & submit on Atrisi portal (User)
