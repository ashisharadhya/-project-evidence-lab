"""Project Evidence Lab — 4-Screen Institutional Streamlit Application."""

from __future__ import annotations

import hmac
import importlib.metadata
import os
import threading
from pathlib import Path
from typing import Any, Optional

import streamlit as st

from core.evidence import extract_evidence, sanitize_text_for_model, validate_loaded_snapshot
from core.ingestion import IngestionError, IngestionLimits, fetch_github_repository, parse_github_repo_url
from core.llm import GeminiStructuredClient, LLMError, load_local_env_if_present, resolve_llm_config
from core.pipeline import AssessmentSession
from core.report import build_html_report, export_report_json, safe_github_href
from core.schemas import (
    AnswerEvaluationResult,
    ClaimClassification,
    EvidenceChunk,
    GlobalRepoInventory,
    Milestone2Report,
    ReassessmentRecord,
    RedactionNotice,
    RetrievalConfig,
    RetrievalResult,
    TechnicalQuestion,
    ValidatedClaimAuditResult,
)

DEMO_REPORT_PATH = Path(__file__).resolve().parent / "demo" / "cached_schedule_demo.json"
MAX_LIVE_RUNS_PER_SESSION = 2
MAX_SESSION_MODEL_CALLS = 25
DEFAULT_APP_WIDE_MODEL_CALLS = 120

SCREENS = [
    "1. Intake",
    "2. Evidence",
    "3. Defence",
    "4. Report",
]


def _read_server_secret(name: str) -> str:
    """Read a credential strictly server-side from env/.env or st.secrets; never expose to UI."""
    load_local_env_if_present()
    val = os.environ.get(name, "").strip()
    if val:
        return val
    try:
        secret_val = st.secrets.get(name, "")
        return str(secret_val).strip() if secret_val else ""
    except Exception:
        return ""


def _is_live_mode_enabled() -> bool:
    """Live inference fails closed unless ENABLE_LIVE_INFERENCE=true is set explicitly server-side."""
    return _read_server_secret("ENABLE_LIVE_INFERENCE").strip().lower() in {"1", "true", "yes"}


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container { max-width: 1120px; padding-top: 1.5rem; padding-bottom: 3rem; }
        .pel-header {
            background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
            padding: 1.25rem 1.5rem; margin-bottom: 1rem;
        }
        .pel-title { font-size: 1.55rem; font-weight: 700; color: #0F172A; margin: 0; }
        .pel-subtitle { font-size: 0.92rem; color: #475569; margin: 0.25rem 0 0 0; }
        .pel-card {
            background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
            padding: 1.1rem 1.25rem; margin-bottom: 0.85rem;
        }
        .pel-badge {
            display: inline-block; padding: 2px 10px; border-radius: 999px;
            font-size: 0.75rem; font-weight: 700; letter-spacing: 0.02em;
        }
        .b-supported { background: #DCFCE7; color: #166534; }
        .b-contradicted { background: #FEE2E2; color: #991B1B; }
        .b-insufficient { background: #FEF3C7; color: #92400E; }
        .b-error { background: #F3E8FF; color: #6B21A8; }
        .b-demo { background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; }
        .b-live { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
        .pel-muted { color: #475569; font-size: 0.88rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "active_screen": SCREENS[0],
        "mode": "Cached Demonstration",
        "is_cached_demo": True,
        "project_title": "Schedule — Python Job Scheduling Library",
        "project_description": "Lightweight in-process periodic job scheduler for Python functions with optional pytz timezone support.",
        "repo_url": "https://github.com/dbader/schedule",
        "claims_list": [
            "Scheduler.run_pending executes jobs whose should_run property indicates that they are due.",
            "Scheduler.run_pending automatically executes every missed scheduled occurrence.",
            "Because Pytest appears in the development requirements, the complete test suite has passed.",
            "Timezone-aware scheduling via Job.at imports pytz on demand while declaring pytz as an optional dependency rather than a core runtime requirement.",
            "Schedule includes a built-in background daemon thread runner out of the box so callers do not need to manage threading.",
        ],
        "report": None,
        "inventory": None,
        "chunks": None,
        "retrievals": [],
        "audits": [],
        "questions": [],
        "follow_ups": [],
        "evaluations": {},
        "student_answers": {},
        "reassessment": None,
        "redactions": [],
        "live_runs_count": 0,
        "live_authorized": False,
        "session_model_calls_used": 0,
        "session_call_budget": MAX_SESSION_MODEL_CALLS,
        "report_call_metrics": [],
        "last_run_fingerprint": None,
        "analysis_running": False,
        "follow_ups_used": 0,
        "reassessment_used": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_and_extract_cached(canonical_repo_url: str, github_token: str) -> tuple[GlobalRepoInventory, list[EvidenceChunk]]:
    """Ingest and parse a GitHub repository once per hour per canonical URL (deterministic snapshot)."""
    token = github_token or None
    fetched = fetch_github_repository(repo_url=canonical_repo_url, limits=IngestionLimits(), github_token=token)
    inventory, chunks = extract_evidence(
        repo_full_name=fetched.reference.full_name,
        repo_url=fetched.reference.canonical_url,
        default_branch=fetched.default_branch,
        commit_sha=fetched.commit_sha,
        license_spdx=fetched.license_spdx,
        files=fetched.archive.files,
        files_discovered=fetched.archive.files_discovered,
        skipped_files=fetched.archive.skipped_files,
        partial_coverage=fetched.archive.partial_coverage,
        initial_limitations=fetched.archive.limitations,
    )
    return inventory, chunks


def _load_cached_demo_into_state() -> None:
    report = Milestone2Report.model_validate_json(DEMO_REPORT_PATH.read_text(encoding="utf-8"))
    eval_map = {ev.question_id: ev for ev in report.answer_evaluations}
    demo_answers = {
        "Q1": (
            "It only runs the job once instead of 60 times when run_pending is called after an hour, "
            "though I am not sure what internal check or property decides which jobs are due."
        )
    }
    st.session_state["is_cached_demo"] = True
    st.session_state["live_authorized"] = False
    st.session_state["report"] = report
    st.session_state["report_call_metrics"] = list(report.call_metrics)
    st.session_state["inventory"] = None
    st.session_state["chunks"] = None
    st.session_state["retrievals"] = list(report.retrievals)
    st.session_state["audits"] = list(report.claim_audits)
    st.session_state["questions"] = list(report.questions)
    st.session_state["follow_ups"] = list(report.follow_up_questions)
    st.session_state["evaluations"] = eval_map
    st.session_state["student_answers"] = demo_answers
    st.session_state["reassessment"] = report.reassessment
    st.session_state["redactions"] = list(report.redaction_notices)
    st.session_state["follow_ups_used"] = len(report.follow_up_questions)
    st.session_state["reassessment_used"] = report.reassessment is not None


def _status_badge_html(status_or_class: str) -> str:
    low = status_or_class.lower()
    if low == "supported":
        cls = "b-supported"
    elif low == "contradicted":
        cls = "b-contradicted"
    elif low == "insufficient_evidence":
        cls = "b-insufficient"
    else:
        cls = "b-error"
    return f'<span class="pel-badge {cls}">{status_or_class.replace("_", " ").upper()}</span>'


def _render_mode_banner() -> None:
    report: Optional[Milestone2Report] = st.session_state.get("report")
    if report is None:
        return
    if st.session_state.get("is_cached_demo"):
        st.info(
            f"**Cached Demonstration Mode** — Displaying pre-computed repository trace for "
            f"`{report.repository}@{report.commit_sha[:8]}` (index `{report.evidence_index_id}`). "
            f"Recorded live-model telemetry is preserved; no live API calls are executing now."
        )
    else:
        st.success(
            f"**Live Gemini Inference** (`{report.llm_config.model_id}`, thinking=`{report.llm_config.thinking_level}`) — "
            f"Snapshot `{report.snapshot_id}` · Evidence Index `{report.evidence_index_id}`."
        )


def _render_header_and_nav() -> None:
    st.markdown(
        """
        <div class="pel-header">
          <p class="pel-title">Project Evidence Lab</p>
          <p class="pel-subtitle">Repository-grounded technical claim-auditing and formative assessment — converting project claims into traceable evidence, technical defence, and targeted learning interventions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cols = st.columns(4)
    has_report = st.session_state.get("report") is not None
    current = st.session_state["active_screen"]
    for idx, label in enumerate(SCREENS):
        disabled = idx > 0 and not has_report
        btn_type = "primary" if current == label else "secondary"
        if cols[idx].button(label, key=f"nav_{idx}", use_container_width=True, disabled=disabled, type=btn_type):
            st.session_state["active_screen"] = label
            st.rerun()


def _build_session_chunks_from_report(report: Milestone2Report) -> tuple[GlobalRepoInventory, list[EvidenceChunk]]:
    """Reconstruct minimal trusted chunks/inventory if cached report lacks raw chunks."""
    # For live runs, full inventory and chunks are retained in session_state.
    inv = st.session_state.get("inventory")
    chunks = st.session_state.get("chunks")
    if inv is not None and chunks is not None:
        return inv, chunks
    raise RuntimeError("Live repository chunks are not loaded in session state.")


@st.cache_resource
def _get_app_wide_quota_state() -> dict[str, Any]:
    """Single-process counter, reservation tracker, and lock (not shared across multiple workers or restarts)."""
    return {"lock": threading.Lock(), "calls_used": 0, "reserved": 0}


def _get_app_wide_budget() -> tuple[int, int]:
    """Return (app_wide_calls_used_or_reserved, app_wide_max_calls)."""
    raw = _read_server_secret("APP_MAX_MODEL_CALLS")
    try:
        cap = max(1, int(raw)) if raw else DEFAULT_APP_WIDE_MODEL_CALLS
    except ValueError:
        cap = DEFAULT_APP_WIDE_MODEL_CALLS
    state = _get_app_wide_quota_state()
    with state["lock"]:
        used = int(state["calls_used"]) + int(state["reserved"])
    return used, cap


def _reserve_app_wide_slots(requested: int) -> int:
    """Atomically reserve up to `requested` slots in single-process budget; returns granted slots (0 if full)."""
    _, cap = _get_app_wide_budget()
    state = _get_app_wide_quota_state()
    with state["lock"]:
        avail = max(0, cap - (int(state["calls_used"]) + int(state["reserved"])))
        granted = min(max(1, requested), avail)
        state["reserved"] += granted
        return granted


def _make_live_client(max_additional_calls: Optional[int] = None) -> GeminiStructuredClient:
    """Create a live Gemini client bounded by session budget and granted single-process slots."""
    cfg = resolve_llm_config()
    cfg.timeout_seconds = max(45.0, float(cfg.timeout_seconds))
    session_budget = int(st.session_state.get("session_call_budget", cfg.max_model_calls))
    prior_used = int(st.session_state.get("session_model_calls_used", 0))
    session_rem = max(0, session_budget - prior_used)
    allowed_more = session_rem if max_additional_calls is None else min(session_rem, max(0, max_additional_calls))
    cfg.max_model_calls = max(1, prior_used + allowed_more)
    return GeminiStructuredClient(
        config=cfg,
        api_key=_read_server_secret("GEMINI_API_KEY"),
        prior_calls_used=prior_used,
    )


def _commit_client_telemetry(client: Optional[GeminiStructuredClient], reserved_slots: int = 0) -> None:
    """Persist cumulative session & single-process API counts (including failures/retries) and release reservation."""
    new_count = 0
    if client is not None:
        st.session_state["session_model_calls_used"] = client.calls_used
        existing = list(st.session_state.get("report_call_metrics") or [])
        existing_ids = {m.call_id for m in existing}
        for m in client.metrics:
            if m.call_id not in existing_ids:
                existing.append(m)
                existing_ids.add(m.call_id)
                new_count += 1
        st.session_state["report_call_metrics"] = existing
    state = _get_app_wide_quota_state()
    with state["lock"]:
        state["reserved"] = max(0, int(state["reserved"]) - max(0, reserved_slots))
        if new_count:
            state["calls_used"] += new_count


def _dedupe_redaction_notices(notices: list[RedactionNotice]) -> list[RedactionNotice]:
    seen: dict[tuple[str, str, str], RedactionNotice] = {}
    for n in notices:
        key = (n.evidence_id, n.file_path, n.pattern_name)
        if key in seen:
            seen[key] = RedactionNotice(
                evidence_id=n.evidence_id,
                file_path=n.file_path,
                pattern_name=n.pattern_name,
                redaction_count=seen[key].redaction_count + n.redaction_count,
            )
        else:
            seen[key] = n
    return list(seen.values())


def _refresh_report_object() -> None:
    report: Optional[Milestone2Report] = st.session_state.get("report")
    if report is None:
        return
    evals_ordered = [
        st.session_state["evaluations"][q.question_id]
        for q in list(st.session_state["questions"]) + list(st.session_state["follow_ups"])
        if q.question_id in st.session_state["evaluations"]
    ]
    metrics = list(st.session_state.get("report_call_metrics") or report.call_metrics)
    total_latency = round(sum(m.latency_ms for m in metrics), 2)
    in_tok = sum(m.input_tokens or 0 for m in metrics)
    out_tok = sum(m.output_tokens or 0 for m in metrics)
    thought_tok = sum(m.thought_tokens or 0 for m in metrics)
    est_usd = round(sum(m.estimated_paid_usd or 0.0 for m in metrics), 6)
    redactions = _dedupe_redaction_notices(
        list(st.session_state.get("redactions") or report.redaction_notices)
    )
    st.session_state["report"] = report.model_copy(
        update={
            "answer_evaluations": evals_ordered,
            "follow_up_questions": list(st.session_state["follow_ups"]),
            "reassessment": st.session_state.get("reassessment"),
            "redaction_notices": redactions,
            "call_metrics": metrics,
            "total_latency_ms": total_latency,
            "total_input_tokens": in_tok,
            "total_output_tokens": out_tok,
            "total_thought_tokens": thought_tok,
            "estimated_paid_usd": est_usd,
        }
    )


def _render_screen_1_intake() -> None:
    st.subheader("Screen 1 — Project Intake")
    left, right = st.columns([2, 1], gap="large")

    with right:
        st.markdown("#### Execution Mode & Access Guard")
        mode_choice = st.radio(
            "Select analysis mode",
            ["Cached Demonstration", "Live Repository Analysis"],
            index=0 if st.session_state["mode"] == "Cached Demonstration" else 1,
            help="Public visitors should use Cached Demonstration (instant, 0 API quota). Live mode requires server credentials.",
        )
        st.session_state["mode"] = mode_choice

        access_code_required = _read_server_secret("APP_ACCESS_CODE")
        has_api_key = bool(_read_server_secret("GEMINI_API_KEY"))

        entered_code = ""
        if mode_choice == "Cached Demonstration":
            st.info(
                "**Cached Demonstration Mode (Default):** Uses precomputed Gemini inference and source evidence for "
                "`dbader/schedule` (`5` claims, `3` questions, evaluation & follow-up) with zero API spend. "
                "Live inference is disabled publicly by default (`ENABLE_LIVE_INFERENCE=false`); live Gemini workflows have been verified locally."
            )
            if st.button("Load Cached Demonstration", type="primary", use_container_width=True):
                _load_cached_demo_into_state()
                st.session_state["active_screen"] = SCREENS[1]
                st.rerun()
        else:
            live_enabled = _is_live_mode_enabled()
            budget = int(st.session_state.get("session_call_budget", MAX_SESSION_MODEL_CALLS))
            used = int(st.session_state.get("session_model_calls_used", 0))
            if not live_enabled:
                st.error(
                    "Live inference is **disabled** (`ENABLE_LIVE_INFERENCE` is not enabled). "
                    "Public deployments default strictly to Cached Demonstration Mode unless concurrency-safe distributed API budgeting is configured."
                )
            elif not has_api_key:
                st.error("Server `GEMINI_API_KEY` is not configured. Live inference is unavailable.")
            if live_enabled and not access_code_required:
                st.error(
                    "Live mode is **locked (fail-closed)**: `APP_ACCESS_CODE` is not configured on the server. "
                    "Set `APP_ACCESS_CODE` in `.env` or deployment secrets to unlock Live Repository Analysis."
                )
            elif live_enabled:
                entered_code = st.text_input(
                    "Server Access Code",
                    type="password",
                    help="Required on all deployments to prevent unauthorized Gemini API quota consumption.",
                )
            if live_enabled and has_api_key and access_code_required:
                app_used, app_cap = _get_app_wide_budget()
                st.caption(
                    f"Server model: `{resolve_llm_config().model_id}` · "
                    f"Live runs: `{st.session_state['live_runs_count']}/{MAX_LIVE_RUNS_PER_SESSION}` · "
                    f"Session calls: `{used}/{budget}` · Single-process calls: `{app_used}/{app_cap}`"
                )
            st.caption("Tip: Focus live demos on **2–3 technical claims** (~15–45s total).")

    with left:
        repo_url = st.text_input(
            "Public GitHub Repository URL",
            value=st.session_state["repo_url"],
            placeholder="https://github.com/owner/repository",
        )
        project_title = st.text_input("Project Title", value=st.session_state["project_title"])
        project_desc = st.text_area(
            "Project Description",
            value=st.session_state["project_description"],
            height=90,
        )

        st.markdown("**Technical Claims to Audit (up to 5)**")
        num_claims = st.slider("Number of claims", min_value=1, max_value=5, value=3 if mode_choice == "Live Repository Analysis" else 5)
        existing = st.session_state["claims_list"]
        claims_inputs: list[str] = []
        for idx in range(num_claims):
            default_val = existing[idx] if idx < len(existing) else ""
            val = st.text_input(f"Claim {idx + 1}", value=default_val, key=f"claim_in_{idx}")
            if val.strip():
                claims_inputs.append(val.strip())

        permission_ok = st.checkbox(
            "I confirm this is a public GitHub repository authorised for automated static inspection.",
            value=False,
        )

        if mode_choice == "Live Repository Analysis":
            analyse_clicked = st.button("Analyse Project (Live Gemini)", type="primary", use_container_width=True)
            if analyse_clicked:
                if st.session_state.get("analysis_running"):
                    st.warning("Analysis is already running.")
                    return
                if not _is_live_mode_enabled():
                    st.error("Live Repository Analysis is disabled (`ENABLE_LIVE_INFERENCE` is not set to true).")
                    return
                if not permission_ok:
                    st.error("Please confirm repository inspection permission before running live analysis.")
                    return
                if not has_api_key:
                    st.error("Server `GEMINI_API_KEY` is missing; switch to Cached Demonstration or configure `.env`.")
                    return
                if not access_code_required:
                    st.error("Live Repository Analysis fails closed because `APP_ACCESS_CODE` is not configured on the server.")
                    return
                if not hmac.compare_digest(entered_code, access_code_required):
                    st.error("Invalid Server Access Code.")
                    return
                budget = int(st.session_state.get("session_call_budget", MAX_SESSION_MODEL_CALLS))
                used = int(st.session_state.get("session_model_calls_used", 0))
                if used >= budget:
                    st.error(f"Cumulative session API request budget reached ({used}/{budget}).")
                    return
                if st.session_state["live_runs_count"] >= MAX_LIVE_RUNS_PER_SESSION:
                    st.error(f"Session live-analysis limit reached ({MAX_LIVE_RUNS_PER_SESSION}). Use Cached Demonstration or restart session.")
                    return
                if not claims_inputs:
                    st.error("Please enter at least one technical claim.")
                    return

                try:
                    ref = parse_github_repo_url(repo_url)
                except IngestionError as exc:
                    st.error(f"Invalid GitHub URL: {exc}")
                    return

                safe_claims = [
                    sanitize_text_for_model(c, f"intake_C{i+1}", "claim")[0] for i, c in enumerate(claims_inputs)
                ]
                run_fp = hash((ref.canonical_url, tuple(safe_claims), resolve_llm_config().model_id))
                if (
                    st.session_state.get("last_run_fingerprint") == run_fp
                    and not st.session_state.get("is_cached_demo")
                    and st.session_state.get("report") is not None
                ):
                    st.info("Identical live analysis already completed in this session; opening cached session results.")
                    st.session_state["active_screen"] = SCREENS[1]
                    st.rerun()

                reserved = _reserve_app_wide_slots(min(budget - used, len(claims_inputs) * 2 + 2))
                if reserved <= 0:
                    app_used, app_cap = _get_app_wide_budget()
                    st.error(
                        f"Application-wide API request budget reached ({app_used}/{app_cap}). Use Cached Demonstration Mode."
                    )
                    return

                st.session_state["live_authorized"] = True
                st.session_state["analysis_running"] = True
                client: Optional[GeminiStructuredClient] = None
                try:
                    st.session_state["repo_url"] = ref.canonical_url
                    st.session_state["project_title"] = project_title.strip() or ref.full_name
                    st.session_state["project_description"] = project_desc.strip()
                    st.session_state["report_call_metrics"] = []

                    with st.status("Running Evidence-Grounded Analysis...", expanded=True) as status_box:
                        st.write("1/3 · Fetching commit-pinned GitHub archive and building AST inventory...")
                        gh_token = _read_server_secret("GITHUB_TOKEN")
                        inventory, chunks = fetch_and_extract_cached(ref.canonical_url, gh_token)
                        st.write(
                            f"Snapshot `{inventory.snapshot_id}` (`{inventory.commit_sha[:8]}`) · "
                            f"{inventory.files_analysed}/{inventory.files_discovered} files · {len(chunks)} evidence chunks."
                        )

                        client = _make_live_client(max_additional_calls=reserved)
                        session = AssessmentSession(inventory, chunks, client, RetrievalConfig(top_k=5))

                        claim_pairs = [(f"C{i+1}", text) for i, text in enumerate(safe_claims)]
                        prog_bar = st.progress(0.0, text="2/3 · Auditing technical claims...")
                        retrievals: list[RetrievalResult] = []
                        audits: list[ValidatedClaimAuditResult] = []
                        redactions: list[RedactionNotice] = []

                        def on_claim_done(msg: str) -> None:
                            done_n = len(audits)
                            prog_bar.progress(done_n / len(claim_pairs), text=f"Audited {done_n}/{len(claim_pairs)} claims")
                            st.write(msg)

                        for idx_c, (cid, ctext) in enumerate(claim_pairs, start=1):
                            ret, aud, nts = session.run_claim_audits([(cid, ctext)])
                            retrievals.extend(ret)
                            audits.extend(aud)
                            redactions.extend(nts)
                            cls_txt = aud[0].classification.value if aud[0].classification else aud[0].status
                            on_claim_done(f"`{cid}` → **{cls_txt}** (cited: `{aud[0].referenced_evidence_ids}`)")

                        st.write("3/3 · Generating repository-grounded technical defence questions (with frozen rubrics)...")
                        questions, q_errors = session.generate_initial_questions(audits, retrievals, max_questions=3)
                        if q_errors:
                            st.warning(f"Question validation notes: {q_errors}")

                        report = session.build_report(
                            retrievals=retrievals,
                            audits=audits,
                            questions=questions,
                            evaluations=[],
                            follow_ups=[],
                            reassessment=None,
                            redactions=redactions,
                        )
                        status_box.update(label="Analysis complete", state="complete", expanded=False)

                    st.session_state["is_cached_demo"] = False
                    st.session_state["report"] = report
                    st.session_state["inventory"] = inventory
                    st.session_state["chunks"] = chunks
                    st.session_state["retrievals"] = retrievals
                    st.session_state["audits"] = audits
                    st.session_state["questions"] = questions
                    st.session_state["follow_ups"] = []
                    st.session_state["evaluations"] = {}
                    st.session_state["student_answers"] = {}
                    st.session_state["reassessment"] = None
                    st.session_state["redactions"] = redactions
                    st.session_state["follow_ups_used"] = 0
                    st.session_state["reassessment_used"] = False
                    st.session_state["live_runs_count"] += 1
                    st.session_state["last_run_fingerprint"] = run_fp
                    _refresh_report_object()
                    st.session_state["active_screen"] = SCREENS[1]
                    st.rerun()
                except (IngestionError, LLMError, Exception) as exc:
                    safe_err, _ = sanitize_text_for_model(str(exc), "ui_error", "intake")
                    st.error(f"Live analysis failed safely: {safe_err}")
                finally:
                    _commit_client_telemetry(client, reserved_slots=reserved)
                    st.session_state["analysis_running"] = False


def _render_screen_2_evidence() -> None:
    st.subheader("Screen 2 — Evidence Intelligence")
    _render_mode_banner()

    report: Milestone2Report = st.session_state["report"]
    audits: list[ValidatedClaimAuditResult] = st.session_state["audits"]
    inv = report.inventory_summary

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Supported", sum(1 for a in audits if a.classification == ClaimClassification.SUPPORTED))
    m2.metric("Contradicted", sum(1 for a in audits if a.classification == ClaimClassification.CONTRADICTED))
    m3.metric("Insufficient Evidence", sum(1 for a in audits if a.classification == ClaimClassification.INSUFFICIENT_EVIDENCE))
    m4.metric("System/Val Errors", sum(1 for a in audits if a.status != "validated"))
    m5.metric("Files Analysed", f"{inv.get('files_analysed', 0)}/{inv.get('files_discovered', 0)}")

    with st.expander("Repository Snapshot, Dependencies & Coverage Limitations", expanded=False):
        st.markdown(
            f"- **Repository:** [{report.repository}]({safe_github_href(f'https://github.com/{report.repository}/tree/{report.commit_sha}')})\n"
            f"- **Commit SHA:** `{report.commit_sha}` | **Snapshot ID:** `{report.snapshot_id}` | **Evidence Index ID:** `{report.evidence_index_id}`\n"
            f"- **Partial Coverage:** `{inv.get('partial_coverage', False)}`\n"
            f"- **Runtime Dependencies:** `{inv.get('runtime_dependencies') or ['(none declared)']}`\n"
            f"- **Optional Dependencies:** `{inv.get('optional_dependencies') or ['(none declared)']}`\n"
            f"- **Development Dependencies:** `{inv.get('dev_dependencies') or ['(none declared)']}`\n"
            f"- **Test Files (static detection only):** `{inv.get('test_files') or ['(none)']}`\n"
            f"- **Boundary Secret Redactions:** `{len(report.redaction_notices)}`"
        )
        lims = inv.get("analysis_limitations") or []
        if lims:
            st.warning("Limitations: " + " | ".join(str(x) for x in lims))

    for audit in audits:
        label = audit.classification.value if audit.classification else audit.status
        with st.container(border=True):
            c_top_l, c_top_r = st.columns([5, 2])
            c_top_l.markdown(f"**{audit.claim_id} — {audit.original_claim}**")
            c_top_r.markdown(_status_badge_html(label), unsafe_allow_html=True)

            if audit.status == "execution_error":
                st.error(f"Execution Error (not a semantic contradiction): {audit.execution_error}")
            elif audit.status == "validation_failed":
                st.warning(f"Citation Validation Failed (classification withheld): {'; '.join(audit.validation_errors)}")
            else:
                st.write(audit.explanation)

            if audit.human_review_recommended:
                st.info(f"Human Review Recommended: {audit.human_review_reason or 'Inspect context and limitations.'}")

            if audit.missing_evidence:
                st.caption("Missing Evidence: " + "; ".join(audit.missing_evidence))

            if audit.citations:
                for cit in audit.citations:
                    href = safe_github_href(cit.permalink)
                    with st.expander(f"Evidence {cit.evidence_id} · {cit.file_path} (L{cit.start_line}–L{cit.end_line})"):
                        st.markdown(f"[Open commit-pinned source on GitHub]({href})")
                        st.code(cit.excerpt, language="python" if cit.file_path.endswith(".py") else "text")
            else:
                st.caption("No source citations attached to this judgment.")

    if st.button("Proceed to Adaptive Technical Defence →", type="primary"):
        st.session_state["active_screen"] = SCREENS[2]
        st.rerun()


def _render_question_card(q: TechnicalQuestion, is_demo: bool) -> None:
    evals: dict[str, AnswerEvaluationResult] = st.session_state["evaluations"]
    ev = evals.get(q.question_id)

    with st.container(border=True):
        tag = "Adaptive Follow-Up" if q.is_follow_up else "Core Question"
        st.markdown(f"#### {q.question_id} · `{tag}` *(Related Claim: {q.related_claim_id})*")
        st.write(q.technical_question)
        st.caption(f"Assessment Objective: {q.assessment_objective}")

        for cit in q.citations:
            href = safe_github_href(cit.permalink)
            with st.expander(f"Grounded Code Excerpt: {cit.evidence_id} ({cit.file_path}#L{cit.start_line}-L{cit.end_line})"):
                st.markdown(f"[View exact lines on GitHub]({href})")
                st.code(cit.excerpt, language="python" if cit.file_path.endswith(".py") else "text")

        # Strict rubric secrecy rule: NEVER show expected criteria or rubric before submission!
        if ev is None:
            if is_demo:
                st.caption("Cached Demo Mode: Switch to Live Repository Analysis on Screen 1 to submit interactive responses for unanswered questions.")
            else:
                ans_text = st.text_area(
                    f"Your Technical Defence ({q.question_id})",
                    value=st.session_state["student_answers"].get(q.question_id, ""),
                    key=f"ans_input_{q.question_id}",
                    height=110,
                    placeholder="Explain the implementation mechanism, edge cases, and trade-offs...",
                )
                if st.button(f"Submit Answer for {q.question_id}", key=f"sub_{q.question_id}", type="primary"):
                    if not ans_text.strip():
                        st.warning("Please write a response before submitting.")
                        return
                    if not _is_live_mode_enabled() or not _read_server_secret("APP_ACCESS_CODE") or not _read_server_secret("GEMINI_API_KEY") or not st.session_state.get("live_authorized"):
                        st.error("Live defence submission fails closed unless ENABLE_LIVE_INFERENCE=true and authorized with APP_ACCESS_CODE and GEMINI_API_KEY.")
                        return
                    budget = int(st.session_state.get("session_call_budget", MAX_SESSION_MODEL_CALLS))
                    used = int(st.session_state.get("session_model_calls_used", 0))
                    if used >= budget:
                        st.error(f"Cumulative session API request budget reached ({used}/{budget}).")
                        return
                    reserved = _reserve_app_wide_slots(min(budget - used, 2))
                    if reserved <= 0:
                        app_used, app_cap = _get_app_wide_budget()
                        st.error(f"Application-wide API request budget reached ({app_used}/{app_cap}).")
                        return
                    inv, chunks = _build_session_chunks_from_report(st.session_state["report"])
                    client = _make_live_client(max_additional_calls=reserved)
                    session = AssessmentSession(
                        inv,
                        chunks,
                        client,
                        max_follow_ups=2,
                    )
                    session.follow_ups_used = st.session_state["follow_ups_used"]
                    try:
                        with st.spinner("Evaluating response against frozen rubric..."):
                            new_ev = session.evaluate_student_answer(q, ans_text.strip())
                            safe_ans, ans_notices = sanitize_text_for_model(
                                ans_text.strip(), q.question_id, "answer"
                            )
                            st.session_state["student_answers"][q.question_id] = safe_ans
                            st.session_state["redactions"] = list(st.session_state.get("redactions") or []) + ans_notices
                            st.session_state["evaluations"][q.question_id] = new_ev

                            if (
                                not q.is_follow_up
                                and new_ev.status == "evaluated"
                                and new_ev.follow_up_justified
                                and st.session_state["follow_ups_used"] < 2
                                and client.calls_used < client.config.max_model_calls
                            ):
                                fq, _ = session.generate_follow_up(q, new_ev)
                                if fq is not None:
                                    st.session_state["follow_ups"].append(fq)
                                    st.session_state["follow_ups_used"] += 1
                    finally:
                        _commit_client_telemetry(client, reserved_slots=reserved)
                    _refresh_report_object()
                    st.rerun()
        else:
            st.markdown("**Submitted Response:**")
            st.write(st.session_state["student_answers"].get(q.question_id, "(recorded in demo trace)"))
            if ev.status != "evaluated":
                st.error(f"Evaluation failed safely ({ev.status}): {ev.execution_error or ev.validation_errors}")
            else:
                sc_col, fb_col = st.columns([1, 3])
                sc_col.metric("Provisional Score", f"{ev.provisional_score} / 4")
                fb_col.write(f"**Feedback:** {ev.reasoning_feedback}")

                c_ok, c_gap = st.columns(2)
                c_ok.markdown("**Correct Concepts Demonstrated**")
                for item in ev.correct_concepts_demonstrated:
                    c_ok.markdown(f"- {item}")
                c_gap.markdown("**Missing or Incorrect Concepts**")
                for item in ev.missing_or_incorrect_concepts:
                    c_gap.markdown(f"- {item}")

                st.success(f"**Recommended Learning Intervention:** {ev.recommended_learning_intervention}")

                with st.expander("View Frozen Rubric & Expected Criteria (Post-Submission Only)"):
                    st.markdown("**Expected Criteria:**")
                    for crit in q.expected_answer_criteria:
                        st.markdown(f"- {crit}")
                    st.markdown("**Provisional 0–4 Rubric:**")
                    for r in q.provisional_rubric:
                        st.markdown(f"- **{r.score}/4:** {r.description}")

                # Single-gap reassessment
                if (
                    not is_demo
                    and not q.is_follow_up
                    and (ev.provisional_score or 0) <= 3
                    and not st.session_state.get("reassessment_used")
                ):
                    with st.expander("Single-Gap Reassessment (Optional Retry)"):
                        rev_ans = st.text_area(
                            "Submit a revised explanation addressing the identified gap",
                            key=f"reassess_in_{q.question_id}",
                            height=100,
                        )
                        if st.button("Submit Reassessment", key=f"reassess_btn_{q.question_id}"):
                            if not rev_ans.strip():
                                st.warning("Enter a revised explanation first.")
                                return
                            if not _is_live_mode_enabled() or not _read_server_secret("APP_ACCESS_CODE") or not _read_server_secret("GEMINI_API_KEY") or not st.session_state.get("live_authorized"):
                                st.error("Live reassessment fails closed unless ENABLE_LIVE_INFERENCE=true and authorized with APP_ACCESS_CODE and GEMINI_API_KEY.")
                                return
                            budget = int(st.session_state.get("session_call_budget", MAX_SESSION_MODEL_CALLS))
                            used = int(st.session_state.get("session_model_calls_used", 0))
                            if used >= budget:
                                st.error(f"Cumulative session API request budget reached ({used}/{budget}).")
                                return
                            reserved = _reserve_app_wide_slots(min(budget - used, 1))
                            if reserved <= 0:
                                app_used, app_cap = _get_app_wide_budget()
                                st.error(f"Application-wide API request budget reached ({app_used}/{app_cap}).")
                                return
                            inv, chunks = _build_session_chunks_from_report(st.session_state["report"])
                            client = _make_live_client(max_additional_calls=reserved)
                            session = AssessmentSession(inv, chunks, client)
                            try:
                                with st.spinner("Running single-gap reassessment..."):
                                    ra, ra_err = session.reassess_single_gap(q, ev, rev_ans.strip())
                            finally:
                                _commit_client_telemetry(client, reserved_slots=reserved)
                            if ra is not None:
                                st.session_state["reassessment"] = ra
                                st.session_state["reassessment_used"] = True
                                _refresh_report_object()
                                st.rerun()
                            else:
                                _refresh_report_object()
                                st.error(ra_err or "Reassessment failed.")


def _render_screen_3_defence() -> None:
    st.subheader("Screen 3 — Adaptive Technical Defence")
    _render_mode_banner()

    questions: list[TechnicalQuestion] = st.session_state["questions"]
    follow_ups: list[TechnicalQuestion] = st.session_state["follow_ups"]
    is_demo = bool(st.session_state.get("is_cached_demo"))

    st.caption(
        f"Core Questions: {len(questions)}/3 · Adaptive Follow-ups Used: {st.session_state['follow_ups_used']}/2 · "
        f"Rubric criteria remain hidden until an answer is submitted."
    )

    if not questions:
        st.warning("No technical questions were generated for this session.")
    else:
        for q in questions:
            _render_question_card(q, is_demo=is_demo)
        if follow_ups:
            st.markdown("### Adaptive Follow-Up Questions")
            for fq in follow_ups:
                _render_question_card(fq, is_demo=is_demo)

    reassess: Optional[ReassessmentRecord] = st.session_state.get("reassessment")
    if reassess is not None:
        st.markdown("### Single-Gap Reassessment Outcome")
        with st.container(border=True):
            st.write(
                f"**Question:** `{reassess.question_id}` · **Score Progression:** "
                f"`{reassess.prior_score}/4` → **`{reassess.evaluation.provisional_score}/4`**"
            )
            st.write(f"**Revised Answer:** {reassess.revised_student_answer}")
            st.write(f"**Updated Feedback:** {reassess.evaluation.reasoning_feedback}")

    if st.button("Proceed to Capability Evidence Report →", type="primary"):
        st.session_state["active_screen"] = SCREENS[3]
        st.rerun()


def _render_screen_4_report() -> None:
    st.subheader("Screen 4 — Capability Evidence Report")
    _render_mode_banner()

    _refresh_report_object()
    report: Milestone2Report = st.session_state["report"]
    audits = report.claim_audits
    evals = report.answer_evaluations
    is_demo = bool(st.session_state.get("is_cached_demo"))

    st.warning(
        "**Human-Review & Scope Notice:** Project Evidence Lab is a formative claim-auditing and technical defence aid "
        "designed to complement institutional mentor workflows rather than replace them. Outcomes from its 0–4 rubric and "
        "small-scale benchmark are not psychometrically validated; it does not establish individual authorship, detect "
        "cheating, provide validated automated grading, or make hiring decisions."
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Claims Audited", len(audits))
    c2.metric("Supported / Contradicted", f"{sum(1 for a in audits if a.classification == ClaimClassification.SUPPORTED)} / {sum(1 for a in audits if a.classification == ClaimClassification.CONTRADICTED)}")
    c3.metric("Responses Evaluated", len(evals))
    c4.metric("API Calls / Latency", f"{len(report.call_metrics)} / {round(report.total_latency_ms/1000, 1)}s")
    c5.metric("Tokens / Est. Paid", f"{report.total_input_tokens + report.total_output_tokens + report.total_thought_tokens:,} / ${report.estimated_paid_usd:.4f}")

    col_s, col_g = st.columns(2)
    with col_s:
        st.markdown("#### Demonstrated Understanding")
        if not evals:
            st.caption("No answers evaluated yet on Screen 3.")
        for ev in evals:
            with st.container(border=True):
                st.markdown(f"**{ev.question_id} — Provisional Score: `{ev.provisional_score}/4`**")
                for c in ev.correct_concepts_demonstrated:
                    st.markdown(f"- {c}")
    with col_g:
        st.markdown("#### Identified Gaps & Interventions")
        if not evals:
            st.caption("No learning gaps evaluated yet on Screen 3.")
        for ev in evals:
            with st.container(border=True):
                st.markdown(f"**{ev.question_id} Intervention**")
                for m in ev.missing_or_incorrect_concepts:
                    st.markdown(f"- Gap: {m}")
                st.info(ev.recommended_learning_intervention)

    if report.reassessment is not None:
        ra = report.reassessment
        st.success(
            f"**Reassessment Verified ({ra.question_id}):** `{ra.prior_score}/4` → `{ra.evaluation.provisional_score}/4`"
        )

    st.markdown("#### Validated Source References")
    seen_cits: set[str] = set()
    for a in audits:
        for cit in a.citations:
            if cit.evidence_id not in seen_cits:
                seen_cits.add(cit.evidence_id)
                href = safe_github_href(cit.permalink)
                st.markdown(f"- **{cit.evidence_id}**: [{cit.file_path}#L{cit.start_line}-L{cit.end_line}]({href}) (`{cit.evidence_type.value}`)")

    html_export = build_html_report(
        report=report,
        project_title=st.session_state.get("project_title", ""),
        project_description=st.session_state.get("project_description", ""),
        student_answers=st.session_state.get("student_answers", {}),
        is_cached_demo=is_demo,
    )
    json_export = export_report_json(
        report=report,
        project_title=st.session_state.get("project_title", ""),
        project_description=st.session_state.get("project_description", ""),
        student_answers=st.session_state.get("student_answers", {}),
        is_cached_demo=is_demo,
    )

    dl1, dl2 = st.columns(2)
    slug = report.repository.replace("/", "_")
    dl1.download_button(
        "Download HTML Capability Report",
        data=html_export,
        file_name=f"evidence_report_{slug}_{report.commit_sha[:7]}.html",
        mime="text/html",
        use_container_width=True,
        type="primary",
    )
    dl2.download_button(
        "Download JSON Capability Report",
        data=json_export,
        file_name=f"evidence_report_{slug}_{report.commit_sha[:7]}.json",
        mime="application/json",
        use_container_width=True,
    )


def main() -> None:
    st.set_page_config(page_title="Project Evidence Lab", page_icon="🔬", layout="wide")
    _inject_styles()
    _init_state()
    _render_header_and_nav()

    active = st.session_state["active_screen"]
    if active == SCREENS[0]:
        _render_screen_1_intake()
    elif active == SCREENS[1]:
        _render_screen_2_evidence()
    elif active == SCREENS[2]:
        _render_screen_3_defence()
    else:
        _render_screen_4_report()


if __name__ == "__main__":
    main()
