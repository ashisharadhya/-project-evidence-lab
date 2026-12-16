"""Self-contained HTML and JSON capability evidence report generation with strict XSS escaping."""

from __future__ import annotations

import html
import json
from typing import Any, Optional
from urllib.parse import urlparse

from core.evidence import sanitize_text_for_model
from core.schemas import ClaimClassification, Milestone2Report


def _esc(val: object) -> str:
    """Escape untrusted text for safe HTML rendering and sanitize any residual secret patterns."""
    text = "" if val is None else str(val)
    sanitized, _ = sanitize_text_for_model(text, evidence_id="report", file_path="html_export")
    return html.escape(sanitized, quote=True)


def safe_github_href(url: str) -> str:
    """Permit only HTTPS GitHub URLs in exported report anchors."""
    parsed = urlparse((url or "").strip())
    if parsed.scheme.lower() == "https" and (parsed.hostname or "").lower() == "github.com":
        return html.escape(url.strip(), quote=True)
    return "#blocked-untrusted-url"


def _badge_style(label: str) -> tuple[str, str]:
    low = label.lower()
    if low == "supported":
        return "#DCFCE7", "#166534"
    if low == "contradicted":
        return "#FEE2E2", "#991B1B"
    if low == "insufficient_evidence":
        return "#FEF3C7", "#92400E"
    if low in {"validation_failed", "execution_error"}:
        return "#F3E8FF", "#6B21A8"
    return "#E2E8F0", "#334155"


def _render_badge(text: str) -> str:
    bg, fg = _badge_style(text)
    return (
        f'<span style="display:inline-block;padding:3px 10px;border-radius:999px;'
        f'font-size:12px;font-weight:600;background:{bg};color:{fg};">'
        f"{_esc(text.replace('_', ' ').upper())}</span>"
    )


def build_html_report(
    report: Milestone2Report,
    project_title: str = "",
    project_description: str = "",
    student_answers: Optional[dict[str, str]] = None,
    is_cached_demo: bool = False,
) -> str:
    """Generate a self-contained, XSS-safe HTML Capability Evidence Report."""
    answers = student_answers or {}
    mode_label = (
        "CACHED DEMONSTRATION (Pre-computed trace)"
        if is_cached_demo
        else ("LIVE GEMINI INFERENCE" if report.execution_mode == "live_gemini" else "OFFLINE MOCK MODE")
    )

    counts = {
        "supported": sum(1 for a in report.claim_audits if a.classification == ClaimClassification.SUPPORTED),
        "contradicted": sum(1 for a in report.claim_audits if a.classification == ClaimClassification.CONTRADICTED),
        "insufficient": sum(
            1 for a in report.claim_audits if a.classification == ClaimClassification.INSUFFICIENT_EVIDENCE
        ),
        "errors": sum(1 for a in report.claim_audits if a.status != "validated"),
    }

    inv = report.inventory_summary
    repo_link = safe_github_href(f"https://github.com/{report.repository}/tree/{report.commit_sha}")

    claims_html: list[str] = []
    for audit in report.claim_audits:
        status_label = audit.classification.value if audit.classification else audit.status
        cits_html = []
        for cit in audit.citations:
            href = safe_github_href(cit.permalink)
            cits_html.append(
                f'<div class="citation">'
                f'<div class="cit-meta"><strong>{_esc(cit.evidence_id)}</strong> · '
                f'<a href="{href}" target="_blank" rel="noopener noreferrer">'
                f"{_esc(cit.file_path)}#L{cit.start_line}-L{cit.end_line}</a> "
                f"({ _esc(cit.evidence_type.value) })</div>"
                f"<pre><code>{_esc(cit.excerpt)}</code></pre>"
                f"</div>"
            )
        missing_html = (
            "<ul>" + "".join(f"<li>{_esc(m)}</li>" for m in audit.missing_evidence) + "</ul>"
            if audit.missing_evidence
            else "<p class='muted'>None listed.</p>"
        )
        err_note = (
            f"<p class='warn'><strong>Execution/Validation Note:</strong> {_esc(audit.execution_error or '; '.join(audit.validation_errors))}</p>"
            if audit.status != "validated"
            else ""
        )
        hr_note = (
            f"<p class='note'><strong>Human Review Recommended:</strong> {_esc(audit.human_review_reason or 'Verify limitations and context manually.')}</p>"
            if audit.human_review_recommended
            else ""
        )
        claims_html.append(
            f"""
            <div class="card">
              <div class="card-head">
                <span class="id-pill">{_esc(audit.claim_id)}</span>
                {_render_badge(status_label)}
              </div>
              <p class="claim-text">{_esc(audit.original_claim)}</p>
              <p><strong>Evidence Explanation:</strong> {_esc(audit.explanation)}</p>
              {err_note}
              {hr_note}
              <div class="sub"><strong>Missing Evidence:</strong>{missing_html}</div>
              <div class="sub"><strong>Validated Source Citations:</strong>{"".join(cits_html) or "<p class='muted'>No citations attached.</p>"}</div>
            </div>
            """
        )

    eval_by_qid = {ev.question_id: ev for ev in report.answer_evaluations}
    all_questions = list(report.questions) + list(report.follow_up_questions)
    defence_html: list[str] = []
    for q in all_questions:
        ev = eval_by_qid.get(q.question_id)
        ans_text = answers.get(q.question_id, "")
        cit_links = ", ".join(
            f'<a href="{safe_github_href(c.permalink)}" target="_blank" rel="noopener noreferrer">{_esc(c.evidence_id)} ({_esc(c.file_path)}#L{c.start_line}-L{c.end_line})</a>'
            for c in q.citations
        )
        if ev is not None:
            score_str = f"{ev.provisional_score} / 4" if ev.provisional_score is not None else f"Not Scored ({ev.status})"
            correct_ul = "".join(f"<li>{_esc(c)}</li>" for c in ev.correct_concepts_demonstrated) or "<li>None recorded</li>"
            missing_ul = "".join(f"<li>{_esc(m)}</li>" for m in ev.missing_or_incorrect_concepts) or "<li>None recorded</li>"
            eval_block = f"""
              <p><strong>Submitted Answer:</strong> {_esc(ans_text or '(recorded in session)')}</p>
              <p><strong>Provisional Rubric Score:</strong> <span class="score-pill">{_esc(score_str)}</span></p>
              <p><strong>Reasoning Feedback:</strong> {_esc(ev.reasoning_feedback)}</p>
              <div class="two-col">
                <div><strong>Demonstrated Concepts</strong><ul>{correct_ul}</ul></div>
                <div><strong>Gaps / Misconceptions</strong><ul>{missing_ul}</ul></div>
              </div>
              <p class="intervention"><strong>Recommended Learning Intervention:</strong> {_esc(ev.recommended_learning_intervention)}</p>
            """
        else:
            eval_block = "<p class='muted'>Question generated; no response evaluated in this export.</p>"

        tag = "FOLLOW-UP" if q.is_follow_up else "CORE QUESTION"
        defence_html.append(
            f"""
            <div class="card">
              <div class="card-head">
                <span class="id-pill">{_esc(q.question_id)}</span>
                {_render_badge(tag)}
                <span class="muted">Related claim: {_esc(q.related_claim_id)}</span>
              </div>
              <p class="claim-text">{_esc(q.technical_question)}</p>
              <p class="muted"><strong>Grounded Citations:</strong> {cit_links or "None"}</p>
              {eval_block}
            </div>
            """
        )

    reassess_html = ""
    if report.reassessment is not None:
        ra = report.reassessment
        new_score = ra.evaluation.provisional_score
        prior_disp = f"{ra.prior_score} / 4" if ra.prior_score is not None else "N/A"
        new_disp = f"{new_score} / 4" if new_score is not None else f"Not Scored ({ra.evaluation.status})"
        reassess_html = f"""
        <section>
          <h2>Single-Gap Reassessment</h2>
          <div class="card">
            <p><strong>Question:</strong> {_esc(ra.question_id)} · <strong>Score Change:</strong> {_esc(prior_disp)} &rarr; {_esc(new_disp)}</p>
            <p><strong>Revised Answer:</strong> {_esc(ra.revised_student_answer)}</p>
            <p><strong>Updated Feedback:</strong> {_esc(ra.evaluation.reasoning_feedback)}</p>
          </div>
        </section>
        """

    title_display = _esc(project_title or report.repository)
    desc_display = _esc(project_description or "Evidence-grounded technical claim audit and capability defence.")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Project Evidence Lab — Capability Evidence Report ({title_display})</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#F8FAFC; color:#0F172A; margin:0; padding:32px 16px; line-height:1.55; }}
    .container {{ max-width:960px; margin:0 auto; }}
    header {{ background:#FFFFFF; border:1px solid #E2E8F0; border-radius:12px; padding:24px; margin-bottom:20px; }}
    h1 {{ margin:0 0 6px 0; font-size:24px; }}
    h2 {{ font-size:18px; margin:24px 0 12px 0; border-bottom:1px solid #E2E8F0; padding-bottom:6px; }}
    .mode-banner {{ display:inline-block; background:#EFF6FF; color:#1D4ED8; border:1px solid #BFDBFE; padding:4px 10px; border-radius:6px; font-size:12px; font-weight:700; margin-bottom:10px; }}
    .disclaimer {{ background:#FFFBEB; border:1px solid #FDE68A; color:#92400E; padding:12px 16px; border-radius:8px; font-size:13px; margin-bottom:20px; }}
    .metrics {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin-bottom:20px; }}
    .metric {{ background:#FFFFFF; border:1px solid #E2E8F0; border-radius:10px; padding:14px; }}
    .metric .num {{ font-size:22px; font-weight:700; }}
    .metric .lbl {{ font-size:12px; color:#475569; }}
    .card {{ background:#FFFFFF; border:1px solid #E2E8F0; border-radius:10px; padding:18px; margin-bottom:14px; }}
    .card-head {{ display:flex; align-items:center; gap:10px; margin-bottom:8px; flex-wrap:wrap; }}
    .id-pill {{ font-weight:700; font-size:13px; background:#F1F5F9; padding:2px 8px; border-radius:6px; }}
    .score-pill {{ font-weight:700; background:#EFF6FF; color:#1D4ED8; padding:2px 8px; border-radius:6px; }}
    .claim-text {{ font-size:15px; font-weight:600; margin:6px 0 10px 0; }}
    .citation {{ background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; padding:10px; margin-top:8px; }}
    .cit-meta {{ font-size:13px; margin-bottom:6px; }}
    pre {{ background:#0F172A; color:#E2E8F0; padding:10px; border-radius:6px; overflow-x:auto; font-size:12px; margin:0; }}
    .two-col {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
    .intervention {{ background:#F0FDF4; border-left:3px solid #16A34A; padding:8px 12px; border-radius:4px; }}
    .warn {{ background:#FEF2F2; border-left:3px solid #DC2626; padding:8px 12px; }}
    .note {{ background:#FFFBEB; border-left:3px solid #D97706; padding:8px 12px; }}
    .muted {{ color:#475569; font-size:13px; }}
    a {{ color:#1D4ED8; text-decoration:none; }}
    a:hover {{ text-decoration:underline; }}
    @media (max-width:640px) {{ .two-col {{ grid-template-columns:1fr; }} }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="mode-banner">{_esc(mode_label)}</div>
      <h1>Project Evidence Lab — Capability Evidence Report</h1>
      <p><strong>Project:</strong> {title_display}</p>
      <p class="muted">{desc_display}</p>
      <p class="muted">
        <strong>Repository:</strong> <a href="{repo_link}" target="_blank" rel="noopener noreferrer">{_esc(report.repository)}</a> ·
        <strong>Commit:</strong> <code>{_esc(report.commit_sha[:12])}</code> ·
        <strong>Snapshot ID:</strong> <code>{_esc(report.snapshot_id)}</code> ·
        <strong>Index ID:</strong> <code>{_esc(report.evidence_index_id)}</code> ·
        <strong>Model:</strong> <code>{_esc(report.llm_config.model_id)}</code>
      </p>
    </header>

    <div class="disclaimer">
      <strong>Scope &amp; Human-Review Notice:</strong> Project Evidence Lab is a complementary formative assessment and claim-auditing aid, not a replacement for human mentors or validated automated grading. This report summarizes static AST evidence and unvalidated 0–4 formative rubric evaluations; small-scale benchmark results do not establish general accuracy, prove individual authorship, detect cheating, or determine hiring eligibility.
    </div>

    <div class="metrics">
      <div class="metric"><div class="num">{counts['supported']}</div><div class="lbl">Supported Claims</div></div>
      <div class="metric"><div class="num">{counts['contradicted']}</div><div class="lbl">Contradicted Claims</div></div>
      <div class="metric"><div class="num">{counts['insufficient']}</div><div class="lbl">Insufficient Evidence</div></div>
      <div class="metric"><div class="num">{_esc(inv.get('files_analysed', 0))}/{_esc(inv.get('files_discovered', 0))}</div><div class="lbl">Files Analysed</div></div>
    </div>

    <section>
      <h2>Repository Coverage &amp; Dependencies</h2>
      <div class="card">
        <p><strong>Runtime Dependencies:</strong> {_esc(', '.join(inv.get('runtime_dependencies', []) or ['(none declared)']))}</p>
        <p><strong>Optional Dependencies:</strong> {_esc(', '.join(inv.get('optional_dependencies', []) or ['(none declared)']))}</p>
        <p><strong>Development Dependencies:</strong> {_esc(', '.join(inv.get('dev_dependencies', []) or ['(none declared)']))}</p>
        <p><strong>Analysis Limitations:</strong> {_esc('; '.join(inv.get('analysis_limitations', []) or ['None reported for indexed Python/doc/manifest files.']))}</p>
        <p class="muted"><strong>Secret Redaction Notices:</strong> {len(report.redaction_notices)} boundary redaction event(s) recorded (raw secrets omitted).</p>
      </div>
    </section>

    <section>
      <h2>Technical Claim Audits</h2>
      {"".join(claims_html) or "<p class='muted'>No claims audited.</p>"}
    </section>

    <section>
      <h2>Adaptive Technical Defence</h2>
      {"".join(defence_html) or "<p class='muted'>No technical defence questions generated.</p>"}
    </section>

    {reassess_html}

    <section>
      <h2>Telemetry &amp; Reproducibility Metadata</h2>
      <div class="card">
        <p class="muted">
          <strong>Generated (UTC):</strong> {_esc(report.generated_at_utc)} ·
          <strong>Calls:</strong> {len(report.call_metrics)} ·
          <strong>Total Latency:</strong> {report.total_latency_ms} ms ·
          <strong>Tokens (In/Out/Thought):</strong> {report.total_input_tokens} / {report.total_output_tokens} / {report.total_thought_tokens} ·
          <strong>Paid-Tier Ref Estimate:</strong> ${report.estimated_paid_usd}
        </p>
        <p class="muted"><strong>Dependencies:</strong> {_esc(json.dumps(report.dependency_versions))}</p>
      </div>
    </section>
  </div>
</body>
</html>
"""


def export_report_json(
    report: Milestone2Report,
    project_title: str = "",
    project_description: str = "",
    student_answers: Optional[dict[str, str]] = None,
    is_cached_demo: bool = False,
) -> str:
    """Serialize sanitized capability report JSON with UI metadata."""
    payload: dict[str, Any] = json.loads(report.model_dump_json())
    payload["ui_metadata"] = {
        "project_title": sanitize_text_for_model(project_title, "report", "title")[0],
        "project_description": sanitize_text_for_model(project_description, "report", "description")[0],
        "is_cached_demo": is_cached_demo,
        "student_answers": {
            k: sanitize_text_for_model(v, "report", f"answer:{k}")[0]
            for k, v in (student_answers or {}).items()
        },
    }
    raw = json.dumps(payload, indent=2)
    sanitized, _ = sanitize_text_for_model(raw, evidence_id="report", file_path="json_export")
    return sanitized
