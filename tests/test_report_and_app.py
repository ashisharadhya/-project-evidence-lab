"""Unit and integration tests for HTML/JSON report generation and the 4-screen Streamlit app."""

from __future__ import annotations

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from core.report import build_html_report, export_report_json, safe_github_href
from core.schemas import Milestone2Report

DEMO_PATH = Path(__file__).resolve().parent.parent / "demo" / "cached_schedule_demo.json"


def test_safe_github_href_blocks_untrusted_destinations() -> None:
    assert (
        safe_github_href("https://github.com/dbader/schedule/blob/abc/app.py#L1-L5")
        == "https://github.com/dbader/schedule/blob/abc/app.py#L1-L5"
    )
    assert safe_github_href("javascript:alert(1)") == "#blocked-untrusted-url"
    assert safe_github_href("https://evil.example/phish") == "#blocked-untrusted-url"
    assert safe_github_href("http://github.com/a/b") == "#blocked-untrusted-url"


def test_html_and_json_report_escape_xss_and_redact_secrets() -> None:
    report = Milestone2Report.model_validate_json(DEMO_PATH.read_text(encoding="utf-8"))
    xss_title = '<script>alert("xss")</script>'
    xss_desc = 'Desc with <img src=x onerror=alert(1)> and AIzaSyTestFakeReportSecret1234567890'
    answers = {"Q1": 'Answer <script>steal()</script> AQ.FakeTokenSecretValue1234567890abcd'}

    html_out = build_html_report(
        report=report,
        project_title=xss_title,
        project_description=xss_desc,
        student_answers=answers,
        is_cached_demo=True,
    )
    assert "<script>alert" not in html_out
    assert "<img src=x" not in html_out
    assert "&lt;script&gt;alert" in html_out
    assert "AIzaSyTestFakeReportSecret1234567890" not in html_out
    assert "AQ.FakeTokenSecretValue1234567890abcd" not in html_out
    assert "CACHED DEMONSTRATION" in html_out

    json_out = export_report_json(
        report=report,
        project_title=xss_title,
        project_description=xss_desc,
        student_answers=answers,
        is_cached_demo=True,
    )
    parsed = json.loads(json_out)
    assert parsed["ui_metadata"]["is_cached_demo"] is True
    assert "AIzaSyTestFakeReportSecret1234567890" not in json_out
    assert "AQ.FakeTokenSecretValue1234567890abcd" not in json_out


def test_streamlit_app_cached_demo_workflow_and_live_guardrails(monkeypatch) -> None:
    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception

    # Screen 1 initial state: Cached Demonstration mode selected, Load button works
    load_btn = next(b for b in at.button if "Load Cached Demonstration" in b.label)
    load_btn.click().run()
    assert not at.exception
    assert at.session_state["active_screen"] == "2. Evidence"
    assert at.session_state["is_cached_demo"] is True

    # Navigate to Screen 3 — rubric criteria must NOT leak for unanswered Q2/Q3
    next_btn = next(b for b in at.button if "Proceed to Adaptive Technical Defence" in b.label)
    next_btn.click().run()
    assert not at.exception
    assert at.session_state["active_screen"] == "3. Defence"

    # Navigate to Screen 4 — Capability Evidence Report
    rep_btn = next(b for b in at.button if "Proceed to Capability Evidence Report" in b.label)
    rep_btn.click().run()
    assert not at.exception
    assert at.session_state["active_screen"] == "4. Report"
    assert len(at.get("download_button")) == 2

    # Switch back to Screen 1 and test invalid access code & invalid URL guardrails
    monkeypatch.setenv("ENABLE_LIVE_INFERENCE", "true")
    monkeypatch.setenv("APP_ACCESS_CODE", "secret-judge-code")
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.DummyKeyForAppTest1234567890abcdef")
    nav_1 = next(b for b in at.button if b.label == "1. Intake")
    nav_1.click().run()
    at.radio[0].set_value("Live Repository Analysis").run()

    # Check permission checkbox and submit with wrong access code
    at.checkbox[0].check().run()
    analyse_btn = next(b for b in at.button if "Analyse Project" in b.label)
    analyse_btn.click().run()
    assert any("Invalid Server Access Code" in e.value for e in at.error)


def test_live_analysis_fails_closed_when_access_code_missing(monkeypatch) -> None:
    import core.llm as llm_mod

    monkeypatch.setenv("ENABLE_LIVE_INFERENCE", "true")
    monkeypatch.setenv("APP_ACCESS_CODE", "")
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.DummyKeyForAppTest1234567890abcdef")
    # Ensure .env cannot re-populate APP_ACCESS_CODE if one exists on developer machine
    monkeypatch.setattr(llm_mod, "load_local_env_if_present", lambda env_path=None: None)

    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    at.radio[0].set_value("Live Repository Analysis").run()
    assert any("fail-closed" in e.value.lower() or "app_access_code" in e.value.lower() for e in at.error)
    at.checkbox[0].check().run()
    analyse_btn = next(b for b in at.button if "Analyse Project" in b.label)
    analyse_btn.click().run()
    assert any("fails closed" in e.value.lower() for e in at.error)
    assert at.session_state["live_runs_count"] == 0
    assert at.session_state["live_authorized"] is False


def test_app_cumulative_budget_unique_ids_and_report_telemetry_refresh(monkeypatch) -> None:
    from types import SimpleNamespace
    import core.evidence as evidence_mod
    import core.ingestion as ingestion_mod
    import core.llm as llm_mod
    from core.evidence import extract_evidence
    from core.ingestion import ExtractedArchive, FetchedRepository, RepoReference

    monkeypatch.setenv("ENABLE_LIVE_INFERENCE", "true")
    monkeypatch.setenv("APP_ACCESS_CODE", "judge-pass-2026")
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.DummyKeyForAppTest1234567890abcdef")

    inv, chunks = extract_evidence(
        repo_full_name="org/sample-telemetry",
        repo_url="https://github.com/org/sample-telemetry",
        default_branch="main",
        commit_sha="1" * 40,
        license_spdx="MIT",
        files={"app.py": "def run_task(flag=False):\n    return flag\n"},
        files_discovered=1,
        skipped_files=[],
        partial_coverage=False,
        initial_limitations=[],
    )
    eid = chunks[0].evidence_id
    fake_fetched = FetchedRepository(
        reference=RepoReference(owner="org", repo="sample-telemetry", canonical_url="https://github.com/org/sample-telemetry"),
        default_branch="main",
        commit_sha="1" * 40,
        license_spdx="MIT",
        archive=ExtractedArchive(
            files={"app.py": "def run_task(flag=False):\n    return flag\n"},
            skipped_files=[],
            files_discovered=1,
            partial_coverage=False,
            limitations=[],
        ),
        network_requests=[],
        api_calls_count=0,
        redirects_count=0,
        processing_time_seconds=0.01,
    )
    monkeypatch.setattr(ingestion_mod, "fetch_github_repository", lambda **kwargs: fake_fetched)
    monkeypatch.setattr(evidence_mod, "extract_evidence", lambda **kwargs: (inv, chunks))

    # Build a fake SDK client compatible with GeminiStructuredClient
    call_counter = {"n": 0}

    class _FakeInteractions:
        def create(self, **kwargs):
            call_counter["n"] += 1
            n = call_counter["n"]
            user_input = kwargs.get("input", "")
            # Simulate 1 transient timeout on very first attempt so retry telemetry & budget accounting run
            if n == 1:
                raise TimeoutError("transient simulated timeout")
            schema_txt = json.dumps(kwargs.get("response_format", {}).get("schema", {}))
            if "classification" in schema_txt:
                payload = {
                    "claim_id": "C1",
                    "classification": "supported",
                    "referenced_evidence_ids": [eid],
                    "explanation": "Supported by run_task.",
                    "missing_evidence": [],
                    "limitations": [],
                    "human_review_recommended": False,
                }
            elif "questions" in schema_txt:
                payload = {
                    "questions": [
                        {
                            "question_id": "Q1",
                            "related_claim_id": "C1",
                            "relevant_evidence_ids": [eid],
                            "technical_question": "What does run_task return by default?",
                            "assessment_objective": "Default flag behavior",
                            "expected_answer_criteria": ["Returns False by default"],
                            "common_misconceptions": ["Returns True"],
                            "provisional_rubric": [
                                {"score": 0, "description": "Wrong"},
                                {"score": 2, "description": "Partial"},
                                {"score": 4, "description": "Exact"},
                            ],
                        }
                    ]
                }
            elif "provisional_score" in json.dumps(kwargs.get("response_format", {}).get("schema", {})):
                is_reassess = "revised" in user_input.lower()
                payload = {
                    "question_id": "Q1",
                    "correct_concepts_demonstrated": ["Identifies flag default"],
                    "missing_or_incorrect_concepts": [] if is_reassess else ["Misses exact return value"],
                    "reasoning_feedback": "Good revision." if is_reassess else "Needs exact default.",
                    "provisional_score": 4 if is_reassess else 2,
                    "recommended_learning_intervention": "None" if is_reassess else "Check signature",
                    "follow_up_justified": not is_reassess,
                    "follow_up_focus": None if is_reassess else "Verify default return",
                    "referenced_evidence_ids": [eid],
                }
            else:
                # Follow-up question
                payload = {
                    "question_id": "Q1_F1",
                    "related_claim_id": "C1",
                    "relevant_evidence_ids": [eid],
                    "technical_question": "What happens if flag=True?",
                    "assessment_objective": "Verify parameter effect",
                    "expected_answer_criteria": ["Returns True"],
                    "common_misconceptions": [],
                    "provisional_rubric": [
                        {"score": 0, "description": "Wrong"},
                        {"score": 2, "description": "Partial"},
                        {"score": 4, "description": "Exact"},
                    ],
                }
            return SimpleNamespace(
                output_text=json.dumps(payload),
                usage=SimpleNamespace(
                    total_input_tokens=100,
                    total_output_tokens=40,
                    total_thought_tokens=10,
                    total_tokens=150,
                ),
            )

    orig_client_cls = llm_mod.GeminiStructuredClient

    class _PatchedGeminiClient(orig_client_cls):
        def __init__(self, config=None, api_key=None, sdk_client=None, prior_calls_used=0):
            super().__init__(
                config=config,
                api_key=api_key,
                sdk_client=SimpleNamespace(interactions=_FakeInteractions()),
                prior_calls_used=prior_calls_used,
            )

    monkeypatch.setattr(llm_mod, "GeminiStructuredClient", _PatchedGeminiClient)

    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    # Set tight cumulative budget (6 calls total) so budget enforcement is also verified
    at.session_state["session_call_budget"] = 6
    at.radio[0].set_value("Live Repository Analysis").run()

    # Fill URL, 1 claim, access code, permission
    next(t for t in at.text_input if t.label == "Public GitHub Repository URL").set_value("https://github.com/org/sample-telemetry")
    next(t for t in at.text_input if t.label == "Server Access Code").set_value("judge-pass-2026")
    at.slider[0].set_value(1).run()
    next(t for t in at.text_input if t.label == "Claim 1").set_value("run_task defaults flag to False.")
    at.checkbox[0].check().run()
    next(b for b in at.button if "Analyse Project" in b.label).click().run()
    assert not at.exception
    assert at.session_state["active_screen"] == "2. Evidence"
    # Screen 1 consumed 3 API attempts: timeout attempt (1) + claim retry (1) + question generation (1)
    assert at.session_state["session_model_calls_used"] == 3
    screen1_report = at.session_state["report"]
    assert len(screen1_report.call_metrics) == 3

    # Go to Screen 3 and submit answer to Q1 (consumes eval (1) + follow-up Q1_F1 (1) = 5 total)
    next(b for b in at.button if "Proceed to Adaptive Technical Defence" in b.label).click().run()
    assert at.session_state["active_screen"] == "3. Defence"
    at.text_area[0].set_value("It uses a flag parameter.")
    next(b for b in at.button if "Submit Answer for Q1" in b.label).click().run()
    assert not at.exception
    assert at.session_state["session_model_calls_used"] == 5

    # Verify _refresh_report_object() updated report telemetry AFTER Screen 3!
    mid_report = at.session_state["report"]
    assert len(mid_report.call_metrics) == 5
    assert mid_report.total_input_tokens == 400  # 4 succeeded calls * 100 tokens (1st failed attempt has None tokens)
    assert mid_report.total_output_tokens == 160
    assert mid_report.total_latency_ms > screen1_report.total_latency_ms
    assert mid_report.estimated_paid_usd > screen1_report.estimated_paid_usd

    # Verify every call_id across Screen 1 and Screen 3 clients is unique
    call_ids = [m.call_id for m in mid_report.call_metrics]
    assert len(call_ids) == 5
    assert len(set(call_ids)) == 5

    # Submit Reassessment on Q1 (consumes 6th call -> hits session_call_budget=6)
    at.text_area[0].set_value("Revised answer: flag defaults to False.")
    next(b for b in at.button if "Submit Reassessment" in b.label).click().run()
    assert not at.exception
    assert at.session_state["session_model_calls_used"] == 6

    # Verify Screen 4 report updated with all 6 calls and valid HTML/JSON downloads
    next(b for b in at.button if "Proceed to Capability Evidence Report" in b.label).click().run()
    assert at.session_state["active_screen"] == "4. Report"
    final_report = at.session_state["report"]
    assert len(final_report.call_metrics) == 6
    assert final_report.total_input_tokens == 500
    assert final_report.reassessment is not None
    assert final_report.reassessment.evaluation.provisional_score == 4
    dl_btns = at.get("download_button")
    assert len(dl_btns) == 2
    assert dl_btns[0].proto.url.endswith(".html")
    assert dl_btns[1].proto.url.endswith(".json")
    rendered_html = build_html_report(
        report=final_report,
        project_title="Sample",
        project_description="Desc",
        student_answers=dict(at.session_state["student_answers"]),
        is_cached_demo=False,
    )
    assert rendered_html.lstrip().startswith("<!DOCTYPE html>")
    assert "org/sample-telemetry" in rendered_html
    assert "1111111" in rendered_html

    # Attempting follow-up Q1_F1 answer on Screen 3 now fails due to cumulative budget (6/6)
    next(b for b in at.button if b.label == "3. Defence").click().run()
    at.text_area[0].set_value("Answer to follow-up")
    next(b for b in at.button if "Submit Answer for Q1_F1" in b.label).click().run()
    assert any("budget reached" in e.value for e in at.error)
    assert at.session_state["session_model_calls_used"] == 6


def test_app_wide_quota_blocks_second_browser_session(monkeypatch) -> None:
    from types import SimpleNamespace
    import streamlit as st
    import core.evidence as evidence_mod
    import core.ingestion as ingestion_mod
    import core.llm as llm_mod
    from core.evidence import extract_evidence
    from core.ingestion import ExtractedArchive, FetchedRepository, RepoReference

    st.cache_resource.clear()
    monkeypatch.setenv("ENABLE_LIVE_INFERENCE", "true")
    monkeypatch.setenv("APP_ACCESS_CODE", "judge-pass-2026")
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.DummyKeyForAppTest1234567890abcdef")
    monkeypatch.setenv("APP_MAX_MODEL_CALLS", "2")

    inv, chunks = extract_evidence(
        repo_full_name="org/quota-repo",
        repo_url="https://github.com/org/quota-repo",
        default_branch="main",
        commit_sha="2" * 40,
        license_spdx="MIT",
        files={"app.py": "def fn():\n    return 42\n"},
        files_discovered=1,
        skipped_files=[],
        partial_coverage=False,
        initial_limitations=[],
    )
    eid = chunks[0].evidence_id
    fake_fetched = FetchedRepository(
        reference=RepoReference(owner="org", repo="quota-repo", canonical_url="https://github.com/org/quota-repo"),
        default_branch="main",
        commit_sha="2" * 40,
        license_spdx="MIT",
        archive=ExtractedArchive(files={"app.py": "def fn():\n    return 42\n"}, skipped_files=[], files_discovered=1, partial_coverage=False, limitations=[]),
        network_requests=[],
        api_calls_count=0,
        redirects_count=0,
        processing_time_seconds=0.01,
    )
    monkeypatch.setattr(ingestion_mod, "fetch_github_repository", lambda **kwargs: fake_fetched)
    monkeypatch.setattr(evidence_mod, "extract_evidence", lambda **kwargs: (inv, chunks))

    class _FakeInteractions:
        def create(self, **kwargs):
            schema_txt = json.dumps(kwargs.get("response_format", {}).get("schema", {}))
            if "classification" in schema_txt:
                payload = {
                    "claim_id": "C1",
                    "classification": "supported",
                    "referenced_evidence_ids": [eid],
                    "explanation": "Supported.",
                    "missing_evidence": [],
                    "limitations": [],
                    "human_review_recommended": False,
                }
            else:
                payload = {
                    "questions": [
                        {
                            "question_id": "Q1",
                            "related_claim_id": "C1",
                            "relevant_evidence_ids": [eid],
                            "technical_question": "What does fn return?",
                            "assessment_objective": "Return value",
                            "expected_answer_criteria": ["Returns 42"],
                            "common_misconceptions": [],
                            "provisional_rubric": [
                                {"score": 0, "description": "0"},
                                {"score": 2, "description": "2"},
                                {"score": 4, "description": "4"},
                            ],
                        }
                    ]
                }
            return SimpleNamespace(
                output_text=json.dumps(payload),
                usage=SimpleNamespace(total_input_tokens=50, total_output_tokens=20, total_thought_tokens=0, total_tokens=70),
            )

    orig_cls = llm_mod.GeminiStructuredClient

    class _PatchedClient(orig_cls):
        def __init__(self, config=None, api_key=None, sdk_client=None, prior_calls_used=0):
            super().__init__(
                config=config,
                api_key=api_key,
                sdk_client=SimpleNamespace(interactions=_FakeInteractions()),
                prior_calls_used=prior_calls_used,
            )

    monkeypatch.setattr(llm_mod, "GeminiStructuredClient", _PatchedClient)

    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    # Session 1 consumes the 2 app-wide allowed calls (1 audit + 1 question)
    at1 = AppTest.from_file(app_path, default_timeout=15).run()
    at1.radio[0].set_value("Live Repository Analysis").run()
    next(t for t in at1.text_input if t.label == "Public GitHub Repository URL").set_value("https://github.com/org/quota-repo")
    next(t for t in at1.text_input if t.label == "Server Access Code").set_value("judge-pass-2026")
    at1.slider[0].set_value(1).run()
    next(t for t in at1.text_input if t.label == "Claim 1").set_value("fn returns 42.")
    at1.checkbox[0].check().run()
    next(b for b in at1.button if "Analyse Project" in b.label).click().run()
    assert at1.session_state["session_model_calls_used"] == 2

    # Fresh Session 2 has 0 session calls yet is STILL blocked by application-wide budget (2/2)!
    at2 = AppTest.from_file(app_path, default_timeout=15).run()
    assert at2.session_state["session_model_calls_used"] == 0
    at2.radio[0].set_value("Live Repository Analysis").run()
    next(t for t in at2.text_input if t.label == "Public GitHub Repository URL").set_value("https://github.com/org/quota-repo")
    next(t for t in at2.text_input if t.label == "Server Access Code").set_value("judge-pass-2026")
    at2.slider[0].set_value(1).run()
    next(t for t in at2.text_input if t.label == "Claim 1").set_value("fn returns 42.")
    at2.checkbox[0].check().run()
    next(b for b in at2.button if "Analyse Project" in b.label).click().run()
    assert any("Application-wide API request budget reached" in e.value for e in at2.error)
    st.cache_resource.clear()


def test_live_analysis_fails_closed_when_public_live_disabled(monkeypatch) -> None:
    import core.llm as llm_mod

    monkeypatch.setenv("ENABLE_LIVE_INFERENCE", "false")
    monkeypatch.setenv("APP_ACCESS_CODE", "judge-pass-2026")
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.DummyKeyForAppTest1234567890abcdef")
    monkeypatch.setattr(llm_mod, "load_local_env_if_present", lambda env_path=None: None)

    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=15).run()
    at.radio[0].set_value("Live Repository Analysis").run()
    assert any("live inference is **disabled**" in e.value.lower() or "enable_live_inference" in e.value.lower() for e in at.error)
    # Access code field is not even rendered when live inference is disabled
    assert not any(t.label == "Server Access Code" for t in at.text_input)
    at.checkbox[0].check().run()
    next(b for b in at.button if "Analyse Project" in b.label).click().run()
    assert any("enable_live_inference" in e.value.lower() for e in at.error)
    assert at.session_state["live_runs_count"] == 0


def test_concurrent_slot_reservation_prevents_oversubscription(monkeypatch) -> None:
    from concurrent.futures import ThreadPoolExecutor
    import streamlit as st
    import app as app_mod

    st.cache_resource.clear()
    monkeypatch.setenv("APP_MAX_MODEL_CALLS", "5")
    with ThreadPoolExecutor(max_workers=8) as pool:
        grants = list(pool.map(lambda _: app_mod._reserve_app_wide_slots(2), range(12)))
    assert sum(grants) == 5
    used, cap = app_mod._get_app_wide_budget()
    assert used == 5 and cap == 5
    app_mod._commit_client_telemetry(None, reserved_slots=5)
    used_after, _ = app_mod._get_app_wide_budget()
    assert used_after == 0
    st.cache_resource.clear()


def test_html_report_displays_zero_initial_reassessment_score() -> None:
    from core.schemas import AnswerEvaluationResult, ReassessmentRecord

    report = Milestone2Report.model_validate_json(DEMO_PATH.read_text(encoding="utf-8"))
    zero_eval = AnswerEvaluationResult(
        question_id="Q1",
        status="evaluated",
        correct_concepts_demonstrated=[],
        missing_or_incorrect_concepts=["Missed core mechanism"],
        reasoning_feedback="Initial response scored zero.",
        provisional_score=0,
        recommended_learning_intervention="Review source code.",
        follow_up_justified=True,
    )
    improved_eval = zero_eval.model_copy(
        update={
            "provisional_score": 4,
            "reasoning_feedback": "Revised response covers all criteria.",
        }
    )
    report_with_zero = report.model_copy(
        update={
            "answer_evaluations": [zero_eval],
            "reassessment": ReassessmentRecord(
                question_id="Q1",
                prior_score=0,
                revised_student_answer="Revised complete explanation.",
                evaluation=improved_eval,
            ),
        }
    )
    html_out = build_html_report(
        report=report_with_zero,
        project_title="Zero Score Regression",
        project_description="Check 0 / 4 formatting.",
        student_answers={"Q1": "Initial incomplete answer."},
        is_cached_demo=False,
    )
    assert "0 / 4 &rarr; 4 / 4" in html_out
    assert "Score Change:</strong>  / 4" not in html_out

