"""Milestone 2 CLI entry point for repository-grounded claim auditing and technical assessment."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel

from core.evidence import extract_evidence, validate_loaded_snapshot
from core.ingestion import IngestionLimits, fetch_github_repository
from core.llm import GeminiStructuredClient, LLMError, MockStructuredClient, resolve_llm_config
from core.pipeline import AssessmentSession
from core.schemas import (
    AnswerEvaluationResult,
    GlobalRepoInventory,
    IngestionSummary,
    LLMConfig,
    RawAnswerEvaluationOutput,
    RawClaimAuditOutput,
    RawQuestionBatchOutput,
    RawTechnicalQuestion,
    RetrievalConfig,
)


class _SmokeCheckOutput(BaseModel):
    ok: bool
    summary: str


def _load_snapshot(
    repo_url: Optional[str],
    snapshot_path: Optional[Path],
) -> tuple[GlobalRepoInventory, list[Any]]:
    if snapshot_path is not None:
        summary = IngestionSummary.model_validate_json(snapshot_path.read_text(encoding="utf-8"))
        validate_loaded_snapshot(summary)
        return summary.inventory, summary.evidence_chunks

    if not repo_url:
        raise ValueError("Provide either --snapshot or --repo-url.")

    fetched = fetch_github_repository(repo_url=repo_url, limits=IngestionLimits())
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


def _load_claims(claims_file: Optional[Path], cli_claims: list[str]) -> list[tuple[str, str]]:
    if claims_file is not None:
        payload = json.loads(claims_file.read_text(encoding="utf-8"))
        rows = payload.get("claims", payload) if isinstance(payload, dict) else payload
        return [(str(item["claim_id"]), str(item["claim"])) for item in rows]
    if cli_claims:
        return [(f"C{i}", text) for i, text in enumerate(cli_claims, start=1)]
    raise ValueError("Provide --claims-file or at least one --claim.")


def _build_offline_mock_client() -> MockStructuredClient:
    """Explicit offline mock responder for development when API access is disabled."""

    def handler(stage: str, _sys: str, prompt: str, response_model: type[BaseModel]) -> dict[str, Any]:
        if response_model is RawClaimAuditOutput:
            # Extract claim id and first visible evidence ID deterministically from the prompt.
            import re

            cid_m = re.search(r'<CLAIM id="([^"]+)">', prompt)
            cid = cid_m.group(1) if cid_m else "C1"
            vis_ids = re.findall(r"\[(E\d+)\]\s+file=", prompt)
            if not vis_ids:
                return {
                    "claim_id": cid,
                    "classification": "insufficient_evidence",
                    "referenced_evidence_ids": [],
                    "explanation": "[MOCK OFFLINE] No retrieved chunks met threshold; cannot verify claim.",
                    "missing_evidence": ["Relevant implementation or execution evidence."],
                    "limitations": ["Offline mock inference used; not real Gemini reasoning."],
                    "human_review_recommended": True,
                    "human_review_reason": "Offline mock mode used.",
                }
            return {
                "claim_id": cid,
                "classification": "insufficient_evidence",
                "referenced_evidence_ids": [vis_ids[0]],
                "explanation": f"[MOCK OFFLINE] Inspected {vis_ids[0]}; mock mode reserves live semantic judgment for Gemini.",
                "missing_evidence": ["Live LLM reasoning over retrieved context."],
                "limitations": ["Offline mock inference used; not real Gemini reasoning."],
                "human_review_recommended": True,
                "human_review_reason": "Offline mock mode used.",
            }

        if response_model is RawQuestionBatchOutput:
            import re

            vis_ids = re.findall(r"\[(E\d+)\]\s+file=", prompt)
            eid = vis_ids[0] if vis_ids else "E001"
            return {
                "questions": [
                    {
                        "question_id": "Q1",
                        "related_claim_id": "C1",
                        "relevant_evidence_ids": [eid],
                        "technical_question": f"[MOCK OFFLINE] Explain the behavior implemented in {eid} and its edge-case behavior.",
                        "assessment_objective": "Verify code-level understanding of the cited evidence.",
                        "expected_answer_criteria": ["References exact control flow and edge cases in cited snippet."],
                        "common_misconceptions": ["Confusing static declarations with runtime guarantees."],
                        "provisional_rubric": [
                            {"score": 0, "description": "No relevant technical explanation."},
                            {"score": 2, "description": "Partially describes behavior without key constraint."},
                            {"score": 4, "description": "Accurately explains implementation and edge case."},
                        ],
                    }
                ]
            }

        if response_model is RawAnswerEvaluationOutput:
            import re

            vis_ids = re.findall(r"\[(E\d+)\]\s+file=", prompt)
            eid = vis_ids[0] if vis_ids else "E001"
            return {
                "question_id": "Q1",
                "correct_concepts_demonstrated": ["[MOCK OFFLINE] Submitted a response referencing project behavior."],
                "missing_or_incorrect_concepts": ["Live Gemini rubric grading not run in mock mode."],
                "reasoning_feedback": "[MOCK OFFLINE] Mock mode completed schema check only.",
                "provisional_score": 2,
                "recommended_learning_intervention": "Run live Gemini evaluation with GEMINI_API_KEY set.",
                "follow_up_justified": False,
                "follow_up_focus": None,
                "referenced_evidence_ids": [eid],
            }

        if response_model is RawTechnicalQuestion:
            import re

            vis_ids = re.findall(r"\[(E\d+)\]\s+file=", prompt)
            eid = vis_ids[0] if vis_ids else "E001"
            return {
                "question_id": "Q1_F1",
                "related_claim_id": "C1",
                "relevant_evidence_ids": [eid],
                "technical_question": "[MOCK OFFLINE] Follow-up placeholder.",
                "assessment_objective": "Placeholder.",
                "expected_answer_criteria": ["Placeholder."],
                "common_misconceptions": [],
                "provisional_rubric": [
                    {"score": 0, "description": "None"},
                    {"score": 2, "description": "Partial"},
                    {"score": 4, "description": "Full"},
                ],
            }

        raise ValueError(f"Unsupported mock schema: {response_model.__name__}")

    return MockStructuredClient(handler=handler)


def run_gemini_smoke_test(model_id: Optional[str] = None, thinking_level: str = "medium") -> dict[str, Any]:
    cfg = resolve_llm_config()
    if model_id:
        cfg.model_id = model_id
    cfg.thinking_level = thinking_level  # type: ignore[assignment]
    client = GeminiStructuredClient(config=cfg)
    result, metric = client.generate_structured(
        stage="api_smoke_test",
        system_instruction="Return concise structured JSON confirming availability.",
        user_prompt="Confirm that structured JSON output works. Set ok=true and a short summary.",
        response_model=_SmokeCheckOutput,
    )
    return {
        "ok": result.ok,
        "summary": result.summary,
        "model_id": metric.model_id,
        "thinking_level": metric.thinking_level,
        "latency_ms": metric.latency_ms,
        "input_tokens": metric.input_tokens,
        "output_tokens": metric.output_tokens,
        "thought_tokens": metric.thought_tokens,
        "total_tokens": metric.total_tokens,
        "estimated_paid_usd": metric.estimated_paid_usd,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Project Evidence Lab — Milestone 2 CLI")
    parser.add_argument("--repo-url", help="Public GitHub repository URL")
    parser.add_argument("--snapshot", type=Path, help="Path to validated Milestone 1 JSON snapshot")
    parser.add_argument("--claims-file", type=Path, help="JSON file containing claims")
    parser.add_argument("--claim", action="append", default=[], help="Technical claim (repeatable)")
    parser.add_argument("--answers-file", type=Path, help="JSON mapping question_id -> student answer")
    parser.add_argument("--interactive", action="store_true", help="Prompt interactively for student answers")
    parser.add_argument("--model-id", help="Override Gemini MODEL_ID")
    parser.add_argument("--thinking-level", default="medium", choices=["low", "medium", "high", "xhigh"])
    parser.add_argument("--timeout", type=float, default=30.0, help="Per-call API timeout in seconds")
    parser.add_argument("--verbose", action="store_true", help="Print per-stage progress")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--mock", action="store_true", help="Run in explicitly labelled offline mock mode")
    parser.add_argument("--smoke-test-gemini", action="store_true", help="Run Gemini structured-output smoke test")
    parser.add_argument("--max-questions", type=int, default=3)
    parser.add_argument("--reassess-answer", help="Optional revised answer for single-gap reassessment on Q1")
    parser.add_argument("--out", type=Path, default=Path("outputs/milestone2_report.json"))
    args = parser.parse_args()

    if args.smoke_test_gemini:
        smoke = run_gemini_smoke_test(model_id=args.model_id, thinking_level=args.thinking_level)
        print(json.dumps(smoke, indent=2))
        return

    inventory, chunks = _load_snapshot(args.repo_url, args.snapshot)
    claims = _load_claims(args.claims_file, args.claim)

    if args.mock:
        llm_client: Any = _build_offline_mock_client()
    else:
        base_cfg = resolve_llm_config()
        if args.model_id:
            base_cfg.model_id = args.model_id
        base_cfg.thinking_level = args.thinking_level
        base_cfg.timeout_seconds = args.timeout
        llm_client = GeminiStructuredClient(config=base_cfg)

    session = AssessmentSession(
        inventory=inventory,
        chunks=chunks,
        llm_client=llm_client,
        retrieval_config=RetrievalConfig(top_k=args.top_k),
    )

    cb = (lambda msg: print(msg, flush=True)) if args.verbose else None
    retrievals, audits, redactions = session.run_claim_audits(claims, progress_callback=cb)
    if args.verbose:
        print("[questions] generating initial questions...", flush=True)
    questions, q_errors = session.generate_initial_questions(audits, retrievals, max_questions=args.max_questions)
    if args.verbose:
        print(f"[questions] generated={len(questions)} errors={q_errors}", flush=True)

    answers_map: dict[str, str] = {}
    if args.answers_file and args.answers_file.is_file():
        answers_map = json.loads(args.answers_file.read_text(encoding="utf-8"))

    evaluations: list[AnswerEvaluationResult] = []
    follow_ups = []

    for q in questions:
        if q.question_id in answers_map:
            ans = answers_map[q.question_id]
        elif args.interactive:
            print(f"\n[{q.question_id}] (Cited: {', '.join(q.relevant_evidence_ids)})\n{q.technical_question}")
            ans = input("Student answer: ").strip()
        else:
            ans = ""

        if ans:
            ev = session.evaluate_student_answer(q, ans)
            evaluations.append(ev)
            if ev.status == "evaluated" and ev.follow_up_justified and session.follow_ups_used < session.max_follow_ups:
                fq, _ = session.generate_follow_up(q, ev)
                if fq is not None:
                    follow_ups.append(fq)

    reassessment = None
    if args.reassess_answer and questions and evaluations:
        reassessment, _ = session.reassess_single_gap(questions[0], evaluations[0], args.reassess_answer)

    try:
        sdk_ver = importlib.metadata.version("google-genai")
    except importlib.metadata.PackageNotFoundError:
        sdk_ver = "unknown"

    report = session.build_report(
        retrievals=retrievals,
        audits=audits,
        questions=questions,
        evaluations=evaluations,
        follow_ups=follow_ups,
        reassessment=reassessment,
        redactions=redactions,
        sdk_version=sdk_ver,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "execution_mode": report.execution_mode,
                "repository": report.repository,
                "commit_sha": report.commit_sha,
                "snapshot_id": report.snapshot_id,
                "evidence_index_id": report.evidence_index_id,
                "model_id": report.llm_config.model_id,
                "claims_audited": len(report.claim_audits),
                "validation_failures": sum(1 for a in report.claim_audits if a.status == "validation_failed"),
                "execution_errors": sum(1 for a in report.claim_audits if a.status == "execution_error"),
                "questions_generated": len(report.questions),
                "question_errors": q_errors,
                "answers_evaluated": len(report.answer_evaluations),
                "follow_ups_generated": len(report.follow_up_questions),
                "total_latency_ms": report.total_latency_ms,
                "total_input_tokens": report.total_input_tokens,
                "total_output_tokens": report.total_output_tokens,
                "total_thought_tokens": report.total_thought_tokens,
                "output_file": str(args.out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
