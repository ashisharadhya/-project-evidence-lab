"""Deterministic unit tests for benchmark metric calculations and naive B1 context packing."""

from __future__ import annotations

from core.schemas import (
    EvidenceChunk,
    EvidenceType,
    FileInventoryEntry,
    GlobalRepoInventory,
    IngestionLimits,
    IngestionSummary,
)
from evaluation.run_benchmark import _build_b1_naive_context, _compute_metrics


def test_compute_metrics_confusion_and_false_supported_rate() -> None:
    rows = [
        {
            "claim_id": "C1",
            "expected": "supported",
            "actual": "supported",
            "status": "validated",
            "cited_count": 1,
            "citations_structurally_valid": True,
            "retrieval_recall_at_5": 1.0,
            "latency_ms": 1000.0,
            "input_tokens": 100,
            "output_tokens": 50,
            "thought_tokens": 10,
            "estimated_paid_usd": 0.001,
        },
        {
            "claim_id": "C2",
            "expected": "contradicted",
            "actual": "supported",
            "status": "validated",
            "cited_count": 1,
            "citations_structurally_valid": False,
            "retrieval_recall_at_5": 0.5,
            "latency_ms": 2000.0,
            "input_tokens": 200,
            "output_tokens": 60,
            "thought_tokens": 20,
            "estimated_paid_usd": 0.002,
        },
        {
            "claim_id": "C3",
            "expected": "insufficient_evidence",
            "actual": "insufficient_evidence",
            "status": "validated",
            "cited_count": 0,
            "citations_structurally_valid": True,
            "retrieval_recall_at_5": None,
            "latency_ms": 1500.0,
            "input_tokens": 150,
            "output_tokens": 40,
            "thought_tokens": 0,
            "estimated_paid_usd": 0.0015,
        },
    ]
    m = _compute_metrics(rows, "S1")
    assert m["claims_count"] == 3
    assert m["correct_count"] == 2
    assert m["accuracy"] == 0.6667
    assert m["false_supported_count"] == 1
    assert m["false_supported_rate"] == 0.5
    assert m["structural_citation_validity_rate"] == 0.5
    assert m["retrieval_recall_at_5"] == 0.75
    assert m["confusion_matrix"]["contradicted"]["supported"] == 1


def test_b1_naive_context_respects_budget_and_sanitizes() -> None:
    chunks = [
        EvidenceChunk(
            evidence_id="E001",
            repository="org/repo",
            commit_sha="abc123",
            file_path="a.py",
            start_line=1,
            end_line=1,
            content="TOKEN = 'AIzaSyFakeTestSecretKey1234567890abcdef'",
            evidence_type=EvidenceType.PYTHON_MODULE,
            permalink="https://github.com/org/repo/blob/abc123/a.py#L1-L1",
        ),
        EvidenceChunk(
            evidence_id="E002",
            repository="org/repo",
            commit_sha="abc123",
            file_path="b.py",
            start_line=1,
            end_line=1,
            content="x = " + ("y" * 600),
            evidence_type=EvidenceType.PYTHON_MODULE,
            permalink="https://github.com/org/repo/blob/abc123/b.py#L1-L1",
        ),
    ]
    inv = GlobalRepoInventory(
        repository="org/repo",
        repo_url="https://github.com/org/repo",
        default_branch="main",
        commit_sha="abc123",
        files_discovered=2,
        files_analysed=2,
        files_excluded=0,
        analysed_files=[
            FileInventoryEntry(
                file_path="a.py", category="source", line_count=1, size_bytes=50, parse_status="ast_ok"
            ),
            FileInventoryEntry(
                file_path="b.py", category="source", line_count=1, size_bytes=604, parse_status="ast_ok"
            ),
        ],
    )
    snap = IngestionSummary(
        repository_name="org/repo",
        repo_url="https://github.com/org/repo",
        commit_sha="abc123",
        default_branch="main",
        files_discovered=2,
        files_analysed=2,
        files_excluded=0,
        parse_failures_count=0,
        evidence_chunks_generated=2,
        network_requests_count=0,
        api_calls_count=0,
        redirects_count=0,
        processing_time_seconds=0.1,
        limits_applied=IngestionLimits(),
        inventory=inv,
        evidence_chunks=chunks,
    )
    ctx, included = _build_b1_naive_context(snap, max_chars=400)
    assert "AIzaSyFakeTestSecretKey1234567890abcdef" not in ctx
    assert "a.py" in included
    assert len(ctx) <= 450


def test_fetch_pinned_commit_sha_and_ensure_snapshot_validation(tmp_path) -> None:
    import io
    import json
    import zipfile
    import httpx
    import pytest
    from core.ingestion import IngestionError, IngestionLimits, fetch_github_repository
    from evaluation.run_benchmark import ensure_pinned_snapshot

    with pytest.raises(IngestionError):
        fetch_github_repository("https://github.com/org/repo", commit_sha="not-a-sha")

    pinned_sha = "4fbc6ff07215367ece731006855e732d1405992c"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("org-repo-4fbc6ff/app.py", "def ok():\n    return 1\n")
    zip_bytes = buf.getvalue()
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if str(request.url) == "https://api.github.com/repos/org/repo":
            return httpx.Response(200, json={"default_branch": "main", "private": False, "license": {"spdx_id": "MIT"}})
        if str(request.url) == f"https://api.github.com/repos/org/repo/commits/{pinned_sha}":
            return httpx.Response(200, json={"sha": pinned_sha})
        if str(request.url) == f"https://api.github.com/repos/org/repo/zipball/{pinned_sha}":
            return httpx.Response(200, content=zip_bytes)
        return httpx.Response(404)

    fetched = fetch_github_repository(
        "https://github.com/org/repo",
        limits=IngestionLimits(),
        transport=httpx.MockTransport(handler),
        commit_sha=pinned_sha,
    )
    assert fetched.commit_sha == pinned_sha
    assert any(u.endswith(f"/commits/{pinned_sha}") for u in seen_urls)
    assert any(u.endswith(f"/zipball/{pinned_sha}") for u in seen_urls)

    # Mismatched snapshot commit_sha must fail validation
    bad_snap = tmp_path / "bad_snap.json"
    inv = GlobalRepoInventory(
        repository="org/repo",
        repo_url="https://github.com/org/repo",
        default_branch="main",
        commit_sha="b" * 40,
        files_discovered=1,
        files_analysed=1,
        files_excluded=0,
        analysed_files=[
            FileInventoryEntry(file_path="app.py", category="source", line_count=1, size_bytes=10, parse_status="ast_ok")
        ],
    )
    snap_obj = IngestionSummary(
        repository_name="org/repo",
        repo_url="https://github.com/org/repo",
        commit_sha="b" * 40,
        default_branch="main",
        files_discovered=1,
        files_analysed=1,
        files_excluded=0,
        parse_failures_count=0,
        evidence_chunks_generated=0,
        network_requests_count=0,
        api_calls_count=0,
        redirects_count=0,
        processing_time_seconds=0.1,
        limits_applied=IngestionLimits(),
        inventory=inv,
        evidence_chunks=[],
    )
    bad_snap.write_text(snap_obj.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="expected pinned"):
        ensure_pinned_snapshot(
            {"repo_url": "https://github.com/org/repo", "commit_sha": pinned_sha, "snapshot_path": str(bad_snap)}
        )

