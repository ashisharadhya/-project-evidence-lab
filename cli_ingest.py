"""Minimal CLI smoke-test entry point for Milestone 1 repository ingestion."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from core.evidence import extract_evidence
from core.ingestion import IngestionLimits, fetch_github_repository
from core.schemas import IngestionSummary


def _run_pytest_summary(project_root: Path) -> dict[str, object]:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    summary_line = ""
    for line in reversed(proc.stdout.splitlines()):
        if line.strip():
            summary_line = line.strip()
            break
    return {
        "exit_code": proc.returncode,
        "summary": summary_line,
        "command": "pytest -q",
    }


def run_ingestion_smoke_test(
    repo_url: str,
    out_path: Path,
    limits: IngestionLimits | None = None,
    include_tests: bool = False,
    commit_sha: str | None = None,
) -> IngestionSummary:
    """Ingest a public GitHub repository (optionally at a pinned commit SHA), extract evidence, and export JSON results."""
    active_limits = limits or IngestionLimits()
    fetched = fetch_github_repository(repo_url=repo_url, limits=active_limits, commit_sha=commit_sha)

    inventory, evidence_chunks = extract_evidence(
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

    test_results = _run_pytest_summary(Path(__file__).resolve().parent) if include_tests else None

    summary = IngestionSummary(
        snapshot_id=inventory.snapshot_id,
        evidence_index_id=inventory.evidence_index_id,
        repository_name=fetched.reference.full_name,
        repo_url=fetched.reference.canonical_url,
        commit_sha=fetched.commit_sha,
        default_branch=fetched.default_branch,
        license_spdx=fetched.license_spdx,
        files_discovered=inventory.files_discovered,
        files_analysed=inventory.files_analysed,
        files_excluded=inventory.files_excluded,
        parse_failures_count=len(inventory.parse_failures),
        evidence_chunks_generated=len(evidence_chunks),
        network_requests_count=len(fetched.network_requests),
        api_calls_count=fetched.api_calls_count,
        redirects_count=fetched.redirects_count,
        processing_time_seconds=fetched.processing_time_seconds,
        test_results=test_results,
        limits_applied=active_limits,
        network_requests=fetched.network_requests,
        inventory=inventory,
        evidence_chunks=evidence_chunks,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Project Evidence Lab — Milestone 1 GitHub Ingestion & AST Evidence Extractor"
    )
    parser.add_argument("repo_url", help="Public GitHub repository URL (https://github.com/owner/repo)")
    parser.add_argument(
        "--out",
        default="outputs/smoke_test_result.json",
        help="Output JSON file path (default: outputs/smoke_test_result.json)",
    )
    parser.add_argument(
        "--commit",
        default=None,
        help="Optional 40-char pinned commit SHA to ingest instead of default branch HEAD.",
    )
    parser.add_argument(
        "--with-tests",
        action="store_true",
        help="Run pytest and embed actual test results in the exported JSON.",
    )
    args = parser.parse_args()

    summary = run_ingestion_smoke_test(
        args.repo_url, Path(args.out), include_tests=args.with_tests, commit_sha=args.commit
    )
    print(
        json.dumps(
            {
                "repository_name": summary.repository_name,
                "commit_sha": summary.commit_sha,
                "default_branch": summary.default_branch,
                "license_spdx": summary.license_spdx,
                "files_discovered": summary.files_discovered,
                "files_analysed": summary.files_analysed,
                "files_excluded": summary.files_excluded,
                "parse_failures_count": summary.parse_failures_count,
                "evidence_chunks_generated": summary.evidence_chunks_generated,
                "network_requests_count": summary.network_requests_count,
                "api_calls_count": summary.api_calls_count,
                "redirects_count": summary.redirects_count,
                "processing_time_seconds": summary.processing_time_seconds,
                "output_file": str(args.out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
