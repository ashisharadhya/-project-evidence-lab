"""Comprehensive deterministic unit tests for Milestone 1 ingestion and extraction."""

from __future__ import annotations

import io
import json
import stat
import zipfile

import httpx
import pytest

from core.evidence import build_github_permalink, extract_evidence
from core.ingestion import (
    APPROVED_ARCHIVE_HOSTS,
    ArchiveLimitError,
    IngestionLimits,
    IngestionNetworkError,
    InvalidGitHubURLError,
    RateLimitExceededError,
    RepositoryNotFoundError,
    UnsafeArchiveError,
    UnsafeHostError,
    extract_archive_files,
    fetch_github_repository,
    parse_github_repo_url,
    validate_outbound_url,
)
from core.schemas import EvidenceType

TEST_SHA = "a" * 40


def _build_zip_bytes(
    entries: list[tuple[str, bytes | str, int | None]],
    wrap_root: str = "owner-repo-aaaaaaa",
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_path, content, ext_attr in entries:
            full_name = f"{wrap_root}/{rel_path}" if wrap_root else rel_path
            info = zipfile.ZipInfo(full_name)
            info.filename = full_name
            info.orig_filename = full_name
            if ext_attr is not None:
                info.external_attr = ext_attr
            data = content.encode("utf-8") if isinstance(content, str) else content
            zf.writestr(info, data)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. URL validation & host/redirect security
# ---------------------------------------------------------------------------


def test_parse_valid_github_urls() -> None:
    ref1 = parse_github_repo_url("https://github.com/dbader/schedule")
    assert ref1.owner == "dbader"
    assert ref1.repo == "schedule"
    assert ref1.canonical_url == "https://github.com/dbader/schedule"

    ref2 = parse_github_repo_url("https://github.com/AyuShetty/Facial-Keygen.git/")
    assert ref2.full_name == "AyuShetty/Facial-Keygen"


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "http://github.com/owner/repo",
        "https://gitlab.com/owner/repo",
        "https://127.0.0.1/owner/repo",
        "https://user:pass@github.com/owner/repo",
        "https://github.com:8443/owner/repo",
        "https://github.com/owner",
        "https://github.com/owner/repo/tree/main",
        "https://github.com/owner/repo?tab=readme",
        "https://github.com/owner/..",
    ],
)
def test_parse_invalid_github_urls(bad_url: str) -> None:
    with pytest.raises(InvalidGitHubURLError):
        parse_github_repo_url(bad_url)


def test_validate_outbound_url_rejects_unsafe_hosts_and_schemes() -> None:
    assert validate_outbound_url("https://codeload.github.com/a/b/zip", APPROVED_ARCHIVE_HOSTS)
    with pytest.raises(UnsafeHostError):
        validate_outbound_url("http://api.github.com/repos/a/b", APPROVED_ARCHIVE_HOSTS)
    with pytest.raises(UnsafeHostError):
        validate_outbound_url("https://evil.example.com/payload.zip", APPROVED_ARCHIVE_HOSTS)
    with pytest.raises(UnsafeHostError):
        validate_outbound_url("https://169.254.169.254/latest/meta-data", APPROVED_ARCHIVE_HOSTS)


def test_redirect_to_disallowed_host_is_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/repos/owner/repo":
            return httpx.Response(200, json={"default_branch": "main", "private": False})
        if request.url.path == "/repos/owner/repo/commits/main":
            return httpx.Response(200, json={"sha": TEST_SHA})
        if request.url.path == f"/repos/owner/repo/zipball/{TEST_SHA}":
            return httpx.Response(302, headers={"location": "https://evil.attacker.example/zip"})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    with pytest.raises(UnsafeHostError):
        fetch_github_repository("https://github.com/owner/repo", transport=transport)


# ---------------------------------------------------------------------------
# 2. Archive size limits, unsafe ZIP paths, and exclusions
# ---------------------------------------------------------------------------


def test_compressed_archive_size_limit() -> None:
    zip_bytes = _build_zip_bytes([("app.py", "\n".join(f"v_{i} = {i}" for i in range(400)), None)])
    assert len(zip_bytes) > 1024
    limits = IngestionLimits(max_archive_bytes=1024)
    with pytest.raises(ArchiveLimitError):
        extract_archive_files(zip_bytes, limits)

    def oversized_stream_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/repos/owner/repo":
            return httpx.Response(200, json={"default_branch": "main", "private": False})
        if request.url.path == "/repos/owner/repo/commits/main":
            return httpx.Response(200, json={"sha": TEST_SHA})
        if request.url.path == f"/repos/owner/repo/zipball/{TEST_SHA}":
            return httpx.Response(200, content=zip_bytes, headers={"content-length": str(len(zip_bytes))})
        return httpx.Response(404)

    with pytest.raises(ArchiveLimitError):
        fetch_github_repository(
            "https://github.com/owner/repo",
            limits=limits,
            transport=httpx.MockTransport(oversized_stream_handler),
        )


def test_cumulative_uncompressed_limit_blocks_zip_bomb() -> None:
    # Small compressed payload expanding past max_uncompressed_bytes
    limits = IngestionLimits(max_archive_bytes=50_000, max_uncompressed_bytes=1024, max_file_bytes=2000)
    zip_bytes = _build_zip_bytes(
        [
            ("a.py", "a = 1\n" * 150, None),
            ("b.py", "b = 2\n" * 150, None),
        ]
    )
    with pytest.raises(ArchiveLimitError):
        extract_archive_files(zip_bytes, limits)


def test_individual_file_size_limit_marks_partial_coverage() -> None:
    limits = IngestionLimits(max_file_bytes=256)
    zip_bytes = _build_zip_bytes(
        [
            ("small.py", "def ok():\n    return 1\n", None),
            ("huge.py", "x = 'a'\n" * 100, None),
        ]
    )
    extracted = extract_archive_files(zip_bytes, limits)
    assert "small.py" in extracted.files
    assert "huge.py" not in extracted.files
    assert extracted.partial_coverage is True
    assert any(s.file_path == "huge.py" and s.reason == "file_size_limit" for s in extracted.skipped_files)


@pytest.mark.parametrize(
    "bad_member",
    [
        "../escape.py",
        "sub/../../escape.py",
        "/etc/passwd",
        "C:\\windows\\evil.py",
        "dir\\nested.py",
        "bad\x00name.py",
    ],
)
def test_unsafe_zip_paths_rejected(bad_member: str) -> None:
    zip_bytes = _build_zip_bytes([(bad_member, "print('bad')", None)], wrap_root="")
    with pytest.raises(UnsafeArchiveError):
        extract_archive_files(zip_bytes, IngestionLimits())


def test_symlink_member_is_skipped_not_followed() -> None:
    symlink_attr = (stat.S_IFLNK | 0o777) << 16
    zip_bytes = _build_zip_bytes(
        [
            ("app.py", "def hi():\n    return 'ok'\n", None),
            ("link.py", "/etc/passwd", symlink_attr),
        ]
    )
    extracted = extract_archive_files(zip_bytes, IngestionLimits())
    assert list(extracted.files.keys()) == ["app.py"]
    assert any(s.file_path == "link.py" and s.reason == "symlink_or_non_regular" for s in extracted.skipped_files)


def test_secret_binary_and_venv_exclusions() -> None:
    zip_bytes = _build_zip_bytes(
        [
            ("main.py", "def run():\n    return True\n", None),
            (".env", "GEMINI_API_KEY=secret", None),
            (".env.production", "TOKEN=secret", None),
            ("private.key", "-----BEGIN KEY-----", None),
            ("secrets.json", '{"api_key": "123"}', None),
            ("model.pt", b"\x80\x02weights", None),
            ("logo.png", b"\x89PNG\r\n\x1a\n", None),
            ("venv/lib/site.py", "ignored = 1", None),
            ("fake_text.py", b"def x():\n    pass\x00binary", None),
        ]
    )
    extracted = extract_archive_files(zip_bytes, IngestionLimits())
    assert list(extracted.files.keys()) == ["main.py"]
    reasons = {s.file_path: s.reason for s in extracted.skipped_files}
    assert reasons[".env"] == "secret_file"
    assert reasons[".env.production"] == "secret_file"
    assert reasons["private.key"] == "secret_file"
    assert reasons["secrets.json"] == "secret_file"
    assert reasons["model.pt"] == "large_model_weight"
    assert reasons["logo.png"] == "binary_extension"
    assert reasons["venv/lib/site.py"] == "excluded_directory"
    assert reasons["fake_text.py"] == "non_utf8_binary"


# ---------------------------------------------------------------------------
# 3. AST extraction, syntax-error fallback, determinism & line accuracy
# ---------------------------------------------------------------------------


def test_ast_extraction_imports_symbols_and_line_accuracy() -> None:
    app_code = "\n".join(
        [
            "import hashlib",
            "from math import sqrt as root",
            "",
            "DEFAULT_SALT = 'abc'",
            "",
            "def compute_hash(val: str) -> str:",
            "    return hashlib.sha256(val.encode()).hexdigest()",
            "",
            "class Metric:",
            "    def score(self, x: float) -> float:",
            "        return root(x)",
            "",
        ]
    )
    readme = "# Demo Project\n\nUses SHA-256 and math.\n\n## Setup\n\nRun pytest.\n"
    reqs = "pydantic>=2.7\n# comment\nhttpx==0.29.0\n"

    files = {"app.py": app_code, "README.md": readme, "requirements.txt": reqs}
    inventory, chunks = extract_evidence(
        repo_full_name="owner/demo",
        repo_url="https://github.com/owner/demo",
        default_branch="main",
        commit_sha=TEST_SHA,
        license_spdx="MIT",
        files=files,
        files_discovered=3,
        skipped_files=[],
    )

    assert inventory.files_analysed == 3
    assert inventory.runtime_dependencies == ["pydantic", "httpx"]
    assert inventory.dev_dependencies == []
    assert inventory.snapshot_id != ""
    app_entry = next(f for f in inventory.analysed_files if f.file_path == "app.py")
    assert app_entry.parse_status == "ast_ok"
    assert any(imp.module == "hashlib" for imp in app_entry.imports)
    assert any(imp.module == "math" and imp.name == "sqrt" and imp.alias == "root" for imp in app_entry.imports)
    assert {s.qualified_name for s in app_entry.symbols} == {"compute_hash", "Metric", "Metric.score"}

    # Verify exact line-range fidelity for every single extracted chunk
    for chunk in chunks:
        assert chunk.snapshot_id == inventory.snapshot_id
        source_lines = files[chunk.file_path].splitlines()
        expected_slice = "\n".join(source_lines[chunk.start_line - 1 : chunk.end_line])
        assert chunk.content == expected_slice
        assert chunk.permalink == build_github_permalink(
            "owner/demo", TEST_SHA, chunk.file_path, chunk.start_line, chunk.end_line
        )

    fn_chunk = next(c for c in chunks if c.evidence_type == EvidenceType.PYTHON_FUNCTION)
    assert fn_chunk.symbols == ["compute_hash"]
    assert fn_chunk.imports == ["hashlib"]


def test_dependency_roles_crlf_chunk_split_and_secret_redaction() -> None:
    from core.evidence import sanitize_text_for_model

    long_fn_lines = ["def big_fn():"] + [f"    x_{i} = {i}" for i in range(95)] + ["    return x_0"]
    crlf_py = "\r\n".join(long_fn_lines) + "\r\n"
    pyproject = '[project]\nname="x"\ndependencies=["httpx>=0.27"]\n[project.optional-dependencies]\ntimezone=["pytz"]\ndev=["pytest"]\n'
    req_dev = "pytest\nblack\n"

    inventory, chunks = extract_evidence(
        repo_full_name="owner/demo",
        repo_url="https://github.com/owner/demo",
        default_branch="main",
        commit_sha=TEST_SHA,
        license_spdx="MIT",
        files={"big.py": crlf_py, "pyproject.toml": pyproject, "requirements-dev.txt": req_dev},
        files_discovered=3,
        skipped_files=[],
    )
    assert inventory.runtime_dependencies == ["httpx"]
    assert inventory.optional_dependencies == ["pytz"]
    assert inventory.dev_dependencies == ["pytest", "black"]

    big_chunks = [c for c in chunks if c.file_path == "big.py"]
    assert len(big_chunks) == 2
    assert all((c.end_line - c.start_line + 1) <= 60 for c in big_chunks)
    assert big_chunks[0].content.startswith("def big_fn():")

    # Secret redaction at model-input boundary without exposing raw credential
    leaky = 'API_KEY = "AIzaSyDummySecretTokenValue1234567890"\nNEW_KEY = "AQ.DummySecretTokenValue1234567890abcdefghij"\nGITHUB = "ghp_1234567890abcdefghij1234567890"\n'
    sanitized, notices = sanitize_text_for_model(leaky, evidence_id="E001", file_path="config.py")
    assert "AIzaSyDummySecretTokenValue1234567890" not in sanitized
    assert "AQ.DummySecretTokenValue1234567890abcdefghij" not in sanitized
    assert "ghp_1234567890abcdefghij1234567890" not in sanitized
    assert "[REDACTED_SECRET:" in sanitized
    assert len(notices) >= 3


def test_syntax_error_triggers_safe_fallback() -> None:
    broken_py = "def broken(:\n    return 42\n"
    inventory, chunks = extract_evidence(
        repo_full_name="owner/demo",
        repo_url="https://github.com/owner/demo",
        default_branch="main",
        commit_sha=TEST_SHA,
        license_spdx=None,
        files={"broken.py": broken_py},
        files_discovered=1,
        skipped_files=[],
    )

    assert len(inventory.parse_failures) == 1
    assert inventory.parse_failures[0].file_path == "broken.py"
    assert inventory.parse_failures[0].error_type == "SyntaxError"
    assert inventory.analysed_files[0].parse_status == "ast_fallback"
    assert len(chunks) == 1
    assert chunks[0].evidence_type == EvidenceType.PYTHON_FALLBACK
    assert chunks[0].content == "def broken(:\n    return 42"


def test_evidence_ids_are_deterministic_regardless_of_dict_order() -> None:
    files_a = {"b.py": "def b():\n    return 2\n", "a.py": "def a():\n    return 1\n"}
    files_b = {"a.py": "def a():\n    return 1\n", "b.py": "def b():\n    return 2\n"}

    _, chunks_a = extract_evidence("o/r", "https://github.com/o/r", "main", TEST_SHA, None, files_a, 2, [])
    _, chunks_b = extract_evidence("o/r", "https://github.com/o/r", "main", TEST_SHA, None, files_b, 2, [])

    assert [(c.evidence_id, c.file_path, c.start_line, c.end_line, c.permalink) for c in chunks_a] == [
        (c.evidence_id, c.file_path, c.start_line, c.end_line, c.permalink) for c in chunks_b
    ]
    assert chunks_a[0].evidence_id == "E001"
    assert chunks_a[0].file_path == "a.py"


def test_permalink_generation_encodes_spaces() -> None:
    link = build_github_permalink("owner/repo", TEST_SHA, "docs/my guide.md", 3, 12)
    assert link == f"https://github.com/owner/repo/blob/{TEST_SHA}/docs/my%20guide.md#L3-L12"


# ---------------------------------------------------------------------------
# 4. Empty repository, partial coverage, and network failure handling
# ---------------------------------------------------------------------------


def test_empty_repository_handled_cleanly() -> None:
    empty_zip = _build_zip_bytes([], wrap_root="")
    extracted = extract_archive_files(empty_zip, IngestionLimits())
    assert extracted.files_discovered == 0
    assert extracted.files == {}
    assert any("no files" in msg.lower() for msg in extracted.limitations)

    inventory, chunks = extract_evidence(
        "o/empty",
        "https://github.com/o/empty",
        "main",
        TEST_SHA,
        None,
        extracted.files,
        extracted.files_discovered,
        extracted.skipped_files,
        extracted.partial_coverage,
        extracted.limitations,
    )
    assert inventory.files_analysed == 0
    assert chunks == []


def test_partial_coverage_prioritizes_readme_and_records_skipped() -> None:
    limits = IngestionLimits(max_files_analysed=2)
    zip_bytes = _build_zip_bytes(
        [
            ("README.md", "# Docs\n", None),
            ("z_extra.py", "def z():\n    pass\n", None),
            ("a_core.py", "def a():\n    pass\n", None),
            ("tests/test_a.py", "def test_a():\n    assert True\n", None),
        ]
    )
    extracted = extract_archive_files(zip_bytes, limits)
    assert extracted.partial_coverage is True
    assert set(extracted.files.keys()) == {"README.md", "a_core.py"}
    limit_skips = [s for s in extracted.skipped_files if s.reason == "file_count_limit"]
    assert {s.file_path for s in limit_skips} == {"z_extra.py", "tests/test_a.py"}


def test_network_404_rate_limit_retries_and_timeouts() -> None:
    # 404 Not Found
    t_404 = httpx.MockTransport(lambda req: httpx.Response(404))
    with pytest.raises(RepositoryNotFoundError):
        fetch_github_repository("https://github.com/owner/missing", transport=t_404)

    # 403 Rate limit exhausted
    t_rl = httpx.MockTransport(
        lambda req: httpx.Response(403, headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1700000000"})
    )
    with pytest.raises(RateLimitExceededError):
        fetch_github_repository("https://github.com/owner/repo", transport=t_rl)

    # Transient 503 then valid redirect -> codeload.github.com -> 200
    zip_bytes = _build_zip_bytes([("app.py", "def main():\n    return 1\n", None)])
    attempts = {"meta": 0}

    def retry_then_ok(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.github.com" and request.url.path == "/repos/owner/repo":
            attempts["meta"] += 1
            if attempts["meta"] == 1:
                return httpx.Response(503)
            return httpx.Response(200, json={"default_branch": "main", "private": False, "license": {"spdx_id": "MIT"}})
        if request.url.path == "/repos/owner/repo/commits/main":
            return httpx.Response(200, json={"sha": TEST_SHA})
        if request.url.path == f"/repos/owner/repo/zipball/{TEST_SHA}":
            return httpx.Response(302, headers={"location": f"https://codeload.github.com/owner/repo/zip/{TEST_SHA}"})
        if request.url.host == "codeload.github.com":
            return httpx.Response(200, content=zip_bytes)
        return httpx.Response(404)

    fetched = fetch_github_repository(
        "https://github.com/owner/repo",
        limits=IngestionLimits(max_retries=1),
        transport=httpx.MockTransport(retry_then_ok),
    )
    assert fetched.commit_sha == TEST_SHA
    assert fetched.license_spdx == "MIT"
    assert fetched.redirects_count == 1
    assert fetched.api_calls_count == 2  # metadata + commit SHA; zipball initial hop was a redirect
    assert "app.py" in fetched.archive.files

    # Persistent timeout raises IngestionNetworkError
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    with pytest.raises(IngestionNetworkError):
        fetch_github_repository(
            "https://github.com/owner/repo",
            limits=IngestionLimits(max_retries=0),
            transport=httpx.MockTransport(timeout_handler),
        )
