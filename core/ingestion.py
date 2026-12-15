"""Secure, bounded GitHub repository ingestion via commit-pinned ZIP archives."""

from __future__ import annotations

import io
import os
import re
import stat
import time
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Optional
from urllib.parse import urljoin, urlparse

import httpx

from core.schemas import IngestionLimits, NetworkRequestRecord, SkippedFileRecord

APPROVED_API_HOSTS = frozenset({"api.github.com"})
APPROVED_ARCHIVE_HOSTS = frozenset(
    {"api.github.com", "github.com", "codeload.github.com", "objects.githubusercontent.com"}
)

_OWNER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_REPO_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_DRIVE_LETTER_RE = re.compile(r"^[A-Za-z]:")

EXCLUDED_DIRS = frozenset(
    {
        ".git",
        ".github_cache",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        "node_modules",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        "dist",
        "build",
        ".eggs",
        "site-packages",
    }
)

BINARY_AND_WEIGHT_EXTENSIONS = frozenset(
    {
        ".pt",
        ".pth",
        ".onnx",
        ".safetensors",
        ".bin",
        ".h5",
        ".hdf5",
        ".pkl",
        ".pickle",
        ".joblib",
        ".ckpt",
        ".tflite",
        ".pb",
        ".so",
        ".dylib",
        ".dll",
        ".exe",
        ".pyc",
        ".pyo",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".svg",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".mp4",
        ".mp3",
        ".wav",
        ".db",
        ".sqlite",
        ".sqlite3",
        ".woff",
        ".woff2",
        ".ttf",
        ".eot",
    }
)

SECRET_EXACT_FILENAMES = frozenset(
    {
        ".env",
        ".pypirc",
        ".npmrc",
        ".netrc",
        ".htpasswd",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
    }
)
SECRET_ALLOWED_ENV_TEMPLATES = frozenset({".env.example", ".env.sample", ".env.template"})
SECRET_EXTENSIONS = frozenset({".pem", ".key", ".p12", ".pfx", ".crt", ".jks", ".keystore"})
SECRET_PREFIXES = (".env.", "secrets.", "secret.", "credentials.", "credential.")

DOC_EXTENSIONS = frozenset({".md", ".rst"})
MANIFEST_EXACT_FILENAMES = frozenset(
    {"pyproject.toml", "setup.py", "setup.cfg", "pipfile", "environment.yml", "environment.yaml"}
)
_REQUIREMENTS_RE = re.compile(r"^requirements(?:[-_.][A-Za-z0-9._-]+)?\.txt$", re.IGNORECASE)
_TRANSIENT_STATUS_CODES = frozenset({502, 503, 504})


class IngestionError(Exception):
    """Base error for repository ingestion failures."""


class InvalidGitHubURLError(IngestionError):
    """Raised when the provided URL is not a valid public GitHub repository URL."""


class UnsafeHostError(IngestionError):
    """Raised when an outbound request or redirect targets a disallowed host or scheme."""


class RepositoryNotFoundError(IngestionError):
    """Raised when the repository or branch cannot be found (HTTP 404)."""


class RateLimitExceededError(IngestionError):
    """Raised when GitHub API rate limits prevent ingestion."""


class ArchiveLimitError(IngestionError):
    """Raised when compressed or uncompressed archive size limits are exceeded."""


class UnsafeArchiveError(IngestionError):
    """Raised when an archive contains path traversal or invalid archive structure."""


class IngestionNetworkError(IngestionError):
    """Raised when network retries are exhausted or HTTP calls fail."""


@dataclass(frozen=True)
class RepoReference:
    """Validated GitHub repository coordinates."""

    owner: str
    repo: str
    canonical_url: str

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.repo}"


@dataclass
class ExtractedArchive:
    """In-memory result of securely extracting a GitHub repository archive."""

    files: dict[str, str]
    skipped_files: list[SkippedFileRecord]
    files_discovered: int
    partial_coverage: bool
    limitations: list[str]


@dataclass
class FetchedRepository:
    """Metadata, audit log, and extracted contents from a live GitHub fetch."""

    reference: RepoReference
    default_branch: str
    commit_sha: str
    license_spdx: Optional[str]
    archive: ExtractedArchive
    network_requests: list[NetworkRequestRecord]
    api_calls_count: int
    redirects_count: int
    processing_time_seconds: float


def parse_github_repo_url(url: str) -> RepoReference:
    """Validate and normalize a public GitHub repository URL."""
    raw = url.strip()
    if not raw:
        raise InvalidGitHubURLError("Repository URL must not be empty.")

    parsed = urlparse(raw)
    if parsed.scheme.lower() != "https":
        raise InvalidGitHubURLError("Only HTTPS GitHub repository URLs are permitted.")
    if parsed.username or parsed.password:
        raise InvalidGitHubURLError("URLs containing embedded credentials are not permitted.")
    if parsed.port is not None:
        raise InvalidGitHubURLError("Custom ports are not permitted in repository URLs.")
    if (parsed.hostname or "").lower() != "github.com":
        raise InvalidGitHubURLError("Host must be github.com.")
    if parsed.query or parsed.fragment:
        raise InvalidGitHubURLError("Query strings and fragments are not permitted in repository URLs.")

    segments = [seg for seg in parsed.path.split("/") if seg]
    if len(segments) != 2:
        raise InvalidGitHubURLError(
            "URL must point directly to a repository root: https://github.com/<owner>/<repo>."
        )

    owner, repo = segments[0], segments[1]
    if repo.endswith(".git"):
        repo = repo[:-4]

    if not _OWNER_RE.match(owner):
        raise InvalidGitHubURLError(f"Invalid GitHub owner name: {owner!r}.")
    if not _REPO_RE.match(repo) or repo in {".", ".."}:
        raise InvalidGitHubURLError(f"Invalid GitHub repository name: {repo!r}.")

    canonical_url = f"https://github.com/{owner}/{repo}"
    return RepoReference(owner=owner, repo=repo, canonical_url=canonical_url)


def validate_outbound_url(url: str, allowed_hosts: frozenset[str]) -> str:
    """Ensure every outbound request or redirect stays strictly on approved HTTPS GitHub hosts."""
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https":
        raise UnsafeHostError(f"Blocked non-HTTPS outbound URL: {url}")
    if parsed.username or parsed.password:
        raise UnsafeHostError(f"Blocked outbound URL with credentials: {url}")
    if parsed.port is not None and parsed.port != 443:
        raise UnsafeHostError(f"Blocked outbound URL with non-standard port: {url}")

    host = (parsed.hostname or "").lower()
    if host not in allowed_hosts:
        raise UnsafeHostError(f"Blocked unapproved outbound host: {host!r}")
    return url


def _build_headers(host: str, github_token: Optional[str]) -> dict[str, str]:
    headers = {
        "User-Agent": "Project-Evidence-Lab/0.1",
        "Accept": "application/vnd.github+json",
    }
    # Only send GitHub bearer tokens to api.github.com, never to third-party/CDN redirect targets.
    if github_token and host == "api.github.com":
        headers["Authorization"] = f"Bearer {github_token}"
    return headers


def _execute_hop(
    client: httpx.Client,
    url: str,
    allowed_hosts: frozenset[str],
    github_token: Optional[str],
    max_retries: int,
    stream_limit_bytes: Optional[int] = None,
) -> tuple[int, dict[str, str], bytes, NetworkRequestRecord]:
    validate_outbound_url(url, allowed_hosts)
    host = (urlparse(url).hostname or "").lower()
    headers = _build_headers(host, github_token)

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        started = time.perf_counter()
        try:
            with client.stream("GET", url, headers=headers) as response:
                status_code = response.status_code
                if status_code in _TRANSIENT_STATUS_CODES and attempt < max_retries:
                    time.sleep(0.4 * (2**attempt))
                    continue

                is_redirect = 300 <= status_code < 400
                location = response.headers.get("location")
                body = b""

                if not is_redirect:
                    if stream_limit_bytes is not None:
                        content_len = response.headers.get("content-length")
                        if content_len and content_len.isdigit():
                            if int(content_len) > stream_limit_bytes:
                                raise ArchiveLimitError(
                                    f"Archive Content-Length ({int(content_len)} bytes) exceeds "
                                    f"limit ({stream_limit_bytes} bytes)."
                                )
                        buf = bytearray()
                        for chunk in response.iter_bytes(chunk_size=65536):
                            buf.extend(chunk)
                            if len(buf) > stream_limit_bytes:
                                raise ArchiveLimitError(
                                    f"Downloaded archive exceeds compressed limit of {stream_limit_bytes} bytes."
                                )
                        body = bytes(buf)
                    else:
                        body = response.read()

                duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
                record = NetworkRequestRecord(
                    method="GET",
                    url=url,
                    host=host,
                    status_code=status_code,
                    is_redirect=is_redirect,
                    redirect_location=location,
                    duration_ms=duration_ms,
                )
                return status_code, dict(response.headers), body, record
        except ArchiveLimitError:
            raise
        except httpx.RequestError as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(0.4 * (2**attempt))
                continue
            raise IngestionNetworkError(f"Network request failed for {url}: {exc}") from exc

    raise IngestionNetworkError(f"Failed to complete request to {url}: {last_exc}")


def _request_with_validated_redirects(
    client: httpx.Client,
    initial_url: str,
    allowed_hosts: frozenset[str],
    limits: IngestionLimits,
    github_token: Optional[str],
    audit_log: list[NetworkRequestRecord],
    stream_limit_bytes: Optional[int] = None,
) -> tuple[int, dict[str, str], bytes]:
    current_url = validate_outbound_url(initial_url, allowed_hosts)

    for _ in range(limits.max_redirects + 1):
        status_code, resp_headers, body, record = _execute_hop(
            client=client,
            url=current_url,
            allowed_hosts=allowed_hosts,
            github_token=github_token,
            max_retries=limits.max_retries,
            stream_limit_bytes=stream_limit_bytes,
        )
        audit_log.append(record)

        if 300 <= status_code < 400:
            location = resp_headers.get("location")
            if not location:
                raise IngestionNetworkError(f"Redirect ({status_code}) missing Location header at {current_url}.")
            next_url = urljoin(current_url, location)
            current_url = validate_outbound_url(next_url, allowed_hosts)
            continue

        return status_code, resp_headers, body

    raise IngestionNetworkError(f"Exceeded maximum redirect hops ({limits.max_redirects}) from {initial_url}.")


def _raise_for_http_status(status_code: int, resp_headers: dict[str, str], context: str) -> None:
    if 200 <= status_code < 300:
        return
    if status_code == 404:
        raise RepositoryNotFoundError(f"{context} not found or private (HTTP 404).")
    if status_code in {403, 429}:
        remaining = resp_headers.get("x-ratelimit-remaining")
        if remaining == "0" or status_code == 429:
            reset_epoch = resp_headers.get("x-ratelimit-reset", "unknown")
            raise RateLimitExceededError(
                f"GitHub rate limit exceeded while accessing {context} (HTTP {status_code}, reset={reset_epoch})."
            )
        raise IngestionError(f"Access forbidden while accessing {context} (HTTP {status_code}).")
    raise IngestionNetworkError(f"Unexpected HTTP {status_code} while accessing {context}.")


def _validate_raw_member_path(raw_name: str) -> None:
    if "\x00" in raw_name or "\\" in raw_name:
        raise UnsafeArchiveError(f"Unsafe archive path detected: {raw_name!r}")
    if raw_name.startswith("/") or _DRIVE_LETTER_RE.match(raw_name):
        raise UnsafeArchiveError(f"Absolute or drive-prefixed archive path rejected: {raw_name!r}")
    parts = PurePosixPath(raw_name).parts
    if ".." in parts:
        raise UnsafeArchiveError(f"Path traversal segment '..' rejected: {raw_name!r}")


def _is_symlink(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0o170000
    return stat.S_ISLNK(mode)


def _strip_github_root_prefix(paths: list[str]) -> Optional[str]:
    non_empty = [p for p in paths if p]
    if not non_empty:
        return None
    first_segments = {p.split("/", 1)[0] for p in non_empty if "/" in p}
    if len(first_segments) == 1 and all("/" in p for p in non_empty):
        return next(iter(first_segments))
    return None


def _classify_path_exclusion(rel_path: str) -> Optional[str]:
    parts = PurePosixPath(rel_path).parts
    if not parts:
        return "empty_path"

    for dir_part in parts[:-1]:
        if dir_part in EXCLUDED_DIRS:
            return "excluded_directory"

    filename = parts[-1]
    lower_name = filename.lower()
    suffix = PurePosixPath(filename).suffix.lower()

    if lower_name in SECRET_EXACT_FILENAMES:
        return "secret_file"
    if lower_name.startswith(SECRET_PREFIXES) and lower_name not in SECRET_ALLOWED_ENV_TEMPLATES:
        return "secret_file"
    if suffix in SECRET_EXTENSIONS:
        return "secret_file"

    if suffix in BINARY_AND_WEIGHT_EXTENSIONS:
        if suffix in {".pt", ".pth", ".onnx", ".safetensors", ".h5", ".hdf5", ".ckpt", ".tflite", ".pb"}:
            return "large_model_weight"
        return "binary_extension"

    if not _is_supported_target_file(rel_path):
        return "unsupported_file_type"

    return None


def _is_supported_target_file(rel_path: str) -> bool:
    filename = PurePosixPath(rel_path).name
    lower_name = filename.lower()
    suffix = PurePosixPath(filename).suffix.lower()

    if suffix == ".py":
        return True
    if suffix in DOC_EXTENSIONS or lower_name.startswith("readme"):
        return True
    if lower_name in MANIFEST_EXACT_FILENAMES or _REQUIREMENTS_RE.match(filename):
        return True
    return False


def is_test_file_path(rel_path: str) -> bool:
    """Identify Python test files by path or naming convention."""
    p = PurePosixPath(rel_path)
    lower_parts = [part.lower() for part in p.parts]
    name = p.name.lower()
    if p.suffix.lower() != ".py":
        return False
    if any(part in {"test", "tests"} for part in lower_parts[:-1]):
        return True
    return name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"


def _file_priority_key(rel_path: str) -> tuple[int, str]:
    lower_name = PurePosixPath(rel_path).name.lower()
    suffix = PurePosixPath(rel_path).suffix.lower()
    if lower_name.startswith("readme") or lower_name in MANIFEST_EXACT_FILENAMES or _REQUIREMENTS_RE.match(lower_name):
        return (0, rel_path)
    if suffix == ".py" and not is_test_file_path(rel_path):
        return (1, rel_path)
    if suffix == ".py":
        return (2, rel_path)
    return (3, rel_path)


def _read_zip_member_bounded(zf: zipfile.ZipFile, info: zipfile.ZipInfo, max_bytes: int) -> Optional[bytes]:
    with zf.open(info, "r") as handle:
        data = handle.read(max_bytes + 1)
    if len(data) > max_bytes:
        return None
    return data


def extract_archive_files(zip_bytes: bytes, limits: IngestionLimits) -> ExtractedArchive:
    """Validate and unpack allowed source, doc, and manifest files purely in memory."""
    if len(zip_bytes) > limits.max_archive_bytes:
        raise ArchiveLimitError(
            f"Archive size ({len(zip_bytes)} bytes) exceeds compressed limit ({limits.max_archive_bytes} bytes)."
        )

    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except zipfile.BadZipFile as exc:
        raise UnsafeArchiveError(f"Corrupt or invalid ZIP archive: {exc}") from exc

    skipped: list[SkippedFileRecord] = []
    limitations: list[str] = []
    partial_coverage = False

    with zf:
        raw_infos = zf.infolist()
        for info in raw_infos:
            _validate_raw_member_path(info.filename)
            orig_name = getattr(info, "orig_filename", None)
            if isinstance(orig_name, str):
                _validate_raw_member_path(orig_name)

        file_infos = [info for info in raw_infos if not info.is_dir()]
        if not file_infos:
            return ExtractedArchive(
                files={},
                skipped_files=[],
                files_discovered=0,
                partial_coverage=False,
                limitations=["Repository archive contains no files."],
            )

        prefix = _strip_github_root_prefix([info.filename for info in file_infos])
        candidates: list[tuple[str, zipfile.ZipInfo]] = []
        cumulative_uncompressed = 0

        for info in file_infos:
            rel_path = info.filename[len(prefix) + 1 :] if prefix else info.filename
            if not rel_path:
                continue
            _validate_raw_member_path(rel_path)

            if _is_symlink(info):
                skipped.append(
                    SkippedFileRecord(file_path=rel_path, reason="symlink_or_non_regular", size_bytes=info.file_size)
                )
                continue

            exclusion_reason = _classify_path_exclusion(rel_path)
            if exclusion_reason is not None:
                skipped.append(
                    SkippedFileRecord(file_path=rel_path, reason=exclusion_reason, size_bytes=info.file_size)
                )
                continue

            if info.file_size > limits.max_file_bytes:
                partial_coverage = True
                skipped.append(
                    SkippedFileRecord(file_path=rel_path, reason="file_size_limit", size_bytes=info.file_size)
                )
                continue

            cumulative_uncompressed += info.file_size
            if cumulative_uncompressed > limits.max_uncompressed_bytes:
                raise ArchiveLimitError(
                    f"Cumulative uncompressed size exceeds limit ({limits.max_uncompressed_bytes} bytes)."
                )

            candidates.append((rel_path, info))

        candidates.sort(key=lambda item: _file_priority_key(item[0]))

        accepted_files: dict[str, str] = {}
        actual_uncompressed_total = 0

        for rel_path, info in candidates:
            if len(accepted_files) >= limits.max_files_analysed:
                partial_coverage = True
                skipped.append(
                    SkippedFileRecord(file_path=rel_path, reason="file_count_limit", size_bytes=info.file_size)
                )
                continue

            raw_bytes = _read_zip_member_bounded(zf, info, limits.max_file_bytes)
            if raw_bytes is None:
                partial_coverage = True
                skipped.append(
                    SkippedFileRecord(file_path=rel_path, reason="file_size_limit", size_bytes=info.file_size)
                )
                continue

            actual_uncompressed_total += len(raw_bytes)
            if actual_uncompressed_total > limits.max_uncompressed_bytes:
                raise ArchiveLimitError(
                    f"Actual decompressed bytes exceed limit ({limits.max_uncompressed_bytes} bytes)."
                )

            if b"\x00" in raw_bytes:
                skipped.append(
                    SkippedFileRecord(file_path=rel_path, reason="non_utf8_binary", size_bytes=len(raw_bytes))
                )
                continue

            try:
                text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                skipped.append(
                    SkippedFileRecord(file_path=rel_path, reason="non_utf8_binary", size_bytes=len(raw_bytes))
                )
                continue

            accepted_files[rel_path] = text

    if partial_coverage:
        limitations.append(
            f"Partial repository coverage: limits enforced (max_files={limits.max_files_analysed}, "
            f"max_file_bytes={limits.max_file_bytes})."
        )
    if not accepted_files:
        limitations.append("No supported Python, documentation, or dependency manifest files were extracted.")

    ordered_files = dict(sorted(accepted_files.items(), key=lambda kv: kv[0]))
    skipped.sort(key=lambda s: s.file_path)

    return ExtractedArchive(
        files=ordered_files,
        skipped_files=skipped,
        files_discovered=len(file_infos),
        partial_coverage=partial_coverage,
        limitations=limitations,
    )


def fetch_github_repository(
    repo_url: str,
    limits: Optional[IngestionLimits] = None,
    github_token: Optional[str] = None,
    transport: Optional[httpx.BaseTransport] = None,
    commit_sha: Optional[str] = None,
) -> FetchedRepository:
    """Resolve a public GitHub repository's default branch + commit SHA (or validate a pinned SHA) and ingest its archive."""
    started = time.perf_counter()
    active_limits = limits or IngestionLimits()
    token = github_token if github_token is not None else os.environ.get("GITHUB_TOKEN")
    ref = parse_github_repo_url(repo_url)

    audit_log: list[NetworkRequestRecord] = []

    with httpx.Client(
        timeout=active_limits.timeout_seconds,
        follow_redirects=False,
        transport=transport,
    ) as client:
        # 1. Repository metadata
        meta_url = f"https://api.github.com/repos/{ref.owner}/{ref.repo}"
        status, headers, body = _request_with_validated_redirects(
            client, meta_url, APPROVED_API_HOSTS, active_limits, token, audit_log
        )
        _raise_for_http_status(status, headers, f"repository {ref.full_name}")
        import json

        meta_json = json.loads(body.decode("utf-8"))
        if meta_json.get("private"):
            raise RepositoryNotFoundError(f"Repository {ref.full_name} is private.")

        default_branch = str(meta_json.get("default_branch") or "main")
        license_info = meta_json.get("license") or {}
        license_spdx = license_info.get("spdx_id") if isinstance(license_info, dict) else None

        # 2. Resolve exact commit SHA for the default branch (or verify caller-pinned commit SHA)
        target_ref = default_branch
        if commit_sha is not None:
            cleaned_sha = commit_sha.strip()
            if not re.match(r"^[0-9a-fA-F]{40}$", cleaned_sha):
                raise IngestionError(f"Pinned commit_sha must be a 40-char hex SHA; got {commit_sha!r}")
            target_ref = cleaned_sha
        commit_url = f"https://api.github.com/repos/{ref.owner}/{ref.repo}/commits/{target_ref}"
        c_status, c_headers, c_body = _request_with_validated_redirects(
            client, commit_url, APPROVED_API_HOSTS, active_limits, token, audit_log
        )
        _raise_for_http_status(c_status, c_headers, f"branch {default_branch} of {ref.full_name}")
        commit_json = json.loads(c_body.decode("utf-8"))
        commit_sha = str(commit_json.get("sha") or "")
        if not re.match(r"^[0-9a-fA-F]{40}$", commit_sha):
            raise IngestionError(f"Invalid commit SHA resolved from GitHub API: {commit_sha!r}")

        # 3. Download commit-pinned ZIP archive (following validated GitHub redirects)
        zip_url = f"https://api.github.com/repos/{ref.owner}/{ref.repo}/zipball/{commit_sha}"
        z_status, z_headers, zip_bytes = _request_with_validated_redirects(
            client,
            zip_url,
            APPROVED_ARCHIVE_HOSTS,
            active_limits,
            token,
            audit_log,
            stream_limit_bytes=active_limits.max_archive_bytes,
        )
        _raise_for_http_status(z_status, z_headers, f"archive for {ref.full_name}@{commit_sha[:7]}")

    archive = extract_archive_files(zip_bytes, active_limits)
    redirects_count = sum(1 for req in audit_log if req.is_redirect)
    api_calls_count = sum(1 for req in audit_log if req.host == "api.github.com" and not req.is_redirect)
    elapsed = round(time.perf_counter() - started, 3)

    return FetchedRepository(
        reference=ref,
        default_branch=default_branch,
        commit_sha=commit_sha,
        license_spdx=license_spdx,
        archive=archive,
        network_requests=audit_log,
        api_calls_count=api_calls_count,
        redirects_count=redirects_count,
        processing_time_seconds=elapsed,
    )
