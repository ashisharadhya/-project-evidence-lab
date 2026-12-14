"""Pydantic schemas for repository ingestion and deterministic evidence extraction."""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class EvidenceType(str, Enum):
    """Classification of an extracted repository evidence unit."""

    PYTHON_MODULE = "python_module"
    PYTHON_CLASS = "python_class"
    PYTHON_FUNCTION = "python_function"
    PYTHON_METHOD = "python_method"
    PYTHON_FALLBACK = "python_fallback"
    DOCUMENTATION = "documentation"
    DEPENDENCY_MANIFEST = "dependency_manifest"
    TEST_CODE = "test_code"


class IngestionLimits(BaseModel):
    """Hard security and resource bounds for repository ingestion."""

    max_archive_bytes: int = Field(default=15 * 1024 * 1024, ge=1024)
    max_uncompressed_bytes: int = Field(default=30 * 1024 * 1024, ge=1024)
    max_files_analysed: int = Field(default=150, ge=1)
    max_file_bytes: int = Field(default=100 * 1024, ge=256)
    timeout_seconds: float = Field(default=15.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0)
    max_redirects: int = Field(default=5, ge=0)


class NetworkRequestRecord(BaseModel):
    """Audit record for every outbound HTTP request and redirect hop."""

    method: str
    url: str
    host: str
    status_code: int
    is_redirect: bool = False
    redirect_location: Optional[str] = None
    duration_ms: float = Field(ge=0.0)


class SkippedFileRecord(BaseModel):
    """Record of an archive entry excluded or skipped during ingestion."""

    file_path: str
    reason: str
    size_bytes: Optional[int] = None


class ImportRecord(BaseModel):
    """Structured import statement extracted via Python AST."""

    module: str
    name: Optional[str] = None
    alias: Optional[str] = None
    line: int = Field(ge=1)


class SymbolRecord(BaseModel):
    """Python symbol or documentation section metadata."""

    name: str
    qualified_name: str
    kind: Literal["class", "function", "method", "section"]
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)


class FileInventoryEntry(BaseModel):
    """Per-file summary included in the global repository inventory."""

    file_path: str
    category: Literal["source", "test", "documentation", "manifest", "other"]
    line_count: int = Field(ge=0)
    size_bytes: int = Field(ge=0)
    imports: list[ImportRecord] = Field(default_factory=list)
    symbols: list[SymbolRecord] = Field(default_factory=list)
    headings: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    parse_status: Literal["ast_ok", "ast_fallback", "text_ok"]
    parse_error: Optional[str] = None


class ParseFailureRecord(BaseModel):
    """Details of an AST parse failure where safe text fallback was applied."""

    file_path: str
    error_type: str
    message: str
    fallback_applied: bool = True


class EvidenceChunk(BaseModel):
    """Traceable, line-pinned source excerpt with immutable GitHub permalink."""

    evidence_id: str
    repository: str
    commit_sha: str
    file_path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    content: str
    evidence_type: EvidenceType
    symbols: list[str] = Field(default_factory=list)
    imports: list[str] = Field(default_factory=list)
    permalink: str
    is_test: bool = False


class GlobalRepoInventory(BaseModel):
    """Global repository manifest tracking coverage, exclusions, and symbols."""

    repository: str
    repo_url: str
    default_branch: str
    commit_sha: str
    license_spdx: Optional[str] = None
    files_discovered: int = Field(ge=0)
    files_analysed: int = Field(ge=0)
    files_excluded: int = Field(ge=0)
    partial_coverage: bool = False
    analysis_limitations: list[str] = Field(default_factory=list)
    analysed_files: list[FileInventoryEntry] = Field(default_factory=list)
    skipped_files: list[SkippedFileRecord] = Field(default_factory=list)
    parse_failures: list[ParseFailureRecord] = Field(default_factory=list)
    test_files: list[str] = Field(default_factory=list)
    dependency_manifests: list[str] = Field(default_factory=list)
    discovered_dependencies: list[str] = Field(default_factory=list)


class IngestionSummary(BaseModel):
    """Complete inspectable Milestone 1 output artifact."""

    repository_name: str
    repo_url: str
    commit_sha: str
    default_branch: str
    license_spdx: Optional[str] = None
    files_discovered: int = Field(ge=0)
    files_analysed: int = Field(ge=0)
    files_excluded: int = Field(ge=0)
    parse_failures_count: int = Field(ge=0)
    evidence_chunks_generated: int = Field(ge=0)
    network_requests_count: int = Field(ge=0)
    api_calls_count: int = Field(ge=0)
    redirects_count: int = Field(ge=0)
    processing_time_seconds: float = Field(ge=0.0)
    test_results: Optional[dict[str, object]] = None
    limits_applied: IngestionLimits
    network_requests: list[NetworkRequestRecord] = Field(default_factory=list)
    inventory: GlobalRepoInventory
    evidence_chunks: list[EvidenceChunk] = Field(default_factory=list)
