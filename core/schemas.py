"""Pydantic schemas for repository ingestion and deterministic evidence extraction."""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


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
    runtime_dependencies: list[str] = Field(default_factory=list)
    optional_dependencies: list[str] = Field(default_factory=list)
    dev_dependencies: list[str] = Field(default_factory=list)
    parse_status: Literal["ast_ok", "ast_fallback", "text_ok"]
    parse_error: Optional[str] = None


class ParseFailureRecord(BaseModel):
    """Details of an AST parse failure where safe text fallback was applied."""

    file_path: str
    error_type: str
    message: str
    fallback_applied: bool = True


class RedactionNotice(BaseModel):
    """Record of secret redaction applied at the model-input or export boundary."""

    evidence_id: str
    file_path: str
    pattern_name: str
    redaction_count: int = Field(ge=1)


class EvidenceChunk(BaseModel):
    """Traceable, line-pinned source excerpt with immutable GitHub permalink."""

    evidence_id: str
    snapshot_id: str = ""
    evidence_index_id: str = ""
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

    snapshot_id: str = ""
    evidence_index_id: str = ""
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
    runtime_dependencies: list[str] = Field(default_factory=list)
    optional_dependencies: list[str] = Field(default_factory=list)
    dev_dependencies: list[str] = Field(default_factory=list)


class IngestionSummary(BaseModel):
    """Complete inspectable Milestone 1 output artifact."""

    snapshot_id: str = ""
    evidence_index_id: str = ""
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


# ---------------------------------------------------------------------------
# Milestone 2 schemas: retrieval, LLM config, auditing, validation, assessment
# ---------------------------------------------------------------------------


class ClaimClassification(str, Enum):
    """Semantic audit judgment for a submitted technical claim."""

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class LLMConfig(BaseModel):
    """Configurable model and budget settings for Gemini inference."""

    model_id: str = "gemini-3.5-flash-lite"
    thinking_level: Optional[Literal["low", "medium", "high", "xhigh"]] = "medium"
    timeout_seconds: float = Field(default=45.0, gt=0.0)
    max_output_tokens: int = Field(default=16384, ge=256)
    max_retries: int = Field(default=2, ge=0)
    max_model_calls: int = Field(default=25, ge=1)
    input_context_char_budget: int = Field(default=24000, ge=1000)
    prompt_version: str = "m2-v1.0"


class RetrievalConfig(BaseModel):
    """Configurable parameters for hybrid lexical + AST evidence retrieval."""

    top_k: int = Field(default=5, ge=1, le=20)
    min_score_threshold: float = Field(default=0.04, ge=0.0)
    max_context_chars: int = Field(default=12000, ge=100)


class LLMCallMetrics(BaseModel):
    """Telemetry for a single model call attempt (live or mocked)."""

    call_id: str
    stage: str
    attempt_number: int = Field(default=1, ge=1)
    status: Literal[
        "succeeded",
        "failed_schema",
        "failed_timeout",
        "failed_rate_limit",
        "failed_error",
    ] = "succeeded"
    error_detail: Optional[str] = None
    model_id: str
    thinking_level: Optional[str] = None
    is_mock: bool = False
    latency_ms: float = Field(ge=0.0)
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    thought_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    estimated_paid_usd: Optional[float] = None


class RetrievedEvidenceItem(BaseModel):
    """Single retrieved and sanitized evidence chunk with ranking breakdown."""

    evidence_id: str
    snapshot_id: str
    evidence_index_id: str = ""
    repository: str
    commit_sha: str
    file_path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    excerpt: str
    raw_score: float = Field(ge=0.0)
    lexical_score: float = Field(ge=0.0)
    ast_boost_score: float = Field(ge=0.0)
    symbols: list[str] = Field(default_factory=list)
    imports: list[str] = Field(default_factory=list)
    evidence_type: EvidenceType
    permalink: str
    is_test: bool = False
    redactions: list[RedactionNotice] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    """Hybrid retrieval output for a claim or query."""

    claim_id: str
    query: str
    snapshot_id: str
    evidence_index_id: str = ""
    repository: str
    commit_sha: str
    sub_queries: list[str] = Field(default_factory=list)
    match_strength: Literal["strong", "moderate", "weak", "none"]
    items: list[RetrievedEvidenceItem] = Field(default_factory=list)
    context_budget_used_chars: int = Field(ge=0)
    truncated_by_budget: bool = False
    coverage_limitations: list[str] = Field(default_factory=list)


class ValidatedCitation(BaseModel):
    """Deterministically verified citation built strictly from trusted snapshot metadata."""

    evidence_id: str
    snapshot_id: str
    evidence_index_id: str = ""
    file_path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    permalink: str
    evidence_type: EvidenceType
    excerpt: str


class RawClaimAuditOutput(BaseModel):
    """Strict schema enforced on LLM claim-auditing output."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str
    classification: ClaimClassification
    referenced_evidence_ids: list[str] = Field(default_factory=list)
    explanation: str
    missing_evidence: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    human_review_recommended: bool = False
    human_review_reason: Optional[str] = None


class ValidatedClaimAuditResult(BaseModel):
    """Claim-audit outcome after deterministic citation and boundary validation."""

    claim_id: str
    original_claim: str
    status: Literal["validated", "validation_failed", "execution_error"]
    classification: Optional[ClaimClassification] = None
    raw_model_classification: Optional[ClaimClassification] = None
    referenced_evidence_ids: list[str] = Field(default_factory=list)
    citations: list[ValidatedCitation] = Field(default_factory=list)
    explanation: str = ""
    missing_evidence: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    human_review_recommended: bool = False
    human_review_reason: Optional[str] = None
    validation_errors: list[str] = Field(default_factory=list)
    correction_attempted: bool = False
    execution_error: Optional[str] = None
    is_mock: bool = False


class RubricCriterion(BaseModel):
    """Criterion for one level (0-4) of a question-specific provisional rubric."""

    model_config = ConfigDict(extra="forbid")

    score: int = Field(ge=0, le=4)
    description: str


class RawTechnicalQuestion(BaseModel):
    """Strict schema for a generated repository-grounded technical question."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    related_claim_id: str
    relevant_evidence_ids: list[str] = Field(min_length=1)
    technical_question: str
    assessment_objective: str
    expected_answer_criteria: list[str] = Field(min_length=1)
    common_misconceptions: list[str] = Field(default_factory=list)
    provisional_rubric: list[RubricCriterion] = Field(min_length=3, max_length=5)


class RawQuestionBatchOutput(BaseModel):
    """Strict schema for initial assessment question generation (max 3)."""

    model_config = ConfigDict(extra="forbid")

    questions: list[RawTechnicalQuestion] = Field(min_length=1, max_length=3)


class TechnicalQuestion(BaseModel):
    """Validated technical assessment question with frozen rubric and trusted citations."""

    question_id: str
    is_follow_up: bool = False
    parent_question_id: Optional[str] = None
    related_claim_id: str
    relevant_evidence_ids: list[str] = Field(default_factory=list)
    citations: list[ValidatedCitation] = Field(default_factory=list)
    technical_question: str
    assessment_objective: str
    expected_answer_criteria: list[str] = Field(default_factory=list)
    common_misconceptions: list[str] = Field(default_factory=list)
    provisional_rubric: list[RubricCriterion] = Field(default_factory=list)


class RawAnswerEvaluationOutput(BaseModel):
    """Strict schema enforced on LLM answer-evaluation output."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    correct_concepts_demonstrated: list[str] = Field(default_factory=list)
    missing_or_incorrect_concepts: list[str] = Field(default_factory=list)
    reasoning_feedback: str
    provisional_score: int = Field(ge=0, le=4)
    recommended_learning_intervention: str
    follow_up_justified: bool = False
    follow_up_focus: Optional[str] = None
    referenced_evidence_ids: list[str] = Field(default_factory=list)


class AnswerEvaluationResult(BaseModel):
    """Validated rubric-based evaluation for a student answer."""

    question_id: str
    status: Literal["evaluated", "validation_failed", "execution_error"]
    correct_concepts_demonstrated: list[str] = Field(default_factory=list)
    missing_or_incorrect_concepts: list[str] = Field(default_factory=list)
    reasoning_feedback: str = ""
    provisional_score: Optional[int] = Field(default=None, ge=0, le=4)
    recommended_learning_intervention: str = ""
    follow_up_justified: bool = False
    follow_up_focus: Optional[str] = None
    referenced_evidence_ids: list[str] = Field(default_factory=list)
    citations: list[ValidatedCitation] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)
    execution_error: Optional[str] = None
    is_mock: bool = False


class ReassessmentRecord(BaseModel):
    """Optional single-gap reassessment outcome."""

    question_id: str
    prior_score: Optional[int] = None
    revised_student_answer: str
    evaluation: AnswerEvaluationResult


class Milestone2Report(BaseModel):
    """Sanitized, inspectable Milestone 2 end-to-end CLI report."""

    report_version: str = "m2-v1.1"
    generated_at_utc: str
    execution_mode: Literal["live_gemini", "mock_offline"]
    repository: str
    commit_sha: str
    snapshot_id: str
    evidence_index_id: str = ""
    llm_config: LLMConfig
    sdk_version: str
    dependency_versions: dict[str, str] = Field(default_factory=dict)
    retrieval_config: RetrievalConfig
    inventory_summary: dict[str, object]
    redaction_notices: list[RedactionNotice] = Field(default_factory=list)
    retrievals: list[RetrievalResult] = Field(default_factory=list)
    claim_audits: list[ValidatedClaimAuditResult] = Field(default_factory=list)
    questions: list[TechnicalQuestion] = Field(default_factory=list)
    answer_evaluations: list[AnswerEvaluationResult] = Field(default_factory=list)
    follow_up_questions: list[TechnicalQuestion] = Field(default_factory=list)
    reassessment: Optional[ReassessmentRecord] = None
    call_metrics: list[LLMCallMetrics] = Field(default_factory=list)
    total_latency_ms: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_thought_tokens: int = 0
    estimated_paid_usd: float = 0.0
