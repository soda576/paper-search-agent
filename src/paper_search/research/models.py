"""Full-text research types: documents, evidence, answers, comparison, plans and jobs.
"""

import json
from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, model_validator

from paper_search.models import PaperCandidate

MAX_TOPIC_PAPERS = 50


def utcnow() -> datetime:
    return datetime.now(UTC)


class SourceKind(StrEnum):
    ABSTRACT = "ABSTRACT"
    TEXT_CHUNK = "TEXT_CHUNK"
    PAGE_IMAGE = "PAGE_IMAGE"


class DocumentStatus(StrEnum):
    UPLOADED = "UPLOADED"
    PARSING = "PARSING"
    INDEXING = "INDEXING"
    READY = "READY"
    NEEDS_VISION = "NEEDS_VISION"
    FAILED = "FAILED"
    ARCHIVED = "ARCHIVED"


class IndexStatus(StrEnum):
    STAGING = "STAGING"
    READY = "READY"
    FAILED = "FAILED"


class ParseQuality(StrEnum):
    TEXT = "TEXT"
    EMPTY = "EMPTY"
    LOW_TEXT = "LOW_TEXT"
    ERROR = "ERROR"


class JobKind(StrEnum):
    DIALOG = "DIALOG"
    IMPORT = "IMPORT"
    INGEST = "INGEST"
    QA = "QA"
    COMPARE = "COMPARE"
    PLAN = "PLAN"
    RESEARCH = "RESEARCH"
    CHECK_REPORT = "CHECK_REPORT"


class JobState(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    PARTIAL = "PARTIAL"
    WAITING_INPUT = "WAITING_INPUT"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    INTERRUPTED = "INTERRUPTED"


TERMINAL_JOB_STATES = frozenset(
    {
        JobState.COMPLETED,
        JobState.PARTIAL,
        JobState.WAITING_INPUT,
        JobState.FAILED,
        JobState.CANCELLED,
        JobState.BUDGET_EXHAUSTED,
        JobState.INTERRUPTED,
    }
)


class EventKind(StrEnum):
    STARTED = "STARTED"
    PLAN_UPDATED = "PLAN_UPDATED"
    DECISION_INPUT = "DECISION_INPUT"
    MODEL_ATTEMPT = "MODEL_ATTEMPT"
    TOOL_STARTED = "TOOL_STARTED"
    TOOL_COMPLETED = "TOOL_COMPLETED"
    TOOL_FAILED = "TOOL_FAILED"
    EVIDENCE_ADDED = "EVIDENCE_ADDED"
    GAP_FOUND = "GAP_FOUND"
    FINISHED = "FINISHED"


class ComparisonField(StrEnum):
    RESEARCH_QUESTION = "RESEARCH_QUESTION"
    METHOD = "METHOD"
    DATASET = "DATASET"
    EXPERIMENT_SETUP = "EXPERIMENT_SETUP"
    RESULT = "RESULT"
    AUTHOR_LIMITATION = "AUTHOR_LIMITATION"


COMPARISON_FIELDS = tuple(ComparisonField)


class CellStatus(StrEnum):
    SUPPORTED = "SUPPORTED"
    NOT_REPORTED = "NOT_REPORTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    NOT_COMPARABLE = "NOT_COMPARABLE"


class ClaimKind(StrEnum):
    PAPER_FACT = "PAPER_FACT"
    AUTHOR_LIMITATION = "AUTHOR_LIMITATION"
    SYSTEM_INFERENCE = "SYSTEM_INFERENCE"


class AnswerBasis(StrEnum):
    FULL_TEXT = "FULL_TEXT"
    PAGE_IMAGE = "PAGE_IMAGE"
    MIXED = "MIXED"


class PlanTaskState(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    ANSWERED = "ANSWERED"
    PARTIAL = "PARTIAL"
    BLOCKED = "BLOCKED"


class RetrievalStatus(StrEnum):
    EVIDENCE_FOUND = "EVIDENCE_FOUND"
    NO_HITS = "NO_HITS"
    INDEX_NOT_READY = "INDEX_NOT_READY"
    PROVIDER_FAILED = "PROVIDER_FAILED"


class ResearchAction(StrEnum):
    SEARCH_PAPERS = "SEARCH_PAPERS"
    EXPAND_REFERENCES = "EXPAND_REFERENCES"
    IMPORT_DOCUMENT = "IMPORT_DOCUMENT"
    RETRIEVE_PASSAGES = "RETRIEVE_PASSAGES"
    ANSWER_QUESTION = "ANSWER_QUESTION"
    COMPARE_PAPERS = "COMPARE_PAPERS"
    SAVE_NOTE = "SAVE_NOTE"
    WRITE_REPORT = "WRITE_REPORT"
    STOP = "STOP"


class DocumentScope(BaseModel):
    """A fixed (document, index) pair pinned when a job is created."""

    document_id: UUID
    index_id: UUID

    def to_json(self) -> str:
        return json.dumps([{"document_id": str(self.document_id), "index_id": str(self.index_id)}])


class DocumentRead(BaseModel):
    id: UUID
    paper_id: UUID
    version_hash: str
    original_name: str
    page_count: int | None = None
    status: DocumentStatus
    active_index_id: UUID | None = None
    error_code: str | None = None
    # Local storage location. Never serialised to API responses so that absolute
    # disk paths are not exposed to the browser.
    file_path: str | None = Field(default=None, exclude=True)
    created_at: datetime = Field(default_factory=utcnow)


class PageText(BaseModel):
    page: int
    raw_text: str
    normalized_text: str
    parse_quality: ParseQuality


class DocumentIndex(BaseModel):
    id: UUID
    document_id: UUID
    parser_version: str
    embedding_fingerprint: str
    embedding_dimension: int = Field(ge=0)
    status: IndexStatus
    chunk_count: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=utcnow)


class TextChunk(BaseModel):
    id: str
    index_id: UUID
    page: int = Field(ge=1)
    ordinal: int = Field(ge=0)
    text: str
    span_start: int = Field(ge=0)
    span_end: int = Field(gt=0)
    section: str | None = None


class ResearchPaper(BaseModel):
    id: UUID
    candidate: PaperCandidate
    aliases: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)


class Citation(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    paper_id: UUID
    document_id: UUID
    index_id: UUID
    source_kind: SourceKind = SourceKind.TEXT_CHUNK
    page: int = Field(ge=1)
    chunk_id: str | None = None
    quoted_span: str | None = None
    span_start: int | None = None
    span_end: int | None = None
    figure_label: str | None = None


class RetrievedPassage(BaseModel):
    requirement_ids: list[str] = Field(default_factory=list)
    chunk: TextChunk
    paper_id: UUID
    document_id: UUID
    keyword_rank: int | None = None
    vector_rank: int | None = None
    vector_score: float | None = None
    fusion_score: float
    rerank_score: float | None = None


class RetrievalResult(BaseModel):
    candidates: list[dict] = Field(default_factory=list)
    query: str
    passages: list[RetrievedPassage] = Field(default_factory=list)
    scope: list[DocumentScope] = Field(default_factory=list)
    status: RetrievalStatus
    error_code: str | None = None


class Claim(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    text: str
    citation_ids: list[UUID] = Field(default_factory=list)
    kind: ClaimKind = ClaimKind.PAPER_FACT


class AnswerFailure(BaseModel):
    category: Literal["NO_EVIDENCE", "MODEL", "RETRIEVAL", "CANCELLED", "BUDGET"]
    code: str
    detail: str = ""


class EvidenceAnswer(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    status: Literal["ANSWERED", "PARTIAL", "INSUFFICIENT_EVIDENCE"] = "INSUFFICIENT_EVIDENCE"
    claims: list[Claim] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    completion: dict = Field(default_factory=dict)
    basis: AnswerBasis = AnswerBasis.FULL_TEXT
    job_id: UUID | None = None
    question_id: UUID | None = None
    attempt_id: str | None = None
    attempt_ids: list[str] = Field(default_factory=list)
    failure: AnswerFailure | None = None


class ConversationRead(BaseModel):
    id: UUID
    topic_id: UUID | None = None
    scope: list[DocumentScope] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)

    def scope_json(self) -> str:
        return json.dumps([item.model_dump(mode="json") for item in self.scope])


class MessageRead(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    conversation_id: UUID
    role: Literal["user", "assistant"]
    question: str | None = None
    answer: EvidenceAnswer | None = None
    created_at: datetime = Field(default_factory=utcnow)


class ComparisonCell(BaseModel):
    field: ComparisonField
    paper_id: UUID
    value: str | None = None
    status: CellStatus
    claims: list[Claim] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)


class ExperimentSetting(BaseModel):
    dataset: str | None = None
    split: str | None = None
    metric: str | None = None
    unit: str | None = None
    baseline: str | None = None
    model: str | None = None
    hardware: str | None = None
    training_budget: str | None = None


class ComparisonRead(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    topic_id: UUID | None = None
    task_id: UUID | None = None
    scope: list[DocumentScope] = Field(default_factory=list)
    cells: list[ComparisonCell] = Field(default_factory=list)
    relationship_claims: list[Claim] = Field(default_factory=list)
    relationship_citations: list[Citation] = Field(default_factory=list)
    comparability_notes: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    completion: dict = Field(default_factory=dict)
    experiment_settings: dict[UUID, ExperimentSetting] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)


class AnswerRequirement(BaseModel):
    id: str = Field(min_length=1, max_length=80)
    description: str = Field(min_length=1, max_length=1000)
    paper_ids: list[UUID] = Field(default_factory=list, max_length=MAX_TOPIC_PAPERS)
    search_query: str = Field(default="", max_length=1000)


class PlanTask(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    question: str
    purpose: str = ""
    report_section: str | None = Field(default=None, max_length=80)
    retrieval_hint: str = Field(default="", max_length=320)
    required_fields: list[ComparisonField] = Field(default_factory=list)
    required_facts: list[Literal["SAMPLE_COUNT"]] = Field(default_factory=list)
    answer_requirements: list[AnswerRequirement] = Field(default_factory=list, max_length=8)
    answer_constraints: list[str] = Field(default_factory=list, max_length=8)
    selected: bool = True
    state: PlanTaskState = PlanTaskState.PENDING


    @model_validator(mode="after")
    def unique_requirements(self):
        if len({r.id for r in self.answer_requirements}) != len(self.answer_requirements):
            raise ValueError("Duplicate requirement id")
        return self

    def validate_requirement_scope(self, paper_ids):
        allowed = set(paper_ids)
        if any(set(r.paper_ids) - allowed for r in self.answer_requirements):
            raise ValueError("Requirement paper_id outside selected papers")


class ResearchPlan(BaseModel):
    tasks: list[PlanTask] = Field(default_factory=list)
    revision: int = Field(default=1, ge=1)


class TopicRead(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    title: str
    goal: str = ""
    paper_ids: list[UUID] = Field(default_factory=list)
    scope: list[DocumentScope] = Field(default_factory=list)
    plan: ResearchPlan | None = None
    # Plan revisions start at 1 per the contract, even before a plan is saved,
    # so the first client save sends revision 1.
    plan_revision: int = Field(default=1, ge=1)
    latest_job_state: JobState | None = None
    dialog_versions: int = 0
    dialog_title: str | None = None
    report_id: UUID | None = None
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)

    def scope_json(self) -> str:
        return json.dumps([item.model_dump(mode="json") for item in self.scope])


class ResearchDecision(BaseModel):
    """A typed next action. `args` is validated per action before dispatch."""

    action: ResearchAction
    task_id: UUID | None = None
    args: dict = Field(default_factory=dict)
    reason: str = ""


class ModelUsage(BaseModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    estimated: bool = False


class ResearchBudget(BaseModel):
    max_actions: int = Field(default=12, ge=1, le=200)
    max_model_calls: int = Field(default=30, ge=1, le=500)
    max_http_requests: int = Field(default=40, ge=1, le=2000)
    max_model_tokens: int = Field(default=120_000, ge=1, le=10_000_000)
    max_elapsed_ms: int = Field(default=600_000, ge=1_000, le=7_200_000)
    max_corrections: int = Field(default=2, ge=0, le=10)


class BudgetUsage(BaseModel):
    actions: int = Field(default=0, ge=0)
    model_calls: int = Field(default=0, ge=0)
    http_requests: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    elapsed_ms: int = Field(default=0, ge=0)
    corrections: int = Field(default=0, ge=0)
    output_recoveries: int = Field(default=0, ge=0)
    token_usage_estimated: bool = False
    api_calls: int = Field(default=0, ge=0)
    held_actions: int = Field(default=0, ge=0)
    held_model_calls: int = Field(default=0, ge=0)
    held_http_requests: int = Field(default=0, ge=0)
    held_input_tokens: int = Field(default=0, ge=0)
    held_output_tokens: int = Field(default=0, ge=0)


class ManuscriptComment(BaseModel):
    start: int = Field(ge=0)
    quote: str = Field(min_length=1, max_length=4000)
    text: str = Field(min_length=1, max_length=4000)
    resolved: bool = False


class Manuscript(BaseModel):
    revision: int = Field(ge=0)
    tex: str = Field(min_length=1, max_length=1_000_000)
    comments: list[ManuscriptComment] = Field(default_factory=list, max_length=300)
    updated_at: datetime | None = None


class NoteRead(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    topic_id: UUID
    text: str
    citations: list[Citation] = Field(default_factory=list)
    origin: Literal["USER", "AGENT"] = "USER"
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


class ReportSection(BaseModel):
    title: str
    claim_ids: list[UUID]


class ReportPaperCoverage(BaseModel):
    paper_id: UUID
    title: str
    full_text_ready: bool
    citation_count: int


class ReportRead(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    topic_id: UUID
    job_id: UUID | None = None
    scope: list[DocumentScope] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    sections: list[ReportSection] = Field(default_factory=list)
    paper_coverage: list[ReportPaperCoverage] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    markdown: str = ""
    created_at: datetime = Field(default_factory=utcnow)


class ToolObservation(BaseModel):
    """A bounded, faithful summary of one tool result.

    Kept deliberately small: the decision model needs to see what the tool
    actually returned, not an ever-growing transcript.
    """

    seq: int = Field(ge=0)
    task_id: UUID | None = None
    action: str
    status: str
    reason: str = ""
    message: str = ""
    # For RETRIEVE_PASSAGES: the passages themselves, truncated.
    passages: list[str] = Field(default_factory=list)
    # For SEARCH_PAPERS / EXPAND_REFERENCES: candidate papers with stable ids.
    candidates: list[dict] = Field(default_factory=list)
    # For ANSWER_QUESTION / COMPARE_PAPERS: what was produced.
    answer_summary: str = ""
    citation_count: int = Field(default=0, ge=0)
    missing_evidence: list[str] = Field(default_factory=list)
    # For COMPARE_PAPERS: the verified comparison content. Without it the
    # decision model saw only a status and could not tell a supported cell
    # from an empty table.
    comparison: dict = Field(default_factory=dict)


class ResearchState(BaseModel):
    topic_id: UUID
    job_id: UUID
    goal: str = ""
    candidate_paper_ids: list[UUID] = Field(default_factory=list)
    selected_paper_ids: list[UUID] = Field(default_factory=list)
    document_ids: list[UUID] = Field(default_factory=list)
    scope: list[DocumentScope] = Field(default_factory=list)
    plan: ResearchPlan = Field(default_factory=ResearchPlan)
    evidence_ids: list[UUID] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    previous_action_signatures: list[str] = Field(default_factory=list)
    budget: ResearchBudget = Field(default_factory=ResearchBudget)
    usage: BudgetUsage = Field(default_factory=BudgetUsage)
    notes: list[NoteRead] = Field(default_factory=list)
    comparison_ids: list[UUID] = Field(default_factory=list)
    answer_ids: list[UUID] = Field(default_factory=list)
    report_id: UUID | None = None
    stop_reason: str | None = None
    corrections_used: int = Field(default=0, ge=0)
    # Bounded record of what the last few tool calls actually returned, so the
    # next decision is made from real observations rather than counts alone.
    recent_observations: list[ToolObservation] = Field(default_factory=list)
    # paper_id -> human-readable title, so the model can name candidates.
    paper_titles: dict[str, str] = Field(default_factory=dict)
    # paper_id -> whether that paper currently has searchable full text.
    paper_fulltext: dict[str, bool] = Field(default_factory=dict)
    comparison_coverage: dict[str, list[str]] = Field(default_factory=dict)
    answer_coverage: dict[str, list[str]] = Field(default_factory=dict)
    retrieval_coverage: dict[str, list[str]] = Field(default_factory=dict)
    task_passage_ids: dict[str, list[str]] = Field(default_factory=dict)
    task_requirement_passage_ids: dict[str, dict[str, list[str]]] = Field(default_factory=dict)
    task_missing_evidence: dict[str, list[str]] = Field(default_factory=dict)
    task_answer_attempts: dict[str, int] = Field(default_factory=dict)
    task_action_counts: dict[str, int] = Field(default_factory=dict)
    task_turn_order: list[str] = Field(default_factory=list)
    task_completion_reviews: dict[str, dict] = Field(default_factory=dict)


class ToolOutcome(BaseModel):
    status: Literal["OK", "PARTIAL", "NO_EVIDENCE", "WAITING_DOCUMENT", "FAILED", "SKIPPED"]
    data: dict = Field(default_factory=dict)
    evidence_ids: list[UUID] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    usage: BudgetUsage = Field(default_factory=BudgetUsage)
    message: str = ""
    # Distinguishes "capability absent" from "ran and found nothing".
    error_code: str | None = None


class ResearchRunRead(BaseModel):
    job_id: UUID
    topic_id: UUID | None = None
    state: JobState
    plan: ResearchPlan = Field(default_factory=ResearchPlan)
    answer_ids: list[UUID] = Field(default_factory=list)
    comparison_ids: list[UUID] = Field(default_factory=list)
    report_id: UUID | None = None
    missing_evidence: list[str] = Field(default_factory=list)
    stop_reason: str | None = None
    usage: BudgetUsage = Field(default_factory=BudgetUsage)


class ResearchJobRead(BaseModel):
    id: UUID
    kind: JobKind
    state: JobState
    result_id: UUID | None = None
    error_code: str | None = None
    stop_reason: str | None = None
    usage: BudgetUsage = Field(default_factory=BudgetUsage)
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


class ResearchEvent(BaseModel):
    job_id: UUID
    seq: int = Field(ge=0)
    kind: EventKind
    payload: dict = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)


class ResearchCapabilities(BaseModel):
    text_rag_available: bool
    embedding_configured: bool
    chat_configured: bool
    fts5_available: bool
    vision_available: bool = False
    unavailable_reasons: list[str] = Field(default_factory=list)


class EmbeddingBatch(BaseModel):
    vectors: list[list[float]]
    model: str
    dimension: int = Field(ge=1)
    usage: ModelUsage = Field(default_factory=ModelUsage)


class ModelResult(BaseModel):
    output: BaseModel
    usage: ModelUsage


class PaperDocumentState(BaseModel):
    """Full-text readiness shown next to a paper in list views."""

    paper_id: UUID
    status: Literal[
        "NEED_IMPORT", "UPLOADING", "PARSING", "INDEXING", "READY", "NEEDS_VISION", "FAILED"
    ]
    document_id: UUID | None = None
    page_count: int | None = None
    error_code: str | None = None
