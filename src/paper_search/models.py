from datetime import date, datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from paper_search.planning.models import ParsedSearchIntent
from paper_search.verification.models import CriterionJudgement, RelevanceBand


class SearchStatus(StrEnum):
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class SearchMode(StrEnum):
    FAST = "FAST"
    DEEP = "DEEP"


class SearchJobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class SearchStageStatus(StrEnum):
    WAITING = "waiting"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class EvidenceLevel(StrEnum):
    METADATA = "METADATA"
    ABSTRACT = "ABSTRACT"


class CreateSearch(BaseModel):
    query: str = Field(min_length=2, max_length=1_000)
    top_k: int = Field(default=10, ge=1, le=250)
    year_from: int | None = None
    year_to: int | None = None
    published_before: date | None = None
    reference_date: date | None = None
    use_model_selector: bool = False
    use_crawler: bool = False
    use_supervisor: bool = False
    competition_mode: bool = False


class PaperProvenance(BaseModel):
    provider: str
    provider_work_id: str
    source_url: str
    query_id: str
    provider_rank: int
    retrieved_at: datetime


class PaperCandidate(BaseModel):
    id: UUID
    doi: str | None
    title: str
    authors: tuple[str, ...]
    year: int | None
    venue: str | None
    abstract: str | None
    source_url: str
    arxiv_id: str | None = None
    pmid: str | None = None
    openalex_id: str | None = None
    landing_url: str | None = None
    license: str | None = None
    evidence_level: EvidenceLevel
    citation_count: int | None = Field(default=None, ge=0)
    provenance: list[PaperProvenance] = Field(default_factory=list)
    ranking_score: float | None = None
    relevance_band: RelevanceBand | None = None
    criterion_judgements: list[CriterionJudgement] = Field(default_factory=list)
    match_reasons: tuple[str, ...] = ()


class SearchRead(BaseModel):
    id: UUID
    query: str
    top_k: int
    status: SearchStatus
    provider_summary: dict[str, dict[str, object]]
    intent: ParsedSearchIntent | None = None
    error: dict[str, object] | None = None
    execution_trace: dict[str, object] | None = None
    adaptive_summary: "AdaptiveTraceSummary | None" = None
    metrics: "SearchMetrics | None" = None
    created_at: datetime


class SearchHistoryRead(BaseModel):
    id: UUID
    query: str
    status: SearchStatus
    result_count: int = Field(ge=0)
    created_at: datetime


class SearchResults(BaseModel):
    search_id: UUID
    items: list[PaperCandidate]
    additional_items: list[PaperCandidate] = Field(default_factory=list)


class SearchStageRead(BaseModel):
    key: str
    label: str
    status: SearchStageStatus = SearchStageStatus.WAITING
    summary: str = "等待执行"
    elapsed_ms: int | None = Field(default=None, ge=0)


class SearchJobRead(BaseModel):
    id: UUID
    status: SearchJobStatus
    current_stage: str | None = None
    stages: list[SearchStageRead]
    search_id: UUID | None = None
    error_code: str | None = None
    created_at: datetime
    updated_at: datetime


class SummaryStatus(StrEnum):
    COMPLETED = "COMPLETED"
    ABSTRACT_UNAVAILABLE = "ABSTRACT_UNAVAILABLE"
    FAILED = "FAILED"


class SummaryRequest(BaseModel):
    paper_ids: list[UUID] = Field(min_length=1, max_length=50)


class PaperSummaryRead(BaseModel):
    paper_id: UUID
    summary: str | None = None
    basis: str = "ABSTRACT"
    status: SummaryStatus
    cached: bool = False
    error_code: str | None = None


class SummaryBatchRead(BaseModel):
    search_id: UUID
    items: list[PaperSummaryRead]
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    provider_calls: int = Field(default=0, ge=0)


class LibraryFolderCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class LibraryFolderUpdate(LibraryFolderCreate):
    pass


class LibraryFolderRead(BaseModel):
    id: int
    name: str
    is_default: bool
    paper_count: int = Field(ge=0)


class LibraryPaperCreate(BaseModel):
    search_id: UUID
    paper_id: UUID
    folder_id: int | None = None


class LibraryPaperMove(BaseModel):
    folder_id: int


class LibraryPaperRead(BaseModel):
    paper: PaperCandidate
    folder_id: int
    summary: str | None = None
    summary_basis: str | None = None
    added_at: datetime


class SearchMetrics(BaseModel):
    mode: SearchMode
    api_calls: int = Field(ge=0)
    model_tokens: int = Field(ge=0)
    retrieval_elapsed_ms: int = Field(ge=0)
    total_elapsed_ms: int = Field(ge=0)
    result_count: int = Field(ge=0)
    source_count: int = Field(ge=0)
    partial_failure_count: int = Field(ge=0)


class AdaptiveTraceSummary(BaseModel):
    schema_version: int = 1
    stage: str
    enabled_roles: tuple[str, ...] = ()
    action_count: int = Field(ge=0)
    pool_counts: dict[str, int] = Field(default_factory=dict)
    graph_node_count: int = Field(ge=0)
    graph_edge_count: int = Field(ge=0)
    failure_count: int = Field(ge=0)


class SystemCapabilities(BaseModel):
    providers: tuple[str, ...]
    deep_search_available: bool
    model_selector_available: bool
    supervisor_available: bool
    default_mode: SearchMode = SearchMode.FAST
    default_top_k: int = Field(default=10, ge=1, le=250)
    max_top_k: int = Field(default=250, ge=1, le=250)


class RuntimeConfigUpdate(BaseModel):
    selector_provider: str | None = Field(default=None, max_length=40)
    selector_base_url: str | None = Field(default=None, max_length=500)
    selector_api_key: str | None = Field(default=None, max_length=500)
    selector_model: str | None = Field(default=None, max_length=120)
    openalex_api_key: str | None = Field(default=None, max_length=500)
    semantic_scholar_api_key: str | None = Field(default=None, max_length=500)
    ncbi_api_key: str | None = Field(default=None, max_length=500)
    ncbi_email: str | None = Field(default=None, max_length=320)
    serper_api_key: str | None = Field(default=None, max_length=500)

    @field_validator("*")
    @classmethod
    def reject_multiline_values(cls, value):
        if isinstance(value, str) and ("\n" in value or "\r" in value):
            raise ValueError("Configuration values must be single-line")
        return value


class ModelProviderRead(BaseModel):
    id: str
    label: str
    description: str
    base_url: str
    models: list[str]
    requires_api_key: bool = True
    local: bool = False
    glyph: str
    color: str


class RuntimeConfigRead(BaseModel):
    model_provider_configured: bool
    openalex_configured: bool
    semantic_scholar_configured: bool
    ncbi_configured: bool
    ncbi_email_configured: bool
    serper_configured: bool
    restart_required: bool = False
    selector_provider: str | None = None
    selector_base_url: str | None = None
    selector_model: str | None = None
    providers: list[ModelProviderRead] = Field(default_factory=list)


class ConnectionTestRequest(BaseModel):
    base_url: str | None = Field(default=None, max_length=500)
    api_key: str | None = Field(default=None, max_length=500)
    model: str | None = Field(default=None, max_length=120)

    @field_validator("*")
    @classmethod
    def reject_multiline_values(cls, value):
        if isinstance(value, str) and ("\n" in value or "\r" in value):
            raise ValueError("Configuration values must be single-line")
        return value


class ConnectionTestRead(BaseModel):
    ok: bool
    latency_ms: int | None = Field(default=None, ge=0)
    model: str | None = None
    error_code: str | None = None
    detail: str | None = None
