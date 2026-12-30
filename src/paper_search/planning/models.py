from datetime import date
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, Field, model_validator


class QueryLanguage(StrEnum):
    ZH = "zh"
    EN = "en"
    MIXED = "mixed"


class QueryPurpose(StrEnum):
    PRIMARY = "PRIMARY"
    TITLE = "TITLE"
    TRANSLATION = "TRANSLATION"
    TOPIC = "TOPIC"
    METHOD = "METHOD"
    DATASET = "DATASET"
    APPLICATION = "APPLICATION"
    LIMITATION = "LIMITATION"
    CITATION_SEED = "CITATION_SEED"


class QueryTaskType(StrEnum):
    KNOWN_PAPER = "KNOWN_PAPER"
    PAPER_SET = "PAPER_SET"
    SURVEY = "SURVEY"
    METADATA_FILTER = "METADATA_FILTER"


class QualitySystem(StrEnum):
    CAS = "CAS"
    JCR = "JCR"
    CCF = "CCF"
    CITESCORE = "CITESCORE"
    UNKNOWN = "UNKNOWN"


class CriterionKind(StrEnum):
    TOPIC = "TOPIC"
    METHOD = "METHOD"
    DATASET = "DATASET"
    MODALITY = "MODALITY"
    AUTHOR = "AUTHOR"
    VENUE = "VENUE"
    YEAR = "YEAR"
    CITATION_COUNT = "CITATION_COUNT"
    PUBLICATION_TYPE = "PUBLICATION_TYPE"
    QUALITY = "QUALITY"
    EXCLUSION = "EXCLUSION"


class QualityConstraint(BaseModel):
    system: QualitySystem
    level: str = Field(min_length=1)
    original_text: str = Field(min_length=1)
    required: bool = True


class VerificationCriterion(BaseModel):
    criterion_id: str = Field(pattern=r"^c\d+$")
    kind: CriterionKind
    value: str = Field(min_length=1)
    required: bool = True


class GeneratedQuery(BaseModel):
    query_id: str = Field(pattern=r"^q\d+$")
    text: str = Field(min_length=2)
    language: QueryLanguage
    purpose: QueryPurpose


class PlanningWarning(BaseModel):
    code: str = Field(min_length=1)
    detail: str = Field(min_length=1)
    original_text: str = Field(min_length=1)
    error_type: str | None = None
    http_status: int | None = Field(default=None, ge=100, le=599)
    attempt_number: int | None = Field(default=None, ge=1)
    model: str | None = None
    safe_error_code: str | None = None


class QueryAnalysisTrace(BaseModel):
    provider: str
    model: str
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    elapsed_ms: int = Field(ge=0)
    critic_applied: bool = False
    constraint_audit_applied: bool = True


class ParsedSearchIntent(BaseModel):
    title_hint: str | None = None
    original_query: str = Field(min_length=2)
    task_type: QueryTaskType = QueryTaskType.PAPER_SET
    semantic_query: str | None = None
    topics: tuple[str, ...] = ()
    methods: tuple[str, ...] = ()
    datasets: tuple[str, ...] = ()
    modalities: tuple[str, ...] = ()
    authors: tuple[str, ...] = ()
    venues: tuple[str, ...] = ()
    year_from: int | None = None
    year_to: int | None = None
    published_before: date | None = None
    citation_count_min: int | None = Field(default=None, ge=0)
    publication_types: tuple[str, ...] = ()
    exclusions: tuple[str, ...] = ()
    quality_constraints: tuple[QualityConstraint, ...] = ()
    verification_criteria: tuple[VerificationCriterion, ...] = ()
    generated_queries: tuple[GeneratedQuery, ...] = Field(min_length=1)
    warnings: tuple[PlanningWarning, ...] = ()
    analysis_trace: QueryAnalysisTrace | None = None

    @model_validator(mode="after")
    def require_original_q0(self) -> Self:
        primary = self.generated_queries[0]
        if primary.query_id != "q0" or primary.purpose is not QueryPurpose.PRIMARY:
            raise ValueError("generated_queries must start with PRIMARY q0")
        if primary.text != self.original_query:
            raise ValueError("PRIMARY q0 must preserve original_query")
        return self
