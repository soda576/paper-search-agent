from datetime import date
from enum import StrEnum

from pydantic import BaseModel, Field, HttpUrl, field_validator


class BenchmarkSplit(StrEnum):
    DEVELOPMENT = "development"
    HOLDOUT = "holdout"
    EXTERNAL_VALIDATION = "external_validation"
    EXTERNAL_TEST = "external_test"


class CaseLanguage(StrEnum):
    ZH = "zh"
    EN = "en"
    MIXED = "mixed"


class EvaluationRole(StrEnum):
    PIPELINE_SMOKE = "pipeline_smoke"
    DEVELOPMENT = "development"
    HOLDOUT = "holdout"
    EXTERNAL_TEST = "external_test"
    ORGANIZER_PUBLIC = "organizer_public"
    FROZEN_PUBLIC_TEST = "frozen_public_test"
    HISTORICALLY_EXPOSED_TEST = "historically_exposed_test"


class LabelVerifier(StrEnum):
    HUMAN = "human"
    ORGANIZER = "organizer"


class BenchmarkPaper(BaseModel):
    paper_id: str = Field(min_length=1)
    title: str | None = Field(default=None, min_length=1)
    source_url: HttpUrl
    verified_by: LabelVerifier


class BenchmarkCase(BaseModel):
    benchmark_version: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    split: BenchmarkSplit
    language: CaseLanguage
    query: str = Field(min_length=2)
    query_date: date | None = None
    relevant_papers: tuple[BenchmarkPaper, ...] = Field(min_length=1)

    @field_validator("query")
    @classmethod
    def reject_blank_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value.strip()


class PlanningExpectation(BaseModel):
    year_from: int | None = None
    year_to: int | None = None
    publication_types: tuple[str, ...] = ()
    exclusions: tuple[str, ...] = ()
    quality_systems: tuple[str, ...] = ()
    warning_codes: tuple[str, ...] = ()


class QueryPlanningCase(BaseModel):
    case_id: str = Field(min_length=1)
    query: str = Field(min_length=2)
    request_year_from: int | None = None
    request_year_to: int | None = None
    expectation: PlanningExpectation

    @field_validator("query")
    @classmethod
    def reject_blank_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value.strip()


class EvaluationCase(BaseModel):
    case_id: str
    query: str
    relevant_paper_ids: set[str]
    offline_predicted_paper_ids: list[str] = Field(default_factory=list)
    offline_sourced_paper_ids: set[str] = Field(default_factory=set)
    api_calls: int = 0
    elapsed_ms: int = 0
