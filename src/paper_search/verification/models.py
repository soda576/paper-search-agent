from enum import StrEnum
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from paper_search.orchestration.enums import PoolType
from paper_search.planning.models import CriterionKind


class CriterionVerdict(StrEnum):
    SUPPORT = "SUPPORT"
    PARTIAL_SUPPORT = "PARTIAL_SUPPORT"
    UNKNOWN = "UNKNOWN"
    CONTRADICT = "CONTRADICT"


class RelevanceBand(StrEnum):
    HIGH = "HIGH"
    PARTIAL = "PARTIAL"
    PENDING_VERIFICATION = "PENDING_VERIFICATION"
    EXCLUDED = "EXCLUDED"


class CriterionJudgement(BaseModel):
    criterion_id: str = Field(min_length=1)
    kind: CriterionKind
    value: str = Field(min_length=1)
    verdict: CriterionVerdict
    reason: str = Field(min_length=1)
    evidence_level: Literal["METADATA", "ABSTRACT", "FULL_TEXT"]


class VerificationResult(BaseModel):
    candidate_id: UUID
    band: RelevanceBand
    score: float = Field(ge=0.0, le=1.0)
    judgements: tuple[CriterionJudgement, ...] = ()
    reasons: tuple[str, ...] = ()


class EvidenceLocation(StrEnum):
    TITLE = "TITLE"
    ABSTRACT = "ABSTRACT"
    METADATA = "METADATA"


class CriterionDecision(BaseModel):
    criterion_id: str = Field(pattern=r"^c\d+$")
    status: CriterionVerdict
    evidence_level: Literal["METADATA", "ABSTRACT"]
    evidence_text: str | None = Field(default=None, max_length=2_000)
    evidence_location: EvidenceLocation
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def supported_decision_requires_source_evidence(self):
        if (
            self.status
            in {CriterionVerdict.SUPPORT, CriterionVerdict.PARTIAL_SUPPORT}
            and not self.evidence_text
        ):
            raise ValueError("supported criterion decision requires evidence_text")
        return self


class PaperEvidenceDecision(BaseModel):
    paper_id: UUID
    criterion_decisions: tuple[CriterionDecision, ...]
    pool: PoolType
    joint_required_match: bool
    unresolved_reasons: tuple[str, ...] = ()


class JudgeTrace(BaseModel):
    mode: Literal["deterministic", "model_with_fallback"]
    candidate_count: int = Field(ge=0)
    batch_count: int = Field(ge=0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    elapsed_ms: int = Field(ge=0)
    fallback_count: int = Field(ge=0)
    fallback_reasons: tuple[str, ...] = ()
    provider: str | None = None
    model: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class JudgeOutcome(BaseModel):
    decisions: tuple[PaperEvidenceDecision, ...]
    related_pool: tuple[UUID, ...]
    review_pool: tuple[UUID, ...]
    rejected_pool: tuple[UUID, ...]
    trace: JudgeTrace
