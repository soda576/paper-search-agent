from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, Field

from paper_search.models import PaperCandidate


class RelationType(StrEnum):
    REFERENCES = "REFERENCES"
    CITED_BY = "CITED_BY"


class PaperRelation(BaseModel):
    seed_id: UUID
    related_id: UUID
    relation_type: RelationType
    provider: str


class CitationExpansionStats(BaseModel):
    relation_type: RelationType
    seed_count: int = Field(ge=0)
    seed_ids: tuple[UUID, ...] = ()
    successful_seed_count: int = Field(ge=0)
    requested_per_seed: int = Field(ge=1)
    returned_count: int = Field(ge=0)
    added_unique_count: int = Field(ge=0)
    marginal_yield: float = Field(ge=0, le=1)


class CitationExpansion(BaseModel):
    candidates: tuple[PaperCandidate, ...]
    relations: tuple[PaperRelation, ...]
    added_candidate_ids: tuple[UUID, ...]
    api_calls: int
    failures: tuple[str, ...] = ()
    stats: CitationExpansionStats
