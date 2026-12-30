import asyncio
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Protocol

from pydantic import BaseModel, Field

from paper_search.citations.models import (
    CitationExpansion,
    CitationExpansionStats,
    PaperRelation,
    RelationType,
)
from paper_search.literature.candidate_pool import CandidatePool
from paper_search.literature.identity import is_published_after_cutoff
from paper_search.literature.sources import LiteratureSourceError, SourcePaper
from paper_search.models import PaperCandidate
from paper_search.orchestration.budget import ApiCallLedger, BudgetExhausted


class RelatedPaper(BaseModel):
    paper: SourcePaper
    relation_type: RelationType


class CitationProvider(Protocol):
    name: str

    async def related(
        self,
        seed: PaperCandidate,
        *,
        limit: int,
        ledger: ApiCallLedger,
        relation_type: RelationType = RelationType.REFERENCES,
    ) -> Sequence[RelatedPaper]: ...


class CitationLimits(BaseModel):
    max_seeds: int = Field(default=10, ge=1, le=20)
    max_fan_out: int = Field(default=100, ge=1, le=200)
    max_cited_by_fan_out: int = Field(default=100, ge=1, le=200)
    max_api_calls: int = Field(default=20, ge=1, le=50)


class CitationExpander:
    def __init__(
        self,
        providers: Mapping[str, CitationProvider],
        *,
        limits: CitationLimits | None = None,
    ) -> None:
        self.providers = providers
        self.limits = limits or CitationLimits()

    async def expand(
        self,
        seeds: Sequence[PaperCandidate],
        candidates: Sequence[PaperCandidate],
        *,
        ledger: ApiCallLedger | None = None,
        relation_type: RelationType = RelationType.REFERENCES,
        published_before: date | None = None,
    ) -> CitationExpansion:
        pool = CandidatePool(list(candidates))
        initial_ids = {candidate.id for candidate in pool.items()}
        call_ledger = ledger or ApiCallLedger(self.limits.max_api_calls)
        initial_api_calls = call_ledger.used
        relations: list[PaperRelation] = []
        failures: list[str] = []
        fan_out = (
            self.limits.max_cited_by_fan_out
            if relation_type is RelationType.CITED_BY
            else self.limits.max_fan_out
        )
        returned_count = 0
        successful_seed_count = 0
        selected_seeds = seeds[: self.limits.max_seeds]
        providers = [self._provider_for(seed) for seed in selected_seeds]
        first_provider = providers[0] if providers else None
        per_seed = getattr(first_provider, "max_requests_per_seed", 0)

        async def fetch_related(
            seed: PaperCandidate, provider: CitationProvider
        ) -> Sequence[RelatedPaper]:
            if relation_type is RelationType.CITED_BY:
                return await provider.related(
                    seed, limit=fan_out, ledger=call_ledger, relation_type=relation_type
                )
            return await provider.related(seed, limit=fan_out, ledger=call_ledger)

        batch = None
        # Each seed can use its full retry allowance. Under a tight budget,
        # keep the priority of the sequential path.
        if (
            first_provider is not None
            and 1 < len(selected_seeds) <= 3
            and all(provider is first_provider for provider in providers)
            and per_seed > 0
            and len(selected_seeds) * per_seed <= call_ledger.max_calls - initial_api_calls
        ):
            batch = await asyncio.gather(
                *(fetch_related(seed, first_provider) for seed in selected_seeds),
                return_exceptions=True,
            )

        for index, (seed, provider) in enumerate(zip(selected_seeds, providers, strict=True)):
            if provider is None:
                failures.append(f"{seed.id}:CITATION_PROVIDER_UNAVAILABLE")
                continue
            try:
                related_papers = (
                    await fetch_related(seed, provider) if batch is None else batch[index]
                )
                if isinstance(related_papers, BaseException):
                    raise related_papers
            except BudgetExhausted:
                failures.append(f"{seed.id}:API_BUDGET_EXHAUSTED")
                break
            except LiteratureSourceError as error:
                failures.append(f"{seed.id}:{error.code}")
                if error.code == "API_BUDGET_EXHAUSTED":
                    break
                continue
            successful_seed_count += 1
            returned_count += min(len(related_papers), fan_out)
            for rank, related in enumerate(
                related_papers[:fan_out],
                start=1,
            ):
                if is_published_after_cutoff(
                    related.paper.year,
                    published_before,
                ):
                    continue
                candidate = pool.add(
                    related.paper,
                    query_id=f"citation:{seed.id}",
                    rank=rank,
                )
                relations.append(
                    PaperRelation(
                        seed_id=seed.id,
                        related_id=candidate.id,
                        relation_type=related.relation_type,
                        provider=provider.name,
                    )
                )

        merged = tuple(pool.items())
        added_candidate_ids = tuple(
            candidate.id
            for candidate in merged
            if candidate.id not in initial_ids
        )
        return CitationExpansion(
            candidates=merged,
            relations=tuple(relations),
            added_candidate_ids=added_candidate_ids,
            api_calls=call_ledger.used - initial_api_calls,
            failures=tuple(failures),
            stats=CitationExpansionStats(
                relation_type=relation_type,
                seed_count=len(selected_seeds),
                seed_ids=tuple(seed.id for seed in selected_seeds),
                successful_seed_count=successful_seed_count,
                requested_per_seed=fan_out,
                returned_count=returned_count,
                added_unique_count=len(added_candidate_ids),
                marginal_yield=(
                    len(added_candidate_ids) / returned_count
                    if returned_count
                    else 0.0
                ),
            ),
        )

    def _provider_for(self, seed: PaperCandidate) -> CitationProvider | None:
        for provenance in seed.provenance:
            if provider := self.providers.get(provenance.provider):
                return provider
        return self.providers.get("semantic_scholar")
