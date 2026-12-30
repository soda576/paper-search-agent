import asyncio

import pytest

from paper_search.citations.expander import (
    CitationExpander,
    CitationLimits,
    RelatedPaper,
)
from paper_search.citations.models import RelationType
from paper_search.literature.sources import LiteratureSourceError
from tests.literature.test_candidate_pool import paper
from tests.ranking.test_pre_ranker import candidate

pytestmark = pytest.mark.asyncio


class FixedCitationProvider:
    name = "semantic_scholar"

    def __init__(self, related_papers=None) -> None:
        self.related_papers = related_papers or []
        self.calls = 0
        self.limits = []
        self.relation_types = []

    async def related(
        self,
        seed,
        *,
        limit,
        ledger,
        relation_type=RelationType.REFERENCES,
    ):
        await ledger.reserve()
        self.calls += 1
        self.limits.append(limit)
        self.relation_types.append(relation_type)
        return self.related_papers


async def test_expander_adds_one_hop_relations_and_deduplicates_candidates() -> None:
    seed = candidate(providers=("semantic_scholar",))
    existing = candidate(
        candidate_id="00000000-0000-0000-0000-000000000002",
        title="Existing related paper",
    ).model_copy(update={"doi": "10.1000/existing"})
    provider = FixedCitationProvider(
        [
            RelatedPaper(
                paper=paper(
                    provider="semantic_scholar",
                    provider_work_id="existing",
                    doi=existing.doi,
                    title=existing.title,
                ),
                relation_type=RelationType.REFERENCES,
            ),
            RelatedPaper(
                paper=paper(
                    provider="semantic_scholar",
                    provider_work_id="new",
                    doi="10.1000/new-related",
                    title="New related paper",
                ),
                relation_type=RelationType.CITED_BY,
            ),
        ]
    )

    expansion = await CitationExpander(
        {"semantic_scholar": provider}
    ).expand([seed], [seed, existing])

    assert expansion.api_calls == 1
    assert len(expansion.candidates) == 3
    assert len(expansion.added_candidate_ids) == 1
    assert [relation.relation_type for relation in expansion.relations] == [
        RelationType.REFERENCES,
        RelationType.CITED_BY,
    ]
    assert expansion.stats.returned_count == 2
    assert expansion.stats.added_unique_count == 1
    assert expansion.stats.marginal_yield == 0.5


async def test_expander_caps_seeds_fan_out_and_api_calls() -> None:
    seeds = [
        candidate(
            candidate_id=f"00000000-0000-0000-0000-{index:012d}",
            providers=("semantic_scholar",),
        )
        for index in range(1, 8)
    ]
    provider = FixedCitationProvider(
        [
            RelatedPaper(
                paper=paper(
                    provider="semantic_scholar",
                    provider_work_id=f"related-{index}",
                    doi=f"10.1000/related-{index}",
                ),
                relation_type=RelationType.REFERENCES,
            )
            for index in range(15)
        ]
    )
    expander = CitationExpander(
        {"semantic_scholar": provider},
        limits=CitationLimits(max_seeds=2, max_fan_out=3, max_api_calls=2),
    )

    expansion = await expander.expand(seeds, seeds)

    assert provider.calls == 2
    assert provider.limits == [3, 3]
    assert expansion.api_calls == 2
    assert len(expansion.relations) == 6


async def test_independent_seed_requests_overlap_and_merge_in_seed_order() -> None:
    seeds = [
        candidate(candidate_id=f"00000000-0000-0000-0000-{index:012d}")
        for index in range(1, 4)
    ]
    later_seeds_started = asyncio.Event()

    class OverlappingProvider(FixedCitationProvider):
        max_requests_per_seed = 2

        async def related(self, seed, *, limit, ledger):
            await ledger.reserve()
            self.calls += 1
            if self.calls == len(seeds):
                later_seeds_started.set()
            if seed is seeds[0]:
                await later_seeds_started.wait()
            return [RelatedPaper(
                paper=paper(
                    provider=self.name,
                    provider_work_id=str(seed.id),
                    doi=f"10.1000/related-{seed.id}",
                ),
                relation_type=RelationType.REFERENCES,
            )]

    provider = OverlappingProvider()
    expander = CitationExpander({provider.name: provider})
    async with asyncio.timeout(1):
        expansion = await expander.expand(seeds, seeds)
    assert [relation.seed_id for relation in expansion.relations] == [seed.id for seed in seeds]
    assert expansion.api_calls == 3


async def test_cited_by_expansion_uses_larger_bounded_fan_out() -> None:
    seed = candidate(providers=("semantic_scholar",))
    provider = FixedCitationProvider(
        [
            RelatedPaper(
                paper=paper(
                    provider="semantic_scholar",
                    provider_work_id=f"citing-{index}",
                    doi=f"10.1000/citing-{index}",
                ),
                relation_type=RelationType.CITED_BY,
            )
            for index in range(80)
        ]
    )

    expansion = await CitationExpander(
        {"semantic_scholar": provider}
    ).expand(
        [seed],
        [seed],
        relation_type=RelationType.CITED_BY,
    )

    assert provider.limits == [100]
    assert provider.relation_types == [RelationType.CITED_BY]
    assert len(expansion.added_candidate_ids) == 80
    assert expansion.stats.requested_per_seed == 100
    assert expansion.stats.returned_count == 80
    assert expansion.stats.marginal_yield == 1.0


class FailedCitationProvider(FixedCitationProvider):
    async def related(self, seed, *, limit, ledger):
        await ledger.reserve()
        raise LiteratureSourceError("SOURCE_UNAVAILABLE", "secret detail")


async def test_expander_records_sanitized_provider_failure() -> None:
    seed = candidate(providers=("semantic_scholar",))

    expansion = await CitationExpander(
        {"semantic_scholar": FailedCitationProvider()}
    ).expand([seed], [seed])

    assert expansion.failures == (f"{seed.id}:SOURCE_UNAVAILABLE",)
    assert "secret" not in expansion.model_dump_json()


async def test_expander_skips_seed_without_supported_provider() -> None:
    seed = candidate(providers=("crossref",))

    expansion = await CitationExpander({}).expand([seed], [seed])

    assert expansion.api_calls == 0
    assert expansion.relations == ()
    assert expansion.failures == (
        f"{seed.id}:CITATION_PROVIDER_UNAVAILABLE",
    )
