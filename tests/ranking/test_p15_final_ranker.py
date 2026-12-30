from datetime import UTC, datetime
from uuid import UUID

import pytest

from paper_search.evaluation.p15_compact import (
    P15CompactError,
    P15Configuration,
    P15ModelTrace,
    P15RankerRecord,
)
from paper_search.models import EvidenceLevel, PaperCandidate, PaperProvenance
from paper_search.planning.models import (
    GeneratedQuery,
    ParsedSearchIntent,
    QueryLanguage,
    QueryPurpose,
)
from paper_search.ranking.p15_final_ranker import (
    P15FinalRanker,
    P15FinalRankerOutcome,
    apply_p23_runtime_output_strategy,
    materialize_p15r_record,
)


def _intent() -> ParsedSearchIntent:
    return ParsedSearchIntent(
        original_query="graph attention",
        generated_queries=(
            GeneratedQuery(
                query_id="q0",
                text="graph attention",
                language=QueryLanguage.EN,
                purpose=QueryPurpose.PRIMARY,
            ),
        ),
    )


def _candidates(count: int = 20) -> list[PaperCandidate]:
    return [
        PaperCandidate(
            id=UUID(f"00000000-0000-0000-0000-{index:012d}"),
            doi=f"10.1000/{index}",
            title=f"Graph attention {index}",
            authors=("Ada",),
            year=2024,
            venue="Journal",
            abstract="Graph attention methods.",
            source_url=f"https://example.test/{index}",
            evidence_level=EvidenceLevel.ABSTRACT,
            provenance=[
                PaperProvenance(
                    provider="fixture",
                    provider_work_id=str(index),
                    source_url=f"https://example.test/{index}",
                    query_id="q0",
                    provider_rank=index,
                    retrieved_at=datetime(2026, 8, 1, tzinfo=UTC),
                )
            ],
        )
        for index in range(1, count + 1)
    ]


class FrozenP15Client:
    def __init__(self) -> None:
        self.configuration = P15Configuration()
        self.calls = 0

    async def rank(self, pool):
        self.calls += 1
        candidate_ids = tuple(item.candidate.id for item in pool.candidates[:20])
        ranked_ids = tuple(reversed(candidate_ids))
        return P15RankerRecord(
            case_id=pool.case_id,
            source_snapshot_sha256=pool.source_snapshot_sha256,
            configuration_fingerprint=self.configuration.fingerprint,
            candidate_ids=candidate_ids,
            ranked_candidate_ids=ranked_ids,
            scores={candidate_id: 100 - index for index, candidate_id in enumerate(ranked_ids)},
            trace=P15ModelTrace(
                model="deepseek-v4-flash",
                actual_model="deepseek-v4-flash",
                finish_reason="stop",
                prompt_tokens=200,
                completion_tokens=20,
                elapsed_ms=15,
            ),
        )


@pytest.mark.asyncio
async def test_frozen_ranker_keeps_top_five_formal_and_top_six_to_twenty_separate() -> None:
    client = FrozenP15Client()
    outcome = await P15FinalRanker(client).rank(_intent(), _candidates(), case_id="frozen-p15r-case")

    assert client.calls == 1
    assert [str(candidate.id) for candidate in outcome.formal_candidates] == [
        f"00000000-0000-0000-0000-{index:012d}" for index in range(20, 15, -1)
    ]
    assert [str(candidate.id) for candidate in outcome.additional_candidates] == [
        f"00000000-0000-0000-0000-{index:012d}" for index in range(15, 0, -1)
    ]
    assert outcome.trace["status"] == "completed"
    assert outcome.trace["model_trace"]["actual_model"] == "deepseek-v4-flash"
    assert outcome.model_tokens == 220


@pytest.mark.asyncio
async def test_ranker_failure_is_an_auditable_deterministic_top_five_fallback() -> None:
    class FailingP15Client:
        async def rank(self, _):
            raise P15CompactError(
                "P15_SELECTOR_TIMEOUT",
                prompt_tokens=200,
                completion_tokens=0,
                elapsed_ms=240_000,
            )

    outcome = await P15FinalRanker(FailingP15Client()).rank(_intent(), _candidates(), case_id="fallback-case")

    assert len(outcome.formal_candidates) == 5
    assert len(outcome.additional_candidates) == 15
    assert outcome.trace["status"] == "deterministic_fallback"
    assert outcome.trace["failure_code"] == "P15_SELECTOR_TIMEOUT"
    assert outcome.trace["model_trace"]["model"] == "deepseek-v4-flash"
    assert outcome.model_tokens == 200


@pytest.mark.asyncio
async def test_materialized_frozen_record_keeps_formal_and_additional_results_separate() -> None:
    client = FrozenP15Client()
    ranker = P15FinalRanker(client)
    pool = ranker._pool(_intent(), _candidates(), case_id="frozen-p15r-case")
    record = await client.rank(pool)

    outcome = materialize_p15r_record(pool, record, ranker.configuration)

    assert [candidate.id for candidate in outcome.formal_candidates] == list(record.ranked_candidate_ids[:5])
    assert [candidate.id for candidate in outcome.additional_candidates] == list(
        record.ranked_candidate_ids[5:]
    )
    assert outcome.trace["source_snapshot_sha256"] == pool.source_snapshot_sha256


@pytest.mark.asyncio
async def test_p23_runtime_strategy_exposes_top_twenty_completed_ranker_output() -> None:
    client = FrozenP15Client()
    ranker = P15FinalRanker(client)
    pool = ranker._pool(_intent(), _candidates(), case_id="p23-runtime-case")
    completed = materialize_p15r_record(pool, await client.rank(pool), ranker.configuration)
    runtime = apply_p23_runtime_output_strategy(completed)
    assert len(runtime.formal_candidates) == 20
    assert len(runtime.additional_candidates) == 0
    assert runtime.trace["runtime_output_strategy"] == "fixed_top20"
    assert runtime.trace["policy"] == "p23_fixed_top20"
    assert runtime.trace["formal_candidate_ids"] == [
        str(candidate.id) for candidate in runtime.formal_candidates
    ]
    assert runtime.trace["additional_candidate_ids"] == [
        str(candidate.id) for candidate in runtime.additional_candidates
    ]

    fallback = await P15FinalRanker(None).rank(_intent(), _candidates(), case_id="p23-fallback-case")
    assert len(apply_p23_runtime_output_strategy(fallback).formal_candidates) == 20


def test_p23_runtime_strategy_trace_matches_fixed_top_twenty_prefix() -> None:
    candidates = _candidates()
    ordered = [
        candidate.model_copy(
            update={
                "ranking_score": 1.0 - (index * 0.05),
            }
        )
        for index, candidate in enumerate(candidates)
    ]
    outcome = apply_p23_runtime_output_strategy(
        P15FinalRankerOutcome(
            formal_candidates=ordered[:5],
            additional_candidates=ordered[5:],
            trace={"status": "completed"},
            model_tokens=0,
        )
    )
    assert len(outcome.formal_candidates) == 20
    assert len(outcome.additional_candidates) == 0
    assert outcome.trace["runtime_output_k"] == 20
    assert outcome.trace["formal_candidate_ids"] == [
        str(candidate.id) for candidate in outcome.formal_candidates
    ]


def test_p23_runtime_strategy_preserves_completed_output_when_a_score_is_missing() -> None:
    candidates = _candidates()
    outcome = P15FinalRankerOutcome(
        formal_candidates=[
            candidate.model_copy(update={"ranking_score": None}) for candidate in candidates[:5]
        ],
        additional_candidates=candidates[5:],
        trace={"status": "completed", "policy": "p15r_flash_ranker_top5"},
        model_tokens=0,
    )

    assert apply_p23_runtime_output_strategy(outcome) is outcome


@pytest.mark.asyncio
@pytest.mark.parametrize("duplicate", [False, True])
async def test_runtime_retains_full_pool_without_another_ranker_call(duplicate) -> None:
    candidates = _candidates(100)
    if duplicate:
        candidates[-1] = candidates[0].model_copy(update={"id": candidates[-1].id})
    client = FrozenP15Client()
    ranker = P15FinalRanker(client)
    pool = ranker._pool(_intent(), candidates, case_id="full-pool")
    outcome = apply_p23_runtime_output_strategy(
        await ranker.rank(_intent(), candidates, case_id="full-pool")
    )
    assert client.calls == 1
    expected_ids = [item.candidate.id for item in pool.candidates]
    assert [item.id for item in outcome.formal_candidates] == list(reversed(expected_ids[:20]))
    assert [item.id for item in outcome.additional_candidates] == expected_ids[20:]
    all_items = outcome.formal_candidates + outcome.additional_candidates
    assert len(all_items) == (99 if duplicate else 100)
    assert len({item.id for item in all_items}) == len(all_items)
    assert len({item.doi for item in all_items}) == len(all_items)
    assert all(item.ranking_score is None for item in outcome.additional_candidates)
    assert outcome.model_tokens == 220


@pytest.mark.asyncio
@pytest.mark.parametrize("count,failed", [(0, False), (7, False), (100, False), (100, True)])
async def test_runtime_fallback_keeps_available_candidates_unscored(count, failed) -> None:
    class FailedClient:
        async def rank(self, pool):
            raise ValueError("controlled failure")

    outcome = apply_p23_runtime_output_strategy(
        await P15FinalRanker(FailedClient() if failed else None).rank(
            _intent(), _candidates(count), case_id="fallback-pool"
        )
    )
    assert len(outcome.formal_candidates) == min(count, 20)
    assert len(outcome.additional_candidates) == max(0, count - 20)
    assert outcome.trace["status"] == "deterministic_fallback"
    assert all(item.ranking_score is None for item in (
        outcome.formal_candidates + outcome.additional_candidates
    ))


@pytest.mark.asyncio
async def test_runtime_does_not_repeat_an_id_with_conflicting_tail_metadata() -> None:
    candidates = _candidates(100)
    candidates[-1] = candidates[-1].model_copy(update={"id": candidates[-2].id})
    client = FrozenP15Client()
    outcome = apply_p23_runtime_output_strategy(
        await P15FinalRanker(client).rank(_intent(), candidates, case_id="duplicate-tail-id")
    )
    result_ids = [item.id for item in outcome.formal_candidates + outcome.additional_candidates]
    assert client.calls == 1
    assert len(result_ids) == len(set(result_ids)) == 99
