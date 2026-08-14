import json
from datetime import UTC, datetime
from uuid import UUID

import httpx
import pytest

from paper_search.evaluation.p14_dedup import DeduplicatedCandidatePool, FusedCandidate
from paper_search.evaluation.p15_compact import (
    P15CompactClient,
    P15CompactError,
    P15Configuration,
    ranker_input,
    validate_ranker_record,
)
from paper_search.models import EvidenceLevel, PaperCandidate, PaperProvenance
from paper_search.planning.models import (
    GeneratedQuery,
    ParsedSearchIntent,
    QueryLanguage,
    QueryPurpose,
)


def _pool() -> DeduplicatedCandidatePool:
    intent = ParsedSearchIntent(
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
    candidates = []
    for index in range(20):
        paper = PaperCandidate(
            id=UUID(f"00000000-0000-0000-0000-{index + 1:012d}"),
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
                    provider_rank=index + 1,
                    retrieved_at=datetime(2026, 8, 1, tzinfo=UTC),
                )
            ],
        )
        candidates.append(
            FusedCandidate(
                candidate=paper,
                title_aliases=(paper.title, f"{paper.title} alias"),
                identifier_aliases=(f"doi:{paper.doi}",),
                source_urls=(paper.source_url,),
                member_candidate_ids=(paper.id,),
            )
        )
    return DeduplicatedCandidatePool(
        source_snapshot_sha256="a" * 64,
        case_id="case-1",
        query="graph attention",
        query_date=None,
        intent=intent,
        source_candidate_count=20,
        candidates=tuple(candidates),
        recorded_at=datetime(2026, 8, 1, tzinfo=UTC),
    )


def _transport(*, invalid_ranker: bool = False) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        supplied = json.loads(payload["messages"][1]["content"])
        candidate_ids = [item["candidate_id"] for item in supplied["candidates"]]
        assert payload["model"] == "deepseek-v4-flash"
        assert payload["temperature"] == 0
        assert payload["thinking"] == {"type": "disabled"}
        assert "enable_thinking" not in payload
        assert "reasoning_effort" not in payload
        assert all("evidence_snippets" not in item for item in supplied["candidates"])
        if len(candidate_ids) == 20:
            rows = [[candidate_id, index] for index, candidate_id in enumerate(candidate_ids)]
            if invalid_ranker:
                rows.pop()
            content = {"r": rows}
        return httpx.Response(
            200,
            json={
                "model": "deepseek-v4-flash",
                "choices": [
                    {"finish_reason": "stop", "message": {"content": json.dumps(content)}}
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    return httpx.MockTransport(handler)


def _truncated_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "deepseek-v4-flash",
                "choices": [
                    {"finish_reason": "length", "message": {"content": "{"}}
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 2_000},
            },
        )

    return httpx.MockTransport(handler)


def _status_transport(status_code: int) -> httpx.MockTransport:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"error": "fixture"})

    return httpx.MockTransport(handler)


def test_compact_input_keeps_only_the_allowed_candidate_fields() -> None:
    pool = _pool()

    ranker_candidates = ranker_input(pool)["candidates"]
    assert set(ranker_candidates[0]) == {
        "candidate_id",
        "title_aliases",
        "abstract",
        "year",
        "venue",
    }


@pytest.mark.asyncio
async def test_ranker_requires_flash_and_full_candidate_set() -> None:
    pool = _pool()
    configuration = P15Configuration()
    client = P15CompactClient(
        base_url="https://example.test",
        api_key="secret",
        configuration=configuration,
        transport=_transport(),
    )

    ranker = await client.rank(pool)
    validate_ranker_record(ranker, pool, configuration)
    assert ranker.trace.actual_model == "deepseek-v4-flash"
    assert ranker.trace.total_tokens > 0
    assert len(ranker.ranked_candidate_ids) == 20


@pytest.mark.asyncio
async def test_ranker_rejects_missing_candidate_without_deterministic_fallback() -> None:
    client = P15CompactClient(
        base_url="https://example.test",
        api_key="secret",
        configuration=P15Configuration(),
        transport=_transport(invalid_ranker=True),
    )

    with pytest.raises(P15CompactError, match="P15_RANKER_ID_SET_INVALID"):
        await client.rank(_pool())


@pytest.mark.asyncio
async def test_truncation_carries_safe_attempt_usage_for_audit() -> None:
    client = P15CompactClient(
        base_url="https://example.test",
        api_key="secret",
        configuration=P15Configuration(),
        transport=_truncated_transport(),
    )

    with pytest.raises(P15CompactError, match="P15_SELECTOR_OUTPUT_TRUNCATED") as error:
        await client.rank(_pool())

    assert error.value.actual_model == "deepseek-v4-flash"
    assert error.value.prompt_tokens == 11
    assert error.value.completion_tokens == 2_000
    assert error.value.finish_reason == "length"


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [408, 425, 429, 500, 503])
async def test_transient_http_status_is_explicitly_retryable(status_code: int) -> None:
    client = P15CompactClient(
        base_url="https://example.test",
        api_key="secret",
        configuration=P15Configuration(),
        transport=_status_transport(status_code),
    )

    with pytest.raises(P15CompactError, match="P15_SELECTOR_TRANSIENT_HTTP") as error:
        await client.rank(_pool())

    assert error.value.http_status == status_code
