import json
from uuid import UUID

import httpx
import pytest
from pydantic import ValidationError

from paper_search.agents.crawler import (
    BoundedCrawler,
    CrawlerAction,
    CrawlerDecision,
    CrawlerLimits,
    CrawlerProviderError,
    CrawlerProviderResult,
    OpenAICompatibleCrawlerProvider,
)
from paper_search.planning.models import (
    GeneratedQuery,
    ParsedSearchIntent,
    QueryLanguage,
    QueryPurpose,
)
from tests.ranking.test_pre_ranker import candidate


def intent() -> ParsedSearchIntent:
    query = "查找 graph attention 的论文，不包括 survey"
    return ParsedSearchIntent(
        original_query=query,
        exclusions=("survey",),
        generated_queries=(
            GeneratedQuery(
                query_id="q0",
                text=query,
                language=QueryLanguage.MIXED,
                purpose=QueryPurpose.PRIMARY,
            ),
        ),
    )


def search_decision(query: str = "graph attention networks") -> CrawlerDecision:
    return CrawlerDecision(
        action=CrawlerAction.SEARCH,
        query=query,
        reason="Missing focused English query",
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"action": "SEARCH", "query": None, "seed_ids": [], "reason": "missing query"},
        {
            "action": "EXPAND",
            "query": "graph attention",
            "seed_ids": ["00000000-0000-0000-0000-000000000001"],
            "reason": "bad mixed action",
        },
        {
            "action": "STOP",
            "query": "graph attention",
            "seed_ids": [],
            "reason": "bad stop",
        },
    ],
)
def test_decision_contract_rejects_invalid_action_arguments(payload) -> None:
    with pytest.raises(ValidationError):
        CrawlerDecision.model_validate(payload)


@pytest.mark.asyncio
async def test_openai_provider_uses_constrained_prompt_and_parses_decision() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer crawler-secret"
        payload = json.loads(request.content)
        prompt = payload["messages"][0]["content"]
        assert payload["temperature"] == 0
        assert payload["enable_thinking"] is False
        assert "Missing abstracts are unknown" in prompt
        assert "ResNet or GAN" in prompt
        assert "explicit exclusion" in prompt
        assert "Candidate count alone never proves coverage" in prompt
        assert "canonical English title" in prompt
        assert "singular paper" in prompt
        assert "two to six" in prompt
        assert "Do not include years" in prompt
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": search_decision().model_dump_json(),
                        }
                    }
                ],
                "usage": {"prompt_tokens": 300, "completion_tokens": 50},
            },
        )

    provider = OpenAICompatibleCrawlerProvider(
        base_url="https://model.example/v1",
        api_key="crawler-secret",
        model="qwen",
        transport=httpx.MockTransport(handler),
    )

    result = await provider.decide(intent(), [candidate()], [], max_output_tokens=300)

    assert result.decision.action is CrawlerAction.SEARCH
    assert result.total_tokens == 350
    assert "crawler-secret" not in repr(provider)


@pytest.mark.asyncio
async def test_openai_provider_rejects_invalid_output_without_leaking_content() -> None:
    async def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "not-json model-secret"}}],
                "usage": {"prompt_tokens": 80, "completion_tokens": 20},
            },
        )

    provider = OpenAICompatibleCrawlerProvider(
        base_url="https://model.example/v1",
        api_key="model-secret",
        model="qwen",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(CrawlerProviderError, match="CRAWLER_OUTPUT_JSON_INVALID") as error:
        await provider.decide(intent(), [candidate()], [], max_output_tokens=300)

    assert "not-json" not in str(error.value)
    assert "model-secret" not in str(error.value)


@pytest.mark.parametrize(
    ("content", "expected_action"),
    [
        (
            '{"decision":{"action":"search","query":"graph attention",'
            '"seed_ids":null,"reason":"Missing focused query"}}',
            CrawlerAction.SEARCH,
        ),
        (
            '```json\n{"action":"stop","reason":"Enough coverage"}\n```',
            CrawlerAction.STOP,
        ),
    ],
)
def test_provider_accepts_harmless_structured_output_variants(
    content: str,
    expected_action: CrawlerAction,
) -> None:
    decision = OpenAICompatibleCrawlerProvider._parse_decision(content)

    assert decision.action is expected_action


def test_provider_truncates_trace_reason_without_changing_search_query() -> None:
    decision = OpenAICompatibleCrawlerProvider._parse_decision(
        json.dumps(
            {
                "action": "SEARCH",
                "query": "graph attention",
                "seed_ids": [],
                "reason": "r" * 300,
            }
        )
    )

    assert decision.query == "graph attention"
    assert len(decision.reason) == 120


def test_provider_discards_fields_unused_by_stop_action() -> None:
    decision = OpenAICompatibleCrawlerProvider._parse_decision(
        json.dumps(
            {
                "action": "STOP",
                "query": "unused query",
                "seed_ids": ["00000000-0000-0000-0000-000000000001"],
                "reason": "Enough coverage",
            }
        )
    )

    assert decision.action is CrawlerAction.STOP
    assert decision.query is None
    assert decision.seed_ids == ()


class RecordingProvider:
    name = "recording"
    model = "fixture-model"

    def __init__(self, decision: CrawlerDecision) -> None:
        self.decision = decision
        self.calls = 0

    async def decide(self, _intent, _candidates, _history, *, max_output_tokens):
        self.calls += 1
        return CrawlerProviderResult(
            decision=self.decision,
            prompt_tokens=200,
            completion_tokens=50,
            elapsed_ms=5,
        )


@pytest.mark.asyncio
async def test_crawler_accepts_safe_complementary_search() -> None:
    provider = RecordingProvider(search_decision())
    crawler = BoundedCrawler(provider)

    outcome = await crawler.decide(intent(), [candidate()])

    assert outcome.decision.action is CrawlerAction.SEARCH
    assert outcome.trace.status == "completed"
    assert outcome.trace.total_tokens == 250
    assert provider.calls == 1


@pytest.mark.asyncio
async def test_crawler_turns_duplicate_search_into_safe_stop() -> None:
    provider = RecordingProvider(search_decision(intent().original_query))
    crawler = BoundedCrawler(provider)

    outcome = await crawler.decide(intent(), [candidate()])

    assert outcome.decision.action is CrawlerAction.STOP
    assert outcome.trace.fallback_reason == "CRAWLER_DUPLICATE_QUERY"


@pytest.mark.asyncio
async def test_crawler_rejects_expansion_seed_not_in_supplied_candidates() -> None:
    provider = RecordingProvider(
        CrawlerDecision(
            action=CrawlerAction.EXPAND,
            seed_ids=(UUID("00000000-0000-0000-0000-999999999999"),),
            reason="Expand unknown paper",
        )
    )
    crawler = BoundedCrawler(provider)

    outcome = await crawler.decide(intent(), [candidate()])

    assert outcome.decision.action is CrawlerAction.STOP
    assert outcome.trace.fallback_reason == "CRAWLER_UNKNOWN_SEED"


@pytest.mark.asyncio
async def test_crawler_stops_without_calling_model_after_twelve_decisions() -> None:
    provider = RecordingProvider(search_decision())
    crawler = BoundedCrawler(provider)
    history = tuple(
        search_decision(f"graph attention variant {index}")
        for index in range(12)
    )

    outcome = await crawler.decide(intent(), [candidate()], history)

    assert provider.calls == 0
    assert outcome.decision.action is CrawlerAction.STOP
    assert outcome.trace.fallback_reason == "CRAWLER_DECISION_BUDGET"


@pytest.mark.asyncio
async def test_crawler_stops_before_model_call_when_prompt_exceeds_budget() -> None:
    provider = RecordingProvider(search_decision())
    crawler = BoundedCrawler(
        provider,
        limits=CrawlerLimits(max_total_tokens=450),
    )
    papers = [
        candidate(
            candidate_id=f"00000000-0000-0000-0000-{index:012d}",
            abstract="evidence " * 100,
        )
        for index in range(1, 6)
    ]

    outcome = await crawler.decide(intent(), papers)

    assert provider.calls == 0
    assert outcome.trace.fallback_reason == "CRAWLER_TOKEN_BUDGET"
