import json
from datetime import date

import httpx
import pytest

from paper_search.planning.models import (
    GeneratedQuery,
    ParsedSearchIntent,
    QueryLanguage,
    QueryPurpose,
)
from paper_search.planning.provider import (
    OpenAICompatibleQueryAugmenter,
    QueryAnalysisProviderError,
)


def base_intent() -> ParsedSearchIntent:
    query = "查找2026年的Neurocomputing上的多模态情感识别论文"
    return ParsedSearchIntent(
        original_query=query,
        year_from=2026,
        year_to=2026,
        generated_queries=(
            GeneratedQuery(
                query_id="q0",
                text=query,
                language=QueryLanguage.MIXED,
                purpose=QueryPurpose.PRIMARY,
            ),
        ),
    )


@pytest.mark.asyncio
async def test_query_augmenter_runs_supervisor_analysis_and_audit_in_one_call() -> None:
    requests: list[dict[str, object]] = []
    response = {
        "semantic_query": "multimodal emotion recognition",
        "topics": ["multimodal emotion recognition"],
        "methods": [],
        "datasets": [],
        "modalities": [],
        "authors": [],
        "venues": ["Neurocomputing"],
        "year_from": 2026,
        "year_to": 2026,
        "publication_types": ["journal"],
        "exclusions": [],
        "translations": [],
        "topic_queries": ["multimodal emotion recognition"],
        "method_queries": [],
        "dataset_queries": [],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(response)}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 40},
            },
        )

    augmentation = await OpenAICompatibleQueryAugmenter(
        base_url="https://example.test/v1",
        api_key="secret",
        model="qwen-test",
        transport=httpx.MockTransport(handler),
        reference_date=date(2026, 7, 27),
    ).augment(base_intent())

    assert len(requests) == 1
    assert requests[0]["messages"][1]["content"].find(
        '"reference_date": "2026-07-27"'
    ) >= 0
    assert "analyze and audit" in requests[0]["messages"][0]["content"].casefold()
    assert augmentation.venues == ("Neurocomputing",)
    assert augmentation.semantic_query == "multimodal emotion recognition"
    assert augmentation.analysis_trace is not None
    assert augmentation.analysis_trace.total_tokens == 140
    assert augmentation.analysis_trace.critic_applied is False
    assert augmentation.analysis_trace.constraint_audit_applied is True


def _successful_response() -> dict[str, object]:
    return {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "semantic_query": "multimodal emotion recognition",
                            "topics": [],
                        }
                    )
                }
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    ["timeout", 429, 500],
    ids=["timeout", "429", "5xx"],
)
async def test_query_augmenter_retries_transient_failures(
    failure: str | int,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1 and failure == "timeout":
            raise httpx.ReadTimeout("timeout", request=request)
        if calls == 1 and isinstance(failure, int):
            return httpx.Response(failure, request=request)
        return httpx.Response(200, json=_successful_response(), request=request)

    augmentation = await OpenAICompatibleQueryAugmenter(
        base_url="https://example.test/v1",
        api_key="secret",
        model="deepseek-v4-pro",
        retry_backoff_seconds=0,
        transport=httpx.MockTransport(handler),
    ).augment(base_intent())

    assert calls == 2
    assert augmentation.analysis_trace is not None
    assert augmentation.analysis_trace.model == "deepseek-v4-pro"
    assert augmentation.analysis_trace.total_tokens == 15


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["not-json", '{"semantic_query": "x"}'])
async def test_query_augmenter_retries_parse_and_schema_failures(content: str) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": content}}]},
                request=request,
            )
        return httpx.Response(200, json=_successful_response(), request=request)

    augmentation = await OpenAICompatibleQueryAugmenter(
        base_url="https://example.test/v1",
        api_key="secret",
        model="deepseek-v4-pro",
        retry_backoff_seconds=0,
        transport=httpx.MockTransport(handler),
    ).augment(base_intent())

    assert calls == 2
    assert augmentation.analysis_trace is not None
    assert augmentation.analysis_trace.model == "deepseek-v4-pro"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403])
async def test_query_augmenter_does_not_retry_auth_failures(status: int) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status, request=request)

    augmenter = OpenAICompatibleQueryAugmenter(
        base_url="https://example.test/v1",
        api_key="secret",
        model="deepseek-v4-pro",
        retry_backoff_seconds=0,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(QueryAnalysisProviderError) as raised:
        await augmenter.augment(base_intent())

    assert calls == 1
    assert raised.value.http_status == status
    assert raised.value.attempt_number == 1
    assert raised.value.model == "deepseek-v4-pro"
