"""Exercise response identity through each search provider's HTTP decoder."""

import json

import httpx
import pytest

from paper_search.agents.crawler import CrawlerProviderError, OpenAICompatibleCrawlerProvider
from paper_search.agents.supervisor import (
    AgentSearchState,
    OpenAICompatibleSupervisorProvider,
    SupervisorProviderError,
)
from paper_search.planning.provider import OpenAICompatibleQueryAugmenter, QueryAnalysisProviderError
from paper_search.summaries import OpenAICompatibleSummaryProvider, SummaryProviderError
from paper_search.verification.provider import OpenAICompatibleSelectorProvider, SelectorProviderError
from tests.agents.test_crawler import intent, search_decision
from tests.planning.test_provider import _successful_response
from tests.ranking.test_pre_ranker import candidate
from tests.verification.test_model_selector import model_result

PROVIDERS = {
    "planning": (OpenAICompatibleQueryAugmenter, QueryAnalysisProviderError),
    "crawler": (OpenAICompatibleCrawlerProvider, CrawlerProviderError),
    "supervisor": (OpenAICompatibleSupervisorProvider, SupervisorProviderError),
    "selector": (OpenAICompatibleSelectorProvider, SelectorProviderError),
    "summary": (OpenAICompatibleSummaryProvider, SummaryProviderError),
}


async def decode(kind, base_url, actual, *, guard=None):
    paper = candidate()
    content = {
        "planning": json.loads(_successful_response()["choices"][0]["message"]["content"]),
        "crawler": json.loads(search_decision().model_dump_json()),
        "supervisor": {"action": "SEARCH", "query": "graph attention networks", "reason": "coverage"},
        "selector": {"results": [model_result(paper.id).model_dump(mode="json")]},
        "summary": {"results": [{"paper_id": str(paper.id), "summary": "图注意力方法。"}]},
    }[kind]
    body = {
        "model": actual,
        "choices": [{"message": {"content": json.dumps(content)}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    if actual == "__missing__":
        body.pop("model")
    if guard == "reasoning":
        body["choices"][0]["message"]["reasoning_content"] = "unexpected reasoning"
    elif guard == "usage":
        body["usage"] = {"prompt_tokens": 0, "completion_tokens": 0}
    elif guard == "json":
        body["choices"][0]["message"]["content"] = "invalid JSON"
    elif guard == "schema":
        body["choices"][0]["message"]["content"] = '{"results": 42, "action": "INVALID"}'
    requests = []

    def handler(request):
        payload = json.loads(request.content)
        assert payload["model"] == "deepseek-v4-flash"
        assert payload["thinking"] == {"type": "disabled"}
        assert "enable_thinking" not in payload
        assert request.url.host == httpx.URL(base_url).host
        requests.append(request)
        return httpx.Response(200, json=body)

    provider = PROVIDERS[kind][0](
        base_url=base_url, api_key="offline-test", model="deepseek-v4-flash",
        transport=httpx.MockTransport(handler),
    )
    if kind == "planning":
        result = await provider.augment(intent())
        assert result.semantic_query == "multimodal emotion recognition"
        assert result.analysis_trace.total_tokens == 15
    elif kind == "crawler":
        result = await provider.decide(intent(), [paper], [], max_output_tokens=300)
        assert result.decision.query == "graph attention networks"
    elif kind == "supervisor":
        result = await provider.decide(AgentSearchState(intent=intent()), max_output_tokens=300)
        assert result.decision.query == "graph attention networks"
    elif kind == "selector":
        result = await provider.select(intent(), [paper], max_output_tokens=300)
        assert result.results[0].candidate_id == paper.id
    else:
        result = await provider.summarize([paper])
        assert result.summaries == {paper.id: "图注意力方法。"}
    assert len(requests) == 1
    assert body["model"] == actual  # Never rewrite the returned identity.
    assert provider.model == "deepseek-v4-flash"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", PROVIDERS)
@pytest.mark.parametrize("base_url,actual,accepted", [
    ("https://api.deepseek.com", "deepseek-flash", True),
    ("https://api.deepseek.com/v1", "deepseek-flash", True),
    ("https://api.deepseek.com", "deepseek-v4-flash", True),
    ("https://fake.test/v1", "deepseek-v4-flash", True),
    ("https://api.deepseek.com", "deepseek-pro", False),
    ("https://api.deepseek.com", "deepseek-v4-pro", False),
    ("https://api.deepseek.com", "unknown-model", False),
    ("https://api.deepseek.com", None, False),
    ("https://api.deepseek.com", "__missing__", False),
    ("https://api.deepseek.com", "", False),
    ("https://fake.test/v1", "deepseek-flash", False),
    ("https://api.deepseek.com.fake.test/v1", "deepseek-flash", False),
    ("https://api.deepseek.com@fake.test/v1", "deepseek-flash", False),
])
async def test_search_http_model_identity(kind, base_url, actual, accepted):
    if accepted:
        await decode(kind, base_url, actual)
    else:
        with pytest.raises(PROVIDERS[kind][1]) as caught:
            await decode(kind, base_url, actual)
        code = getattr(caught.value, "safe_error_code", str(caught.value))
        assert "MODEL_MISMATCH" in code


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,guard", [
    (kind, guard) for kind in PROVIDERS for guard in ["reasoning", "usage", "json", "schema"]
    if (kind, guard) != ("summary", "usage")
])
async def test_alias_preserves_existing_decoder_guards(kind, guard):
    with pytest.raises(PROVIDERS[kind][1]):
        await decode(kind, "https://api.deepseek.com", "deepseek-flash", guard=guard)


@pytest.mark.parametrize("requested", ["deepseek-flash", "deepseek-pro", "deepseek-v4-pro", "other"])
def test_helper_does_not_infer_other_aliases(requested):
    from paper_search.providers import response_model_matches

    assert not response_model_matches(requested, "deepseek-v4-flash", "https://api.deepseek.com")
    assert not response_model_matches(requested, None, "https://api.deepseek.com")
