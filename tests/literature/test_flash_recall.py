import json

import httpx
import pytest

from paper_search.literature.flash_recall import FlashRecall, compact_terms, selected_indices


def test_expand_compacts_questions_without_dropping_acronyms():
    assert compact_terms("Which papers study the effect of noise on ASR models?") == "noise ASR models"


def test_invalid_or_invented_candidate_numbers_are_not_used():
    assert selected_indices([2, True, 22, -1, 0, 2, 1, "3"], 3) == [1, 0]
    assert selected_indices("123", 3) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("model,ok", [("deepseek-flash", True), ("other", False)])
async def test_only_official_model_can_rewrite(model, ok):
    def respond(request):
        payload = json.loads(request.content)
        assert payload["model"] == "deepseek-v4-flash"
        return httpx.Response(200, json={"model": model, "usage": {"total_tokens": 45},
            "choices": [{"message": {"content": '{"terms":"speech recognition"}'}}]})

    client = FlashRecall("https://api.deepseek.com", "test", transport=httpx.MockTransport(respond))
    trace = {}
    result = await client.complete("rewrite", "find papers", [], trace)
    assert bool(result) == ok
    assert trace["rewrite"]["status"] == ("completed" if ok else "invalid")


@pytest.mark.asyncio
@pytest.mark.parametrize("year,expected", [(None, 1), (2022, 0)])
async def test_recall_from_non_openalex_source_respects_filters(year, expected):
    from paper_search.config import Settings
    from paper_search.literature.providers.semantic_scholar import SemanticScholarSource
    from paper_search.literature.search_service import SearchService
    from paper_search.models import CreateSearch
    from paper_search.planning.planner import QueryPlanner
    from paper_search.repository import SearchRepository

    def source(request):
        assert request.url.params["query"] == "speech recognition"
        return httpx.Response(200, json={"data": [{
            "paperId": "1", "corpusId": 555, "title": "Robust speech recognition",
            "url": "https://www.semanticscholar.org/paper/1",
            "year": 2020, "authors": [{"name": "Ada Baker"}],
            "abstract": "Acoustic robustness using noise suppression.", "externalIds": {},
        }]})

    def model(request):
        data = json.loads(json.loads(request.content)["messages"][1]["content"])
        answer = {"ids": [1, 99]} if data["records"] else {"terms": "speech recognition"}
        return httpx.Response(200, json={"model": "deepseek-v4-flash",
            "choices": [{"message": {"content": json.dumps(answer)}}]})

    service = SearchService(SearchRepository(":memory:"),
        [SemanticScholarSource(Settings(), transport=httpx.MockTransport(source))],
        planner=QueryPlanner(reference_year=2026),
        flash=FlashRecall("https://api.deepseek.com", "test", transport=httpx.MockTransport(model)))
    command = CreateSearch(query="Which work transcribes noisy voice recordings automatically?",
                           year_from=year, desktop_mode="balanced", flash_assist=True)
    result = await service.search(command)
    assert len(service.results(result.id).items) == expected
    if expected:
        assert result.execution_trace["desktop_search"]["flash"]["rank"]["status"] == "completed"
    assert service.cached_search_id(command.model_copy(update={"flash_assist": False})) is None


@pytest.mark.asyncio
async def test_flash_timeout_does_not_swallow_cancellation_or_pass_credentials_to_trace():
    import asyncio

    def timeout(request):
        raise httpx.ReadTimeout("private-test-key", request=request)

    def cancelled(request):
        raise asyncio.CancelledError()

    trace = {}
    client = FlashRecall(
        "https://api.deepseek.com", "private-test-key", transport=httpx.MockTransport(timeout)
    )
    assert await client.complete("rewrite", "query", [], trace) == {}
    assert "private-test-key" not in str(trace)
    assert trace["rewrite"]["status"] == "timeout"
    client = FlashRecall("https://api.deepseek.com", "test", transport=httpx.MockTransport(cancelled))
    with pytest.raises(asyncio.CancelledError):
        await client.complete("rewrite", "query", [], {})


@pytest.mark.asyncio
async def test_disabled_assist_keeps_desktop_bilingual_constraints():
    from unittest.mock import AsyncMock

    from paper_search.models import CreateSearch
    from paper_search.planning.planner import QueryPlanner

    augmenter = AsyncMock()
    planner = QueryPlanner(reference_year=2026, augmenter=augmenter, deep_only_augmentation=True)
    intent = await planner.plan(
        CreateSearch(
            query="查找2026年发表在neurocomputing期刊中的有关于情感计算的论文",
            desktop_mode="balanced",
            flash_assist=False,
        )
    )
    augmenter.augment.assert_not_awaited()
    assert intent.venues == ("neurocomputing",)
    assert intent.year_from == intent.year_to == 2026
    assert "affective computing" in intent.semantic_query
