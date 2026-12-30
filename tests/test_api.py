import httpx
import pytest

from paper_search.api import build_default_app, create_app
from paper_search.config import Settings
from paper_search.evaluation.p15_compact import (
    P15Configuration,
    P15ModelTrace,
    P15RankerRecord,
)
from paper_search.literature.search_service import SearchService
from paper_search.literature.sources import LiteratureQuery
from paper_search.orchestration.search_controller import SearchController
from paper_search.orchestration.source_router import SourceRouter
from paper_search.planning.models import GeneratedQuery, ParsedSearchIntent, QueryLanguage, QueryPurpose
from paper_search.planning.planner import QueryPlanner
from paper_search.ranking.p15_final_ranker import P15FinalRanker
from paper_search.repository import SearchRepository, SummaryCacheRepository
from paper_search.summaries import PaperSummaryService, SummaryProviderResult
from tests.literature.test_candidate_pool import paper


class FixedSource:
    name = "openalex"

    async def search(self, _: LiteratureQuery, *, ledger=None):
        return [
            paper(
                doi=None,
                arxiv_id="arXiv:1706.03762v2",
                pmid="PMID: 12345678",
                openalex_id="https://openalex.org/W123",
            ),
            paper(
                provider="openalex",
                provider_work_id="W123",
                doi="10.1000/example",
                arxiv_id="1706.03762",
                pmid="12345678",
                openalex_id="W123",
            ),
        ]


class TwentySource:
    name = "openalex"

    async def search(self, _: LiteratureQuery, *, ledger=None):
        return [
            paper(
                provider="twenty",
                provider_work_id=f"p15-{index}",
                doi=f"10.1000/p15-{index}",
                title=f"Graph attention {index}",
            )
            for index in range(20)
        ]


class FrozenP15Client:
    configuration = P15Configuration()

    async def rank(self, pool):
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


class ApiSummaryProvider:
    model = "deepseek-v4-flash"

    def __init__(self) -> None:
        self.calls = 0

    async def summarize(self, papers):
        self.calls += 1
        return SummaryProviderResult(
            summaries={item.id: f"仅依据摘要总结 {item.title}。" for item in papers},
            prompt_tokens=20,
            completion_tokens=10,
        )


class FrozenCompetitionController:
    query_evolver = object()
    citation_expander = object()

    def __init__(self, source) -> None:
        self.controller = SearchController({source.name: source}, SourceRouter())

    async def run(self, *args, **kwargs):
        return await self.controller.run(*args, **kwargs)

    async def execute_retrieval_action(self, *args, **kwargs):
        return await self.controller.execute_retrieval_action(*args, **kwargs)

    async def continue_with_crawler(self, _intent, initial, _budget, **_kwargs):
        return initial.model_copy(deep=True)

    async def continue_with_expansion(self, _intent, initial, _seeds, _budget, **_kwargs):
        return initial.model_copy(deep=True)


@pytest.mark.asyncio
async def test_search_results_are_publicly_readable_and_traceable() -> None:
    repository = SearchRepository(":memory:")
    service = SearchService(
        repository,
        [FixedSource()],
        planner=QueryPlanner(reference_year=2026),
    )
    transport = httpx.ASGITransport(app=create_app(service))

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        created = await client.post(
            "/api/v1/searches", json={"query": "语音与文本抑郁识别", "top_k": 10}
        )
        search_id = created.json()["id"]
        results = await client.get(f"/api/v1/searches/{search_id}/results")

    assert created.status_code == 201
    assert created.json()["intent"]["original_query"] == "语音与文本抑郁识别"
    assert created.json()["intent"]["generated_queries"][0]["query_id"] == "q0"
    assert results.status_code == 200
    assert len(results.json()["items"]) == 1
    assert results.json()["items"][0]["arxiv_id"] == "1706.03762"
    assert results.json()["items"][0]["pmid"] == "12345678"
    assert results.json()["items"][0]["openalex_id"] == "W123"
    assert results.json()["items"][0]["provenance"]
    assert results.json()["items"][0]["provenance"][0]["provider"] == "crossref"
    assert results.json()["items"][0]["relevance_band"] is not None
    assert results.json()["items"][0]["ranking_score"] is not None
    assert results.json()["items"][0]["match_reasons"]


@pytest.mark.asyncio
async def test_api_lists_recent_searches_in_reverse_chronological_order() -> None:
    repository = SearchRepository(":memory:")
    service = SearchService(
        repository,
        [FixedSource()],
        planner=QueryPlanner(reference_year=2026),
    )
    transport = httpx.ASGITransport(app=create_app(service))

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        first = await client.post("/api/v1/searches", json={"query": "first query"})
        second = await client.post("/api/v1/searches", json={"query": "second query"})
        history = await client.get("/api/v1/searches", params={"limit": 1})

    assert first.status_code == 201
    assert second.status_code == 201
    assert history.status_code == 200
    assert history.json() == [
        {
            "id": second.json()["id"],
            "query": "second query",
            "status": "COMPLETED",
            "result_count": 1,
            "created_at": second.json()["created_at"],
        }
    ]


@pytest.mark.asyncio
async def test_cached_summary_read_never_invokes_provider() -> None:
    repository = SearchRepository(":memory:")
    service = SearchService(
        repository,
        [FixedSource()],
        planner=QueryPlanner(reference_year=2026),
    )
    provider = ApiSummaryProvider()
    summaries = PaperSummaryService(
        repository,
        SummaryCacheRepository(":memory:"),
        provider,
    )
    transport = httpx.ASGITransport(app=create_app(service, summaries=summaries))

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        created = await client.post("/api/v1/searches", json={"query": "graph attention"})
        search_id = created.json()["id"]
        results = await client.get(f"/api/v1/searches/{search_id}/results")
        paper_id = results.json()["items"][0]["id"]
        empty = await client.get(
            f"/api/v1/searches/{search_id}/summaries", params={"paper_id": paper_id}
        )
        generated = await client.post(
            f"/api/v1/searches/{search_id}/summaries", json={"paper_ids": [paper_id]}
        )
        cached = await client.get(
            f"/api/v1/searches/{search_id}/summaries", params={"paper_id": paper_id}
        )

    assert empty.status_code == 200
    assert empty.json()["items"] == []
    assert generated.status_code == 200
    assert provider.calls == 1
    assert cached.status_code == 200
    assert cached.json()["items"][0]["paper_id"] == paper_id
    assert cached.json()["items"][0]["cached"] is True
    assert provider.calls == 1


@pytest.mark.asyncio
async def test_api_exposes_top_twenty_completed_ranker_results_as_formal_results() -> None:
    source = TwentySource()
    service = SearchService(
        SearchRepository(":memory:"),
        [],
        planner=QueryPlanner(reference_year=2026),
        controller=FrozenCompetitionController(source),
        p15_final_ranker=P15FinalRanker(FrozenP15Client()),
        p23_output_strategy_enabled=True,
    )
    transport = httpx.ASGITransport(app=create_app(service))

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        created = await client.post(
            "/api/v1/searches",
            json={"query": "graph attention", "top_k": 50, "competition_mode": True},
        )
        search_id = created.json()["id"]
        results = await client.get(f"/api/v1/searches/{search_id}/results")

    ranker_trace = created.json()["execution_trace"]["p15r_final_ranker"]
    assert created.status_code == 201
    assert ranker_trace["status"] == "completed"
    assert [item["id"] for item in results.json()["items"]] == ranker_trace[
        "formal_candidate_ids"
    ]
    assert len(results.json()["items"]) == 20
    assert [item["id"] for item in results.json()["additional_items"]] == ranker_trace[
        "additional_candidate_ids"
    ]
    assert len(results.json()["additional_items"]) == 0


@pytest.mark.asyncio
async def test_unknown_search_returns_not_found() -> None:
    service = SearchService(
        SearchRepository(":memory:"),
        [FixedSource()],
        planner=QueryPlanner(reference_year=2026),
    )
    app = create_app(service)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/api/v1/searches/00000000-0000-0000-0000-000000000000/results"
        )

    assert response.status_code == 404
    assert response.json()["detail"] == "Search not found"


@pytest.mark.asyncio
async def test_capabilities_and_unavailable_deep_search_are_explicit() -> None:
    service = SearchService(
        SearchRepository(":memory:"),
        [FixedSource()],
        planner=QueryPlanner(reference_year=2026),
    )
    transport = httpx.ASGITransport(app=create_app(service))

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        capabilities = await client.get("/api/v1/capabilities")
        unavailable = await client.post(
            "/api/v1/searches",
            json={"query": "graph attention", "use_crawler": True},
        )

    assert capabilities.status_code == 200
    assert capabilities.json() == {
        "providers": ["openalex"],
        "deep_search_available": False,
        "model_selector_available": False,
        "supervisor_available": False,
        "local_search_available": False,
        "default_mode": "FAST",
        "default_top_k": 10,
        "max_top_k": 250,
    }
    assert unavailable.status_code == 409
    assert unavailable.json()["detail"]["code"] == "DEEP_SEARCH_UNAVAILABLE"


def test_default_app_registers_five_sources_and_routes_at_most_three(tmp_path) -> None:
    app = build_default_app(Settings(data_dir=tmp_path))
    service = app.state.search_service

    assert set(service.controller.providers) == {
        "crossref",
        "openalex",
        "semantic_scholar",
        "arxiv",
        "pubmed",
    }
    intent = ParsedSearchIntent(
        original_query="clinical arxiv DOI metadata",
        generated_queries=(
            GeneratedQuery(
                query_id="q0",
                text="clinical arxiv DOI metadata",
                language=QueryLanguage.EN,
                purpose=QueryPurpose.PRIMARY,
            ),
        ),
    )
    assert len(service.controller.router.select(intent).providers) <= 3
    assert service.capabilities().deep_search_available is False


def test_partial_selector_configuration_is_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="configured together"):
        build_default_app(
            Settings(
                data_dir=tmp_path,
                selector_base_url="https://model.example/v1",
            )
        )


def test_complete_selector_configuration_builds_model_provider(tmp_path) -> None:
    app = build_default_app(
        Settings(
            data_dir=tmp_path,
            selector_base_url="https://model.example/v1",
            selector_api_key="selector-secret",
            selector_model="open-model",
        )
    )

    assert app.state.search_service.model_selector is not None
    assert app.state.search_service.controller.query_evolver is not None
    assert "selector-secret" not in repr(app.state.search_service.model_selector.provider)
    crawler_provider = app.state.search_service.controller.query_evolver.crawler.provider
    assert "selector-secret" not in repr(crawler_provider)
    assert app.state.search_service.capabilities().deep_search_available is True


def test_role_model_configuration_builds_distinct_providers(tmp_path) -> None:
    app = build_default_app(
        Settings(
            data_dir=tmp_path,
            selector_base_url="https://model.example/v1",
            selector_api_key="role-secret",
            supervisor_model="qwen3.7-max",
            crawler_model="qwen3.7-plus",
            selector_model="qwen3.7-plus",
            selector_review_model="qwen3.7-max",
        )
    )
    service = app.state.search_service

    assert service.planner.augmenter.model == "qwen3.7-max"
    assert service.supervisor.provider.model == "qwen3.7-max"
    assert service.controller.query_evolver.crawler.provider.model == "qwen3.7-plus"
    assert service.model_selector.provider.model == "qwen3.7-plus"
    assert service.review_selector.provider.model == "qwen3.7-max"
    assert "role-secret" not in repr(service.planner.augmenter)
    assert "role-secret" not in repr(service.supervisor.provider)
    assert "role-secret" not in repr(service.controller.query_evolver.crawler.provider)
    assert "role-secret" not in repr(service.model_selector.provider)
    assert "role-secret" not in repr(service.review_selector.provider)


def test_role_model_configuration_can_omit_selector(tmp_path) -> None:
    app = build_default_app(
        Settings(
            data_dir=tmp_path,
            selector_base_url="https://model.example/v1",
            selector_api_key="role-secret",
            supervisor_model="qwen3.7-max",
            crawler_model="qwen3.7-plus",
        )
    )
    service = app.state.search_service

    assert service.planner.augmenter.model == "qwen3.7-max"
    assert service.supervisor.provider.model == "qwen3.7-max"
    assert service.controller.query_evolver.crawler.provider.model == "qwen3.7-plus"
    assert service.model_selector is None
    assert service.review_selector.provider.model == "qwen3.7-max"


@pytest.mark.asyncio
async def test_settings_and_search_response_never_include_provider_api_keys() -> None:
    settings = Settings(
        semantic_scholar_api_key="semantic-secret",
        openalex_api_key="openalex-secret",
        ncbi_api_key="ncbi-secret",
        selector_base_url="https://model.example/v1",
        selector_api_key="selector-secret",
        selector_model="open-model",
    )
    service = SearchService(
        SearchRepository(":memory:"),
        [FixedSource()],
        planner=QueryPlanner(reference_year=2026),
    )
    app = create_app(service)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/v1/searches", json={"query": "graph attention"})

    assert "api_key" not in settings.model_dump_json().casefold()
    assert "secret" not in repr(settings)
    assert "api_key" not in response.text.casefold()
    assert "secret" not in response.text


@pytest.mark.asyncio
async def test_runtime_settings_endpoint_never_returns_secret_values(tmp_path, monkeypatch) -> None:
    key_file = tmp_path / "runtime.env"
    monkeypatch.setenv("PAPER_SEARCH_KEY_FILE", str(key_file))
    app = build_default_app(Settings(data_dir=tmp_path))
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        saved = await client.put(
            "/api/v1/settings",
            json={
                "selector_base_url": "https://api.deepseek.com",
                "selector_api_key": "never-return-this-secret",
                "selector_model": "deepseek-v4-flash",
                "openalex_api_key": "openalex-never-return-this-secret",
            },
        )
        status_response = await client.get("/api/v1/settings")

    assert saved.status_code == 200
    assert saved.json()["model_provider_configured"] is True
    assert saved.json()["restart_required"] is True
    assert "secret" not in saved.text
    assert status_response.status_code == 200
    assert "secret" not in status_response.text


@pytest.mark.asyncio
async def test_connection_probe_reports_success_and_never_echoes_keys(tmp_path, monkeypatch) -> None:
    key_file = tmp_path / "runtime.env"
    monkeypatch.setenv("PAPER_SEARCH_KEY_FILE", str(key_file))
    app = build_default_app(Settings(data_dir=tmp_path))

    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("Authorization") == "Bearer good-key":
            return httpx.Response(200, json={"choices": [{"message": {"content": "pong"}}]})
        return httpx.Response(401, json={"error": {"message": "invalid key"}})

    app.state.model_connection_transport = httpx.MockTransport(handler)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        success = await client.post(
            "/api/v1/settings/test-connection",
            json={
                "base_url": "https://model.example/v1",
                "api_key": "good-key",
                "model": "test-model",
            },
        )
        failure = await client.post(
            "/api/v1/settings/test-connection",
            json={
                "base_url": "https://model.example/v1",
                "api_key": "bad-key",
                "model": "test-model",
            },
        )
        missing = await client.post("/api/v1/settings/test-connection", json={})

    assert success.status_code == 200
    assert success.json()["ok"] is True
    assert success.json()["model"] == "test-model"
    assert failure.status_code == 200
    assert failure.json()["ok"] is False
    assert failure.json()["error_code"] == "INVALID_API_KEY"
    assert missing.json()["error_code"] == "MISSING_CONFIGURATION"
    for response in (success, failure, missing):
        assert "good-key" not in response.text
        assert "bad-key" not in response.text


@pytest.mark.asyncio
async def test_connection_probe_falls_back_to_stored_key(tmp_path, monkeypatch) -> None:
    key_file = tmp_path / "runtime.env"
    monkeypatch.setenv("PAPER_SEARCH_KEY_FILE", str(key_file))
    app = build_default_app(
        Settings(
            data_dir=tmp_path,
            selector_base_url="https://model.example/v1",
            selector_api_key="stored-secret",
            selector_model="stored-model",
        )
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("Authorization") == "Bearer stored-secret":
            return httpx.Response(200, json={})
        return httpx.Response(401)

    app.state.model_connection_transport = httpx.MockTransport(handler)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/settings/test-connection",
            json={"base_url": "https://model.example/v1", "model": "stored-model"},
        )

    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert "stored-secret" not in response.text
