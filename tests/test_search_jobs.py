import asyncio
from datetime import UTC, datetime
from uuid import uuid4

import httpx
import pytest

from paper_search.api import create_app
from paper_search.literature.search_service import SearchService
from paper_search.literature.sources import LiteratureQuery
from paper_search.models import CreateSearch, SearchJobRead, SearchJobStatus, SearchStageRead
from paper_search.orchestration.search_controller import SearchController
from paper_search.orchestration.source_router import RouteSelection, SourceRouter
from paper_search.planning.planner import QueryPlanner
from paper_search.planning.query_generator import QueryAugmentation
from paper_search.ranking.p15_final_ranker import P15FinalRanker
from paper_search.repository import SearchJobRepository, SearchRepository
from paper_search.search_jobs import SearchJobService
from tests.literature.test_candidate_pool import paper
from tests.test_api import FrozenCompetitionController, FrozenP15Client, TwentySource


@pytest.mark.asyncio
async def test_desktop_search_stops_after_supported_paper_and_keeps_unverified_candidates() -> None:
    class Planner:
        async def augment(self, _):
            return QueryAugmentation(
                topics=("depression recognition",),
                modalities=("speech", "text"),
                topic_queries=("depression detection",),
            )

    class Source:
        name = "openalex"
        calls = 0

        async def search(self, query: LiteratureQuery, *, ledger):
            await ledger.reserve()
            self.calls += 1
            return [
                paper(title="Depression detection from voice and transcripts"),
                paper(title="Automatic speech recognition", doi="10.1000/other"),
            ]

    source = Source()
    repository = SearchRepository(":memory:")
    service = SearchService(
        repository, [source], planner=QueryPlanner(reference_year=2026, augmenter=Planner())
    )
    result = await service.search(
        CreateSearch(query="depression speech and text", top_k=1, desktop_mode="balanced")
    )
    results = service.results(result.id)
    assert [item.title for item in results.items] == ["Depression detection from voice and transcripts"]
    assert [item.title for item in results.additional_items] == ["Automatic speech recognition"]
    assert repository.candidate(result.id, results.additional_items[0].id) is not None
    assert source.calls == 1


@pytest.mark.asyncio
async def test_desktop_identifier_lookup_skips_planning_and_broad_search() -> None:
    class Source:
        name = "crossref"

        async def lookup_doi(self, doi, *, ledger):
            assert doi == "10.1000/direct"
            await ledger.reserve()
            return [paper(doi=doi, title="Exact paper")]

        async def search(self, *_args, **_kwargs):
            raise AssertionError("exact DOI must not call broad search")

    class Planner:
        async def augment(self, _):
            raise AssertionError("exact DOI does not need a model call")

    service = SearchService(
        SearchRepository(":memory:"),
        [Source()],
        planner=QueryPlanner(reference_year=2026, augmenter=Planner(), deep_only_augmentation=True),
    )
    result = await service.search(
        CreateSearch(query="https://doi.org/10.1000/DIRECT", desktop_mode="balanced")
    )
    assert result.metrics.api_calls == 1
    assert result.execution_trace["desktop_search"]["identifier_match"] is True
    assert service.results(result.id).items[0].title == "Exact paper"


@pytest.mark.asyncio
async def test_desktop_title_lookup_checks_original_title_before_query_rewriting() -> None:
    title = "Attention Is All You Need"

    class Source:
        name = "openalex"

        async def search(self, query, *, ledger):
            assert query.query == title and query.title_match
            await ledger.reserve()
            return [
                paper(title="Unrelated attention paper", doi="10.1000/other"),
                paper(title=title),
            ]

    service = SearchService(
        SearchRepository(":memory:"), [Source()], planner=QueryPlanner(reference_year=2026),
    )
    result = await service.search(CreateSearch(query=title, desktop_mode="balanced"))
    assert result.execution_trace["desktop_search"]["title_match"] is True
    assert [item.title for item in service.results(result.id).items] == [title]


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["speech research after 2022", "2022 年之后的语音论文"])
async def test_desktop_explicit_year_range_wins_over_model_suggested_year(query) -> None:
    class Planner:
        async def augment(self, _):
            return QueryAugmentation(year_from=2022, year_to=2022)

    planner = QueryPlanner(reference_year=2026, augmenter=Planner())
    intent = await planner.plan(CreateSearch(query=query, desktop_mode="balanced"))
    assert (intent.year_from, intent.year_to) == (2023, None)
    assert intent.verification_criteria[0].value == "2023:"


@pytest.mark.asyncio
async def test_search_job_reports_real_completed_stages() -> None:
    source = TwentySource()
    resume = asyncio.Event()
    refining = asyncio.Event()

    class PausedController(FrozenCompetitionController):
        async def continue_with_crawler(self, *args, **kwargs):
            refining.set()
            await resume.wait()
            return await super().continue_with_crawler(*args, **kwargs)

    service = SearchService(
        SearchRepository(":memory:"),
        [],
        planner=QueryPlanner(reference_year=2026),
        controller=PausedController(source),
        p15_final_ranker=P15FinalRanker(FrozenP15Client()),
    )
    jobs = SearchJobService(SearchJobRepository(":memory:"), service)
    app = create_app(service, jobs=jobs)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        created = await client.post(
            "/api/v1/search-jobs",
            json={"query": "graph attention", "top_k": 30, "competition_mode": True},
        )
        job = created.json()
        try:
            await asyncio.wait_for(refining.wait(), timeout=2)
            preview = (await client.get(f"/api/v1/search-jobs/{job['id']}")).json()
            assert preview["status"] == "running"
            assert preview["search_id"] is None
            assert len({paper["id"] for paper in preview["preview_papers"]}) == 10
        finally:
            resume.set()
        for _ in range(30):
            response = await client.get(f"/api/v1/search-jobs/{job['id']}")
            job = response.json()
            if job["status"] in {"completed", "failed"}:
                break
            await asyncio.sleep(0)

    assert created.status_code == 202
    assert job["status"] == "completed"
    assert job["preview_papers"] == []
    assert job["search_id"]
    stages = {stage["key"]: stage for stage in job["stages"]}
    assert "首轮召回 20 个候选" in stages["academic_search"]["summary"]
    assert stages["flash_ranker"]["summary"].endswith("5 篇正式结果")
    assert all(stage["status"] == "completed" for stage in stages.values())


def test_running_job_is_marked_interrupted_after_repository_restart(tmp_path) -> None:
    path = str(tmp_path / "jobs.sqlite3")
    repository = SearchJobRepository(path)
    now = datetime.now(UTC)
    job_id = uuid4()
    repository.save(
        SearchJobRead(
            id=job_id,
            status=SearchJobStatus.RUNNING,
            current_stage="academic_search",
            stages=[SearchStageRead(key="academic_search", label="Academic Search")],
            created_at=now,
            updated_at=now,
        )
    )
    reopened = SearchJobRepository(path)
    interrupted = reopened.get(job_id)

    assert interrupted is not None
    assert interrupted.status is SearchJobStatus.FAILED
    assert interrupted.error_code == "JOB_INTERRUPTED"
@pytest.mark.asyncio
async def test_desktop_completed_results_are_reused_across_restarts_unless_refreshed(tmp_path) -> None:
    class Crossref:
        name = "crossref"
        calls = 0

        async def lookup_doi(self, doi, *, ledger):
            self.calls += 1
            await ledger.reserve()
            return [paper(doi=doi, title="Exact paper")]

    source = Crossref()
    path = str(tmp_path / "search.sqlite3")
    command = CreateSearch(query="10.1000/cache", desktop_mode="balanced")
    service = SearchService(SearchRepository(path), [source], planner=QueryPlanner(reference_year=2026))
    previous = await service.search(command)
    reopened = SearchService(SearchRepository(path), [source], planner=QueryPlanner(reference_year=2026))
    jobs = SearchJobService(SearchJobRepository(path), reopened)
    cached = jobs.create(command)
    assert cached.cached and cached.status is SearchJobStatus.COMPLETED
    assert cached.search_id == previous.id
    assert source.calls == 1
    assert not jobs.create(command.model_copy(update={"refresh": True})).cached
    await asyncio.gather(*jobs._tasks)
    assert source.calls == 2
    assert reopened.cached_search_id(command) != previous.id
    assert reopened.cached_search_id(command.model_copy(update={"desktop_mode": "deep"})) is None


@pytest.mark.parametrize(
    "profile, empty, called",
    [
        ("balanced", False, False),
        ("balanced", True, True),
        ("deep", False, True),
    ],
)
@pytest.mark.asyncio
async def test_desktop_web_search_only_runs_for_deep_or_sparse_academic_results(profile, empty, called):
    class Router(SourceRouter):
        def select(self, intent):
            return RouteSelection(("openalex",), {})

    class Academic:
        name = "openalex"

        async def search(self, query, *, ledger):
            await ledger.reserve()
            return [] if empty else [paper(title="Search evaluation")]

    class Web:
        name = "serper"

        async def search(self, query, *, ledger):
            assert query.quick_web and query.limit == 8
            await ledger.reserve()
            return [paper(provider=self.name, doi="10.1000/web", title="Search evaluation methods")]

    academic, web = Academic(), Web()
    controller = SearchController({source.name: source for source in (academic, web)}, Router())
    service = SearchService(
        SearchRepository(":memory:"),
        [academic, web],
        planner=QueryPlanner(reference_year=2026),
        controller=controller,
    )
    result = await service.search(CreateSearch(query="search evaluation", top_k=1, desktop_mode=profile))
    assert ("serper" in result.provider_summary) is called
    assert (
        any(
            item.provider == "serper"
            for candidate in service.repository.all_results(result.id)
            for item in candidate.provenance
        )
        is called
    )
