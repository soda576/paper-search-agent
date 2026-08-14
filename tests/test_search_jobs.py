import asyncio
from datetime import UTC, datetime
from uuid import uuid4

import httpx
import pytest

from paper_search.api import create_app
from paper_search.literature.search_service import SearchService
from paper_search.models import SearchJobRead, SearchJobStatus, SearchStageRead
from paper_search.planning.planner import QueryPlanner
from paper_search.ranking.p15_final_ranker import P15FinalRanker
from paper_search.repository import SearchJobRepository, SearchRepository
from paper_search.search_jobs import SearchJobService
from tests.test_api import FrozenCompetitionController, FrozenP15Client, TwentySource


@pytest.mark.asyncio
async def test_search_job_reports_real_completed_stages() -> None:
    source = TwentySource()
    service = SearchService(
        SearchRepository(":memory:"),
        [],
        planner=QueryPlanner(reference_year=2026),
        controller=FrozenCompetitionController(source),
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
        for _ in range(30):
            response = await client.get(f"/api/v1/search-jobs/{job['id']}")
            job = response.json()
            if job["status"] in {"completed", "failed"}:
                break
            await asyncio.sleep(0)

    assert created.status_code == 202
    assert job["status"] == "completed"
    assert job["search_id"]
    stages = {stage["key"]: stage for stage in job["stages"]}
    assert "返回 20 个候选" in stages["academic_search"]["summary"]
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
