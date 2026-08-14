import asyncio
from datetime import UTC, datetime
from uuid import UUID, uuid4

from paper_search.literature.search_service import SearchCapabilityUnavailable, SearchService
from paper_search.models import (
    CreateSearch,
    SearchJobRead,
    SearchJobStatus,
    SearchStageRead,
    SearchStageStatus,
    SearchStatus,
)
from paper_search.repository import SearchJobRepository

_STAGES = (
    ("query_router", "Query Router"),
    ("query_evolver", "Query Evolver"),
    ("academic_search", "Academic Search"),
    ("citation_explorer", "Citation Explorer"),
    ("flash_ranker", "Flash Ranker"),
)


class SearchJobService:
    def __init__(self, repository: SearchJobRepository, searches: SearchService) -> None:
        self.repository = repository
        self.searches = searches
        self._tasks: set[asyncio.Task[None]] = set()

    def create(self, command: CreateSearch) -> SearchJobRead:
        now = datetime.now(UTC)
        job = SearchJobRead(
            id=uuid4(),
            status=SearchJobStatus.QUEUED,
            stages=[SearchStageRead(key=key, label=label) for key, label in _STAGES],
            created_at=now,
            updated_at=now,
        )
        self.repository.save(job)
        task = asyncio.create_task(self._run(job.id, command))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job

    def get(self, job_id: UUID) -> SearchJobRead | None:
        return self.repository.get(job_id)

    async def _run(self, job_id: UUID, command: CreateSearch) -> None:
        self._update(job_id, status=SearchJobStatus.RUNNING)

        def progress(key: str, status: str, summary: str, elapsed_ms: int | None) -> None:
            job = self.repository.get(job_id)
            if job is None:
                return
            stages = [
                stage.model_copy(
                    update={
                        "status": SearchStageStatus(status),
                        "summary": summary,
                        "elapsed_ms": elapsed_ms,
                    }
                )
                if stage.key == key
                else stage
                for stage in job.stages
            ]
            self.repository.save(
                job.model_copy(
                    update={
                        "current_stage": key if status == "running" else job.current_stage,
                        "stages": stages,
                        "updated_at": datetime.now(UTC),
                    }
                )
            )

        try:
            search = await self.searches.search(command, progress=progress)
            if search.status is SearchStatus.FAILED:
                self._update(
                    job_id,
                    status=SearchJobStatus.FAILED,
                    current_stage=None,
                    search_id=search.id,
                    error_code=(search.error or {}).get("code", "ALL_SOURCES_FAILED"),
                )
                return
            self._update(
                job_id,
                status=SearchJobStatus.COMPLETED,
                current_stage=None,
                search_id=search.id,
            )
        except SearchCapabilityUnavailable as error:
            self._fail(job_id, error.code)
        except Exception:
            self._fail(job_id, "SEARCH_JOB_FAILED")

    def _fail(self, job_id: UUID, code: str) -> None:
        job = self.repository.get(job_id)
        if job is None:
            return
        stages = [
            stage.model_copy(
                update={"status": SearchStageStatus.FAILED, "summary": "阶段执行失败"}
            )
            if stage.key == job.current_stage and stage.status is SearchStageStatus.RUNNING
            else stage
            for stage in job.stages
        ]
        self.repository.save(
            job.model_copy(
                update={
                    "status": SearchJobStatus.FAILED,
                    "current_stage": None,
                    "stages": stages,
                    "error_code": code,
                    "updated_at": datetime.now(UTC),
                }
            )
        )

    def _update(self, job_id: UUID, **updates: object) -> None:
        job = self.repository.get(job_id)
        if job is not None:
            self.repository.save(
                job.model_copy(update={**updates, "updated_at": datetime.now(UTC)})
            )
