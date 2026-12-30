import os
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import UUID

import httpx
from fastapi import FastAPI, HTTPException, Query, Response, status

from paper_search.bootstrap import build_default_service
from paper_search.config import Settings
from paper_search.library import LibraryConflict, LibraryService
from paper_search.literature.providers.arxiv import ArxivSource
from paper_search.literature.providers.openalex import OpenAlexSource
from paper_search.literature.providers.semantic_scholar import SemanticScholarSource
from paper_search.literature.providers.serper import SerperSource
from paper_search.literature.search_service import (
    SearchCapabilityUnavailable,
    SearchService,
)
from paper_search.model_connection import test_model_connection
from paper_search.models import (
    AbstractTranslationRead,
    AvatarPreference,
    ConnectionTestRead,
    ConnectionTestRequest,
    CreateSearch,
    LibraryFolderCreate,
    LibraryFolderRead,
    LibraryFolderUpdate,
    LibraryPaperCreate,
    LibraryPaperMove,
    LibraryPaperRead,
    PaperCandidate,
    RuntimeConfigRead,
    RuntimeConfigUpdate,
    SearchHistoryRead,
    SearchHistoryRename,
    SearchJobRead,
    SearchRead,
    SearchResults,
    SummaryBatchRead,
    SummaryRequest,
    SystemCapabilities,
)
from paper_search.repository import LibraryRepository, SearchJobRepository, SummaryCacheRepository
from paper_search.research.api import build_research_router
from paper_search.research.repository import ResearchRepository
from paper_search.research.wiring import build_research_services
from paper_search.runtime_config import RuntimeConfigStore
from paper_search.search_jobs import SearchJobService
from paper_search.summaries import OpenAICompatibleSummaryProvider, PaperSummaryService, SummaryProviderError
from paper_search.webapp import mount_web_app


def create_app(
    service: SearchService,
    *,
    jobs: SearchJobService | None = None,
    summaries: PaperSummaryService | None = None,
    library: LibraryService | None = None,
    runtime_config: RuntimeConfigStore | None = None,
    settings: Settings | None = None,
    research: dict | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        sources = [
            s
            for s in service.sources
            if isinstance(s, (OpenAlexSource, SemanticScholarSource, ArxivSource, SerperSource))
            and s.transport is None
        ]
        if not sources:
            yield
            return
        config = sources[0].settings
        timeout = httpx.Timeout(config.read_timeout_seconds, connect=config.connect_timeout_seconds,
                                pool=config.connect_timeout_seconds)
        limits = httpx.Limits(keepalive_expiry=30)
        async with httpx.AsyncClient(timeout=timeout, trust_env=False, limits=limits) as client:
            for source in sources:
                source.client = client
            try:
                yield
            finally:
                for source in sources:
                    source.client = None

    app = FastAPI(title="智能论文搜索推荐系统", version="0.2.0", lifespan=lifespan)
    summaries = summaries or PaperSummaryService(
        service.repository,
        SummaryCacheRepository(":memory:"),
        None,
    )
    jobs = jobs or SearchJobService(SearchJobRepository(":memory:"), service)
    library = library or LibraryService(
        LibraryRepository(":memory:"),
        service.repository,
        summaries,
    )
    app.state.search_service = service
    app.state.search_job_service = jobs
    app.state.summary_service = summaries
    app.state.library_service = library
    app.state.runtime_config = runtime_config

    if research is not None:
        # Research routes are additive: the original search API above is unchanged.
        app.include_router(build_research_router(research))
        app.state.research = research
        # Any job left QUEUED/RUNNING by a previous process cannot be resumed.
        research["jobs"].interrupt_stale()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/v1/capabilities", response_model=SystemCapabilities)
    def get_capabilities() -> SystemCapabilities:
        return service.capabilities()

    @app.get("/api/v1/settings", response_model=RuntimeConfigRead)
    def get_runtime_settings() -> RuntimeConfigRead:
        if runtime_config is None:
            raise HTTPException(status_code=503, detail={"code": "SETTINGS_UNAVAILABLE"})
        return runtime_config.read(settings).model_copy(
            update={"avatar": library.repository.profile_avatar()}
        )

    @app.put("/api/v1/settings/avatar")
    def set_avatar(preference: AvatarPreference) -> AvatarPreference:
        library.repository.set_profile_avatar(preference.avatar)
        return preference

    @app.put("/api/v1/settings", response_model=RuntimeConfigRead)
    def update_runtime_settings(request: RuntimeConfigUpdate) -> RuntimeConfigRead:
        if runtime_config is None:
            raise HTTPException(status_code=503, detail={"code": "SETTINGS_UNAVAILABLE"})
        return runtime_config.update(request).model_copy(
            update={"avatar": library.repository.profile_avatar()}
        )

    @app.post("/api/v1/settings/test-connection", response_model=ConnectionTestRead)
    async def test_connection(request: ConnectionTestRequest) -> ConnectionTestRead:
        effective = settings or Settings.for_runtime()
        base_url = (
            request.base_url if request.base_url is not None else effective.selector_base_url or ""
        ).strip()
        model = (request.model if request.model is not None else effective.selector_model or "").strip()
        if not base_url or not model:
            return ConnectionTestRead(
                ok=False,
                model=model or None,
                error_code="MISSING_CONFIGURATION",
                detail="请先填写接口地址与模型名称",
            )
        api_key = (
            request.api_key
            if request.api_key and request.api_key.strip()
            else effective.selector_api_key
            if base_url.rstrip("/") == (effective.selector_base_url or "").rstrip("/")
            else None
        )
        result = await test_model_connection(
            base_url,
            model,
            api_key,
            transport=getattr(app.state, "model_connection_transport", None),
        )
        return ConnectionTestRead(
            ok=result.ok,
            latency_ms=result.latency_ms,
            model=result.model,
            returned_model=result.returned_model,
            error_code=result.error_code,
            detail=result.detail,
        )

    @app.post("/api/v1/searches", response_model=SearchRead, status_code=status.HTTP_201_CREATED)
    async def create_search(command: CreateSearch) -> SearchRead:
        try:
            return await service.search(command)
        except SearchCapabilityUnavailable as error:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={"code": error.code},
            ) from error

    @app.get("/api/v1/searches", response_model=list[SearchHistoryRead], response_model_exclude_none=True)
    def list_searches(limit: int = Query(default=8, ge=1, le=50)) -> list[SearchHistoryRead]:
        return service.recent(limit)

    @app.patch("/api/v1/searches/{search_id}/history", status_code=204)
    def rename_history(search_id: UUID, update: SearchHistoryRename) -> Response:
        if not service.repository.edit_history(search_id, update.title.strip()):
            raise HTTPException(status_code=404, detail="History entry not found")
        return Response(status_code=204)

    @app.delete("/api/v1/searches/{search_id}/history", status_code=204)
    def remove_history(search_id: UUID) -> Response:
        if not service.repository.edit_history(search_id, None):
            raise HTTPException(status_code=404, detail="History entry not found")
        return Response(status_code=204)

    @app.get("/api/v1/searches/{search_id}", response_model=SearchRead)
    def get_search(search_id: UUID) -> SearchRead:
        search = service.get(search_id)
        if search is None:
            raise HTTPException(status_code=404, detail="Search not found")
        return search

    @app.get("/api/v1/searches/{search_id}/results", response_model=SearchResults)
    def get_results(search_id: UUID) -> SearchResults:
        results = service.results(search_id)
        if results is None:
            raise HTTPException(status_code=404, detail="Search not found")
        return results

    @app.post(
        "/api/v1/search-jobs",
        response_model=SearchJobRead,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def create_search_job(command: CreateSearch) -> SearchJobRead:
        return jobs.create(command)

    @app.get("/api/v1/search-jobs/{job_id}", response_model=SearchJobRead)
    def get_search_job(job_id: UUID) -> SearchJobRead:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Search job not found")
        return job

    @app.post(
        "/api/v1/searches/{search_id}/summaries",
        response_model=SummaryBatchRead,
    )
    async def summarize_search(search_id: UUID, request: SummaryRequest) -> SummaryBatchRead:
        try:
            result = await summaries.summarize(search_id, request.paper_ids)
        except ValueError as error:
            raise HTTPException(status_code=400, detail={"code": str(error)}) from error
        if result is None:
            raise HTTPException(status_code=404, detail="Search not found")
        return result

    async def translate_abstract(paper: PaperCandidate | None) -> AbstractTranslationRead:
        if paper is None:
            raise HTTPException(status_code=404, detail={"code": "PAPER_NOT_FOUND"})
        try:
            return await summaries.translate(paper)
        except SummaryProviderError as error:
            code = str(error)
            status_code = {"ABSTRACT_UNAVAILABLE": 422, "TRANSLATION_UNAVAILABLE": 503}.get(code, 502)
            raise HTTPException(status_code=status_code, detail={"code": code}) from error

    @app.post(
        "/api/v1/searches/{search_id}/papers/{paper_id}/abstract-translation",
        response_model=AbstractTranslationRead,
    )
    async def translate_search_abstract(search_id: UUID, paper_id: UUID) -> AbstractTranslationRead:
        return await translate_abstract(service.repository.candidate(search_id, paper_id))

    @app.post(
        "/api/v1/library/papers/{paper_id}/abstract-translation",
        response_model=AbstractTranslationRead,
    )
    async def translate_library_abstract(paper_id: UUID) -> AbstractTranslationRead:
        item = library.repository.get_paper(paper_id)
        return await translate_abstract(item.paper if item else None)

    @app.get(
        "/api/v1/searches/{search_id}/summaries",
        response_model=SummaryBatchRead,
    )
    def get_cached_summaries(
        search_id: UUID,
        paper_id: Annotated[list[UUID] | None, Query()] = None,
    ) -> SummaryBatchRead:
        try:
            result = summaries.cached(search_id, paper_id or [])
        except ValueError as error:
            raise HTTPException(status_code=400, detail={"code": str(error)}) from error
        if result is None:
            raise HTTPException(status_code=404, detail="Search not found")
        return result

    @app.get("/api/v1/library/folders", response_model=list[LibraryFolderRead])
    def list_library_folders() -> list[LibraryFolderRead]:
        return library.folders()

    @app.post(
        "/api/v1/library/folders",
        response_model=LibraryFolderRead,
        status_code=status.HTTP_201_CREATED,
    )
    def create_library_folder(request: LibraryFolderCreate) -> LibraryFolderRead:
        return _library_action(lambda: library.create_folder(request.name))

    @app.patch(
        "/api/v1/library/folders/{folder_id}",
        response_model=LibraryFolderRead,
    )
    def rename_library_folder(
        folder_id: int, request: LibraryFolderUpdate
    ) -> LibraryFolderRead:
        folder = _library_action(lambda: library.rename_folder(folder_id, request.name))
        if folder is None:
            raise HTTPException(status_code=404, detail="Folder not found")
        return folder

    @app.delete(
        "/api/v1/library/folders/{folder_id}",
        status_code=status.HTTP_204_NO_CONTENT,
    )
    def delete_library_folder(folder_id: int) -> Response:
        deleted = _library_action(lambda: library.delete_folder(folder_id))
        if not deleted:
            raise HTTPException(status_code=404, detail="Folder not found")
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @app.get("/api/v1/library/papers", response_model=list[LibraryPaperRead])
    def list_library_papers(
        folder_id: int | None = Query(default=None),
        query: str = Query(default="", max_length=200),
    ) -> list[LibraryPaperRead]:
        return library.papers(folder_id=folder_id, query=query)

    @app.post(
        "/api/v1/library/papers",
        response_model=LibraryPaperRead,
        status_code=status.HTTP_201_CREATED,
    )
    def add_library_paper(request: LibraryPaperCreate) -> LibraryPaperRead:
        paper = _library_action(
            lambda: library.add_paper(
                request.search_id, request.paper_id, request.folder_id, request.new_folder_name
            )
        )
        if paper is None:
            raise HTTPException(status_code=404, detail="Paper not found in search")
        return paper

    @app.patch(
        "/api/v1/library/papers/{paper_id}",
        response_model=LibraryPaperRead,
    )
    def move_library_paper(paper_id: UUID, request: LibraryPaperMove) -> LibraryPaperRead:
        paper = _library_action(lambda: library.move_paper(paper_id, request.folder_id))
        if paper is None:
            raise HTTPException(status_code=404, detail="Library paper not found")
        return paper

    @app.delete(
        "/api/v1/library/papers/{paper_id}",
        status_code=status.HTTP_204_NO_CONTENT,
    )
    def remove_library_paper(paper_id: UUID) -> Response:
        if not library.remove_paper(paper_id):
            raise HTTPException(status_code=404, detail="Library paper not found")
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return app


def _library_action(action):
    try:
        return action()
    except LibraryConflict as error:
        raise HTTPException(status_code=409, detail={"code": str(error)}) from error
    except ValueError as error:
        code = str(error)
        status_code = 404 if code == "FOLDER_NOT_FOUND" else 400
        raise HTTPException(status_code=status_code, detail={"code": code}) from error
    except sqlite3.IntegrityError as error:
        raise HTTPException(status_code=409, detail={"code": "LIBRARY_CONFLICT"}) from error


def build_default_app(settings: Settings | None = None) -> FastAPI:
    if settings is None:
        test_data_dir = os.getenv("PAPER_SEARCH_TEST_DATA_DIR")
        if test_data_dir:
            path = Path(test_data_dir)
            if not path.is_absolute():
                raise ValueError("PAPER_SEARCH_TEST_DATA_DIR 必须为绝对路径")
            # 测试入口不发现或读取上层目录中的真实凭据。
            settings = Settings(data_dir=path)
        else:
            settings = Settings.for_runtime()
    service = build_default_service(settings)
    database_path = str(settings.data_dir / "searches.sqlite3")
    runtime_config_path = Path(
        os.getenv("PAPER_SEARCH_KEY_FILE", str(settings.data_dir / "runtime.env"))
    ).expanduser()
    provider = (
        OpenAICompatibleSummaryProvider(
            base_url=settings.selector_base_url,
            api_key=settings.selector_api_key,
            model=settings.selector_model,
            timeout_seconds=settings.selector_timeout_seconds,
        )
        if settings.selector_base_url and settings.selector_api_key and settings.selector_model
        else None
    )
    summary_service = PaperSummaryService(
        service.repository,
        SummaryCacheRepository(database_path),
        provider,
        translator=provider,
    )
    # The research store is a separate database; the original one is untouched.
    research = build_research_services(
        settings,
        ResearchRepository(str(settings.data_dir / "research.sqlite3")),
        storage_dir=settings.data_dir / "research-documents",
        searches=service,
        library=None,
        transport=getattr(service, "transport", None),
        model_transport=getattr(service, "transport", None),
    )
    app = create_app(
        service,
        jobs=SearchJobService(SearchJobRepository(database_path), service),
        summaries=summary_service,
        library=LibraryService(
            LibraryRepository(database_path),
            service.repository,
            summary_service,
        ),
        runtime_config=RuntimeConfigStore(runtime_config_path),
        settings=settings,
        research=research,
    )
    mount_web_app(app)
    return app


app = None if os.getenv("PAPER_SEARCH_NO_DEFAULT_APP") == "1" else build_default_app()
