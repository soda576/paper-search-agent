import asyncio
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Protocol

import httpx

from paper_search.config import Settings
from paper_search.evaluation.adapters.astabench_official import (
    AstaCompletion,
    AstaPublicTask,
    build_astabench_completion,
)
from paper_search.literature.search_service import SearchService
from paper_search.models import CreateSearch, PaperCandidate, PaperProvenance


class AstaSearchBackend(Protocol):
    async def search(self, task: AstaPublicTask) -> Sequence[PaperCandidate]: ...


class CorpusIdResolver(Protocol):
    async def resolve(
        self,
        candidates: Sequence[PaperCandidate],
    ) -> Sequence[PaperCandidate]: ...


class SemanticScholarCorpusIdResolver:
    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.transport = transport
        self.last_requested_count = 0
        self.last_request_attempts = 0
        self.last_error: str | None = None

    async def resolve(
        self,
        candidates: Sequence[PaperCandidate],
    ) -> Sequence[PaperCandidate]:
        resolved = [candidate.model_copy(deep=True) for candidate in candidates]
        self.last_requested_count = 0
        self.last_request_attempts = 0
        self.last_error = None
        requests: list[tuple[int, str]] = []
        for index, candidate in enumerate(resolved):
            if _has_corpus_id(candidate):
                continue
            identifier = _stable_semantic_scholar_identifier(candidate)
            if identifier is not None:
                requests.append((index, identifier))
        if not requests:
            return resolved
        self.last_requested_count = len(requests)

        endpoint = self.settings.semantic_scholar_url.rstrip("/")
        endpoint = endpoint.removesuffix("/search") + "/batch"
        headers = {"Content-Type": "application/json"}
        if self.settings.semantic_scholar_api_key:
            headers["x-api-key"] = self.settings.semantic_scholar_api_key
        timeout = httpx.Timeout(
            connect=self.settings.connect_timeout_seconds,
            read=self.settings.read_timeout_seconds,
            write=self.settings.read_timeout_seconds,
            pool=self.settings.connect_timeout_seconds,
        )
        try:
            async with httpx.AsyncClient(
                transport=self.transport,
                timeout=timeout,
                headers=headers,
            ) as client:
                for attempt in range(3):
                    self.last_request_attempts = attempt + 1
                    response = await client.post(
                        endpoint,
                        params={"fields": "corpusId,url"},
                        json={"ids": [identifier for _, identifier in requests]},
                    )
                    if (
                        response.status_code == 429
                        or response.status_code >= 500
                    ) and attempt < 2:
                        await asyncio.sleep(attempt + 1)
                        continue
                    response.raise_for_status()
                    payload = response.json()
                    break
        except (httpx.HTTPError, ValueError) as error:
            self.last_error = type(error).__name__
            return resolved
        if not isinstance(payload, list):
            self.last_error = "INVALID_RESPONSE"
            return resolved

        retrieved_at = datetime.now(UTC)
        for (candidate_index, _), paper in zip(requests, payload, strict=False):
            if not isinstance(paper, dict):
                continue
            corpus_id = str(paper.get("corpusId", ""))
            if not corpus_id.isdigit():
                continue
            source_url = paper.get("url")
            if not isinstance(source_url, str) or not source_url:
                source_url = f"https://www.semanticscholar.org/paper/CorpusID:{corpus_id}"
            resolved[candidate_index].provenance.append(
                PaperProvenance(
                    provider="semantic_scholar",
                    provider_work_id=f"CorpusID:{corpus_id}",
                    source_url=source_url,
                    query_id="astabench-corpus-id-resolver",
                    provider_rank=candidate_index + 1,
                    retrieved_at=retrieved_at,
                )
            )
        return resolved


class SearchServiceAstaBackend:
    def __init__(
        self,
        service: SearchService,
        *,
        top_k: int = 50,
        use_crawler: bool = False,
        use_supervisor: bool = False,
        corpus_id_resolver: CorpusIdResolver | None = None,
    ) -> None:
        if not 1 <= top_k <= 50:
            raise ValueError("SearchService top_k must be between 1 and 50")
        self.service = service
        self.top_k = top_k
        self.use_crawler = use_crawler
        self.use_supervisor = use_supervisor
        self.corpus_id_resolver = corpus_id_resolver
        self.last_search = None

    async def search(self, task: AstaPublicTask) -> Sequence[PaperCandidate]:
        search = await self.service.search(
            CreateSearch(
                query=task.query,
                top_k=self.top_k,
                use_crawler=self.use_crawler,
                use_supervisor=self.use_supervisor,
            )
        )
        self.last_search = search
        results = self.service.results(search.id)
        if results is None:
            raise RuntimeError("SearchService did not persist AstaBench results")
        if self.corpus_id_resolver is None:
            return results.items
        return await self.corpus_id_resolver.resolve(results.items)


class AstaSolverBridge:
    def __init__(
        self,
        backend: AstaSearchBackend,
        *,
        max_results: int = 50,
    ) -> None:
        if not 1 <= max_results <= 250:
            raise ValueError("max_results must be between 1 and 250")
        self.backend = backend
        self.max_results = max_results

    async def solve(self, task: AstaPublicTask) -> AstaCompletion:
        if type(task) is not AstaPublicTask:
            raise TypeError("AstaSolverBridge accepts AstaPublicTask only")
        candidates = await self.backend.search(task)
        return build_astabench_completion(
            task,
            candidates,
            max_results=self.max_results,
        )

    async def solve_json(self, task: AstaPublicTask) -> str:
        completion = await self.solve(task)
        return completion.model_dump_json()


def _has_corpus_id(candidate: PaperCandidate) -> bool:
    return any(
        provenance.provider_work_id.casefold().startswith("corpusid:")
        and provenance.provider_work_id.partition(":")[2].isdigit()
        for provenance in candidate.provenance
    )


def _stable_semantic_scholar_identifier(candidate: PaperCandidate) -> str | None:
    if candidate.doi:
        return f"DOI:{candidate.doi}"
    if candidate.arxiv_id:
        return f"ARXIV:{candidate.arxiv_id}"
    if candidate.pmid:
        return f"PMID:{candidate.pmid}"
    return None
