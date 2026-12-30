import asyncio
from collections.abc import Awaitable, Callable
from contextlib import nullcontext

import httpx

from paper_search.config import Settings
from paper_search.literature.sources import LiteratureQuery, LiteratureSourceError, SourcePaper
from paper_search.orchestration.budget import (
    ApiCallLedger,
    AsyncRateGate,
    BudgetExhausted,
)

_FIELDS = (
    "paperId,corpusId,externalIds,title,authors,year,venue,abstract,url,"
    "openAccessPdf,citationCount,publicationVenue"
)


class SemanticScholarSource:
    name = "semantic_scholar"

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        rate_gate: AsyncRateGate | None = None,
        retry_backoff_seconds: float = 2.0,
        max_attempts: int | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.settings = settings
        self.client: httpx.AsyncClient | None = None
        self.transport = transport
        self.rate_gate = rate_gate or AsyncRateGate(
            2.0 if settings.semantic_scholar_api_key else 0.0
        )
        self.retry_backoff_seconds = retry_backoff_seconds
        self.max_attempts = max_attempts
        self.sleep = sleep

    @property
    def request_attempt_limit(self) -> int:
        return self.max_attempts or (3 if self.settings.semantic_scholar_api_key else 2)

    async def search(
        self,
        query: LiteratureQuery,
        *,
        ledger: ApiCallLedger | None = None,
    ) -> list[SourcePaper]:
        params: dict[str, str | int] = {
            "query": query.query.replace("-", " "),
            "fields": _FIELDS,
        }
        year_to = query.year_to
        if query.published_before is not None:
            year_to = min(
                year_to or query.published_before.year,
                query.published_before.year,
            )
        if query.year_from is not None or year_to is not None:
            params["year"] = (
                f"{query.year_from or ''}-{year_to or ''}"
            )
        if not query.title_match:
            params["limit"] = min(query.limit, 100)
            if query.venues:
                params["venue"] = ",".join(query.venues)
        endpoint = self.settings.semantic_scholar_url
        if query.title_match:
            endpoint = f"{endpoint.rstrip('/')}/match"
        timeout = httpx.Timeout(
            connect=self.settings.connect_timeout_seconds,
            read=self.settings.read_timeout_seconds,
            write=self.settings.read_timeout_seconds,
            pool=self.settings.connect_timeout_seconds,
        )
        headers = (
            {"x-api-key": self.settings.semantic_scholar_api_key}
            if self.settings.semantic_scholar_api_key
            else {}
        )
        async with nullcontext(self.client) if self.client and self.transport is None else httpx.AsyncClient(
            transport=self.transport,
            timeout=timeout,
            trust_env=False,
        ) as client:
            response = await self._request(
                client,
                endpoint,
                params,
                ledger=ledger,
                headers=headers,
                not_found_is_empty=query.title_match,
            )
        if response.status_code == 404:
            return []
        try:
            payload = response.json()
        except ValueError:
            raise LiteratureSourceError(
                "INVALID_PROVIDER_RESPONSE", "Semantic Scholar returned an invalid response"
            ) from None
        if query.title_match:
            paper = self._normalize(payload) if isinstance(payload, dict) else None
            return [paper] if paper is not None else []
        if (
            isinstance(payload, dict)
            and payload.get("total") == 0
            and "data" not in payload
        ):
            return []
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            provider_code = str(payload.get("code")) if isinstance(payload, dict) else ""
            provider_message = (
                str(payload.get("message")).casefold()
                if isinstance(payload, dict)
                else ""
            )
            if provider_code == "429" or "too many requests" in provider_message:
                raise LiteratureSourceError(
                    "SOURCE_UNAVAILABLE",
                    "Semantic Scholar is rate limited",
                )
            raise LiteratureSourceError(
                "INVALID_PROVIDER_RESPONSE", "Semantic Scholar returned an invalid response"
            )
        items = payload["data"]
        papers = (self._normalize(item) for item in items if isinstance(item, dict))
        return [paper for paper in papers if paper is not None]

    async def _request(
        self,
        client: httpx.AsyncClient,
        endpoint: str,
        params: dict[str, str | int],
        *,
        ledger: ApiCallLedger | None = None,
        headers: dict[str, str] | None = None,
        not_found_is_empty: bool = False,
    ) -> httpx.Response:
        max_attempts = self.request_attempt_limit
        for attempt in range(max_attempts):
            try:
                await self.rate_gate.wait(
                    before_start=ledger.reserve if ledger is not None else None
                )
            except BudgetExhausted as error:
                raise LiteratureSourceError(
                    "API_BUDGET_EXHAUSTED", "Semantic Scholar request budget exhausted"
                ) from error
            try:
                response = await client.get(endpoint, params=params, headers=headers)
            except httpx.RequestError as error:
                if attempt < max_attempts - 1:
                    continue
                raise LiteratureSourceError(
                    "SOURCE_UNAVAILABLE", "Semantic Scholar is unavailable"
                ) from error
            if response.status_code == 429 or response.status_code >= 500:
                if attempt < max_attempts - 1:
                    delay = self.retry_backoff_seconds * (attempt + 1)
                    # Skip only a rate-limited retry once other sources satisfy the full request.
                    if response.status_code == 429 and ledger is not None and ledger.stop_retries is not None:
                        try:
                            await asyncio.wait_for(ledger.stop_retries.wait(), timeout=delay)
                        except TimeoutError:
                            pass
                        else:
                            raise LiteratureSourceError(
                                "SOURCE_UNAVAILABLE", "Semantic Scholar is rate limited"
                            )
                    else:
                        await self.sleep(delay)
                    continue
                raise LiteratureSourceError("SOURCE_UNAVAILABLE", "Semantic Scholar is unavailable")
            if response.status_code == 404 and not_found_is_empty:
                return response
            if response.is_error:
                raise LiteratureSourceError("SOURCE_REQUEST_FAILED", "Semantic Scholar rejected the query")
            return response
        raise AssertionError("unreachable")

    @staticmethod
    def _normalize(item: dict[str, object]) -> SourcePaper | None:
        paper_id = item.get("paperId")
        source_url = item.get("url")
        title = item.get("title")
        if not isinstance(paper_id, str) or not paper_id:
            return None
        if not isinstance(source_url, str) or not source_url:
            return None
        if not isinstance(title, str) or not title:
            return None

        corpus_id = item.get("corpusId")
        provider_work_id = (
            f"CorpusID:{corpus_id}" if isinstance(corpus_id, int | str) else paper_id
        )
        external_ids = item.get("externalIds")
        identifiers = external_ids if isinstance(external_ids, dict) else {}
        doi = identifiers.get("DOI")
        arxiv_id = identifiers.get("ArXiv")
        authors_value = item.get("authors")
        author_items = authors_value if isinstance(authors_value, list) else []
        authors = tuple(
            name
            for author in author_items
            if isinstance(author, dict)
            if isinstance((name := author.get("name")), str) and name
        )
        open_access_pdf = item.get("openAccessPdf")
        landing_url = open_access_pdf.get("url") if isinstance(open_access_pdf, dict) else None

        return SourcePaper(
            provider="semantic_scholar",
            provider_work_id=provider_work_id,
            title=title,
            authors=authors,
            year=item.get("year") if isinstance(item.get("year"), int) else None,
            venue_type=(
                item["publicationVenue"].get("type")
                if isinstance(item.get("publicationVenue"), dict)
                else None
            ),
            venue=item.get("venue") if isinstance(item.get("venue"), str) else None,
            abstract=item.get("abstract") if isinstance(item.get("abstract"), str) else None,
            doi=doi.casefold() if isinstance(doi, str) and doi else None,
            arxiv_id=arxiv_id if isinstance(arxiv_id, str) and arxiv_id else None,
            source_url=source_url,
            landing_url=landing_url if isinstance(landing_url, str) and landing_url else None,
            citation_count=(item["citationCount"] if isinstance(item.get("citationCount"), int) else None),
        )
