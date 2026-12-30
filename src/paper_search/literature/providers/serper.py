import asyncio
import re
from contextlib import nullcontext
from typing import Protocol
from urllib.parse import unquote, urlparse

import httpx

from paper_search.config import Settings
from paper_search.literature.sources import (
    LiteratureQuery,
    LiteratureSourceError,
    SourcePaper,
)
from paper_search.orchestration.budget import ApiCallLedger, BudgetExhausted

_TRUSTED_HOSTS = (
    "arxiv.org",
    "doi.org",
    "semanticscholar.org",
    "pubmed.ncbi.nlm.nih.gov",
    "dl.acm.org",
    "ieeexplore.ieee.org",
    "link.springer.com",
    "sciencedirect.com",
    "nature.com",
    "academic.oup.com",
    "aclanthology.org",
)
_SITE_QUERY = "site:arxiv.org"
_SCHOLARLY_SITES = (
    "(site:arxiv.org OR site:aclanthology.org OR site:pubmed.ncbi.nlm.nih.gov "
    "OR site:dl.acm.org OR site:ieeexplore.ieee.org)"
)
_DOI_PATTERN = re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.IGNORECASE)
_ARXIV_PATTERN = re.compile(
    r"(?:arxiv\.org/(?:abs|html|pdf)/|arxiv:)(\d{4}\.\d{4,5})(?:v\d+)?",
    re.IGNORECASE,
)
_YEAR_PATTERN = re.compile(r"\b((?:19|20)\d{2})\b")


class ArxivHydrator(Protocol):
    async def lookup_ids(
        self,
        arxiv_ids: tuple[str, ...],
        *,
        ledger: ApiCallLedger | None = None,
    ) -> list[SourcePaper]: ...


class SerperSource:
    name = "serper"

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        hydrator: ArxivHydrator | None = None,
    ) -> None:
        if not settings.serper_api_key:
            raise ValueError("SERPER_API_KEY is required")
        self.settings = settings
        self.transport = transport
        self.client: httpx.AsyncClient | None = None
        self.hydrator = hydrator

    async def search(
        self,
        query: LiteratureQuery,
        *,
        ledger: ApiCallLedger | None = None,
    ) -> list[SourcePaper]:
        timeout = httpx.Timeout(
            connect=self.settings.connect_timeout_seconds,
            read=self.settings.read_timeout_seconds,
            write=self.settings.read_timeout_seconds,
            pool=self.settings.connect_timeout_seconds,
        )
        papers: list[SourcePaper] = []
        seen_work_ids: set[str] = set()
        async with nullcontext(self.client) if self.client and self.transport is None else httpx.AsyncClient(
            transport=self.transport,
            timeout=timeout,
            trust_env=False,
        ) as client:
            page_limit = 1 if query.quick_web else self.settings.serper_max_pages
            for page in range(1, page_limit + 1):
                if len(papers) >= query.limit:
                    break
                if not await self._reserve_page(ledger, first_page=page == 1):
                    break
                requested_count = min(
                    query.limit - len(papers),
                    self.settings.serper_result_limit,
                )
                try:
                    organic = await self._request_page(
                        client,
                        query,
                        page=page,
                        requested_count=requested_count,
                    )
                except LiteratureSourceError:
                    if not papers:
                        raise
                    break
                for item in organic:
                    if not isinstance(item, dict):
                        continue
                    paper = self._normalize(item, infer_year=not query.quick_web)
                    if paper is None:
                        continue
                    work_id = paper.provider_work_id.casefold()
                    if work_id in seen_work_ids:
                        continue
                    seen_work_ids.add(work_id)
                    papers.append(paper)
                    if len(papers) >= query.limit:
                        break
                if len(organic) < requested_count:
                    break
        arxiv_ids = tuple(
            paper.arxiv_id
            for paper in papers
            if paper.arxiv_id is not None
        )
        if self.hydrator is not None and arxiv_ids and not query.quick_web:
            try:
                hydrated = await self.hydrator.lookup_ids(
                    arxiv_ids,
                    ledger=ledger,
                )
            except LiteratureSourceError:
                hydrated = []
            papers.extend(hydrated)
        return papers

    @staticmethod
    async def _reserve_page(
        ledger: ApiCallLedger | None,
        *,
        first_page: bool,
    ) -> bool:
        if ledger is None:
            return True
        try:
            await ledger.reserve()
        except BudgetExhausted as error:
            if not first_page:
                return False
            raise LiteratureSourceError(
                "API_BUDGET_EXHAUSTED",
                "Serper request budget exhausted",
            ) from error
        return True

    async def _request_page(
        self,
        client: httpx.AsyncClient,
        query: LiteratureQuery,
        *,
        page: int,
        requested_count: int,
    ) -> list[object]:
        response = None
        for attempt in range(2):
            try:
                response = await client.post(
                    self.settings.serper_url,
                    headers={
                        "X-API-KEY": self.settings.serper_api_key,
                        "Content-Type": "application/json",
                    },
                    json={
                        "q": self._search_text(query),
                        "num": requested_count,
                        "page": page,
                    },
                )
                break
            except httpx.RequestError as error:
                if attempt == 1:
                    raise LiteratureSourceError(
                        "SOURCE_UNAVAILABLE",
                        "Serper is unavailable",
                    ) from error
                await asyncio.sleep(0.5)
        assert response is not None
        if response.status_code == 429:
            raise LiteratureSourceError(
                "SOURCE_RATE_LIMITED",
                "Serper rate limit reached",
            )
        if response.is_error:
            raise LiteratureSourceError(
                "SOURCE_REQUEST_FAILED",
                "Serper rejected the query",
            )
        try:
            body = response.json()
        except ValueError:
            raise LiteratureSourceError(
                "INVALID_PROVIDER_RESPONSE",
                "Serper returned invalid JSON",
            ) from None
        organic = body.get("organic") if isinstance(body, dict) else None
        if not isinstance(organic, list):
            raise LiteratureSourceError(
                "INVALID_PROVIDER_RESPONSE",
                "Serper response does not contain organic results",
            )
        return organic

    @staticmethod
    def _search_text(query: LiteratureQuery) -> str:
        text = f'"{query.query}"' if query.title_match else query.query
        parts = [text, _SCHOLARLY_SITES if query.quick_web else _SITE_QUERY]
        if query.published_before is not None:
            parts.append(f"before:{query.published_before.isoformat()}")
        elif query.year_to is not None:
            parts.append(f"before:{query.year_to + 1}-01-01")
        if query.year_from is not None:
            parts.append(f"after:{query.year_from - 1}-12-31")
        return " ".join(parts)

    @staticmethod
    def _normalize(item: dict[str, object], *, infer_year: bool = True) -> SourcePaper | None:
        title = item.get("title")
        link = item.get("link")
        if not isinstance(title, str) or not title.strip():
            return None
        if not isinstance(link, str) or not SerperSource._trusted_url(link):
            return None
        decoded = unquote(link)
        doi_match = _DOI_PATTERN.search(decoded)
        doi = doi_match.group(0).rstrip(".,;)").casefold() if doi_match else None
        arxiv_match = _ARXIV_PATTERN.search(decoded)
        arxiv_id = arxiv_match.group(1).casefold() if arxiv_match else None
        parsed = urlparse(link)
        pmid = (
            parsed.path.strip("/").split("/", 1)[0]
            if parsed.hostname == "pubmed.ncbi.nlm.nih.gov"
            else None
        )
        if pmid is not None and not pmid.isdigit():
            pmid = None
        snippet = item.get("snippet")
        year_match = _YEAR_PATTERN.search(
            f"{title} {snippet if isinstance(snippet, str) else ''}"
        )
        return SourcePaper(
            provider="serper",
            provider_work_id=doi or arxiv_id or pmid or link,
            title=" ".join(title.split()),
            authors=(),
            year=int(year_match.group(1)) if year_match and infer_year else None,
            venue=None,
            abstract=None,
            doi=doi,
            arxiv_id=arxiv_id,
            pmid=pmid,
            source_url=link,
            landing_url=link,
        )

    @staticmethod
    def _trusted_url(value: str) -> bool:
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"}:
            return False
        hostname = (parsed.hostname or "").casefold()
        return any(
            hostname == trusted or hostname.endswith(f".{trusted}")
            for trusted in _TRUSTED_HOSTS
        )
