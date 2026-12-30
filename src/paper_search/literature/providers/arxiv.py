import asyncio
import re
import xml.etree.ElementTree as ET
from contextlib import nullcontext
from html.parser import HTMLParser
from urllib.parse import urlparse

import httpx

from paper_search.config import Settings
from paper_search.literature.candidate_pool import normalize_arxiv_id, normalize_title
from paper_search.literature.sources import LiteratureQuery, LiteratureSourceError, SourcePaper
from paper_search.orchestration.budget import ApiCallLedger, AsyncRateGate, BudgetExhausted

_ATOM = "{http://www.w3.org/2005/Atom}"
_ARXIV = "{http://arxiv.org/schemas/atom}"


def _text(element: ET.Element, tag: str) -> str | None:
    value = element.findtext(tag)
    if not value:
        return None
    normalized = " ".join(value.split())
    return normalized or None


def _arxiv_identifier(source_url: str) -> tuple[str, str] | None:
    parsed = urlparse(source_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    marker = "/abs/"
    if marker not in parsed.path:
        return None
    raw_id = parsed.path.split(marker, 1)[1].strip("/")
    if not raw_id:
        return None
    return re.sub(r"v\d+$", "", raw_id), f"https://arxiv.org/abs/{raw_id}"


class _CitationMetadata(HTMLParser):
    def __init__(self):
        super().__init__()
        self.values = {}

    def handle_starttag(self, tag, attrs):
        if tag == "meta":
            values = dict(attrs)
            self.values[values.get("name")] = values.get("content") or ""


class ArxivSource:
    name = "arxiv"

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        rate_gate: AsyncRateGate | None = None,
    ) -> None:
        self.settings = settings
        self.transport = transport
        self.client: httpx.AsyncClient | None = None
        self.rate_gate = rate_gate or AsyncRateGate(3.0)

    async def abstract_by_id(self, paper_id: str, title: str, *, ledger=None) -> str | None:
        if not re.fullmatch(r"\d{4}\.\d{4,5}", paper_id):
            return None
        try:
            async with asyncio.timeout(2.4):
                await self.rate_gate.wait(before_start=ledger.reserve if ledger else None)
                async with httpx.AsyncClient(transport=self.transport, trust_env=False) as client:
                    response = await client.get(f"https://arxiv.org/abs/{paper_id}")
        except (TimeoutError, httpx.RequestError, BudgetExhausted):
            return None
        if not response.is_success:
            return None
        parser = _CitationMetadata()
        parser.feed(response.text.partition("</head>")[0])
        meta = parser.values
        if normalize_arxiv_id(meta.get("citation_arxiv_id")) != paper_id:
            return None
        if normalize_title(meta.get("citation_title", "")) != normalize_title(title):
            return None
        return " ".join(meta.get("citation_abstract", "").split()) or None

    async def search(
        self,
        query: LiteratureQuery,
        *,
        ledger: ApiCallLedger | None = None,
    ) -> list[SourcePaper]:
        search_query = f"all:{query.query}"
        if query.published_before is not None:
            cutoff = query.published_before.strftime("%Y%m%d%H%M")
            search_query += f" AND submittedDate:[199001010000 TO {cutoff}]"
        params: dict[str, str | int] = {
            "search_query": search_query,
            "start": 0,
            "max_results": min(query.limit, 100),
            "sortBy": "relevance",
        }
        timeout = httpx.Timeout(
            connect=self.settings.connect_timeout_seconds,
            read=self.settings.read_timeout_seconds,
            write=self.settings.read_timeout_seconds,
            pool=self.settings.connect_timeout_seconds,
        )
        async with nullcontext(self.client) if self.client and self.transport is None else httpx.AsyncClient(
            transport=self.transport,
            timeout=timeout,
            trust_env=False,
        ) as client:
            response = await self._request(client, params, ledger=ledger)
        try:
            root = ET.fromstring(response.content)
        except ET.ParseError:
            raise LiteratureSourceError(
                "INVALID_PROVIDER_RESPONSE", "arXiv returned an invalid response"
            ) from None
        if root.tag != f"{_ATOM}feed":
            raise LiteratureSourceError(
                "INVALID_PROVIDER_RESPONSE", "arXiv returned an invalid response"
            )
        return [
            paper
            for entry in root.findall(f"{_ATOM}entry")
            if (paper := self._normalize(entry)) is not None
        ]

    async def lookup_ids(
        self,
        arxiv_ids: tuple[str, ...],
        *,
        ledger: ApiCallLedger | None = None,
    ) -> list[SourcePaper]:
        if not arxiv_ids:
            return []
        params: dict[str, str | int] = {
            "id_list": ",".join(dict.fromkeys(arxiv_ids)),
            "max_results": len(dict.fromkeys(arxiv_ids)),
        }
        timeout = httpx.Timeout(
            connect=self.settings.connect_timeout_seconds,
            read=self.settings.read_timeout_seconds,
            write=self.settings.read_timeout_seconds,
            pool=self.settings.connect_timeout_seconds,
        )
        async with httpx.AsyncClient(
            transport=self.transport,
            timeout=timeout,
            trust_env=False,
        ) as client:
            response = await self._request(client, params, ledger=ledger)
        try:
            root = ET.fromstring(response.content)
        except ET.ParseError:
            raise LiteratureSourceError(
                "INVALID_PROVIDER_RESPONSE",
                "arXiv returned an invalid response",
            ) from None
        return [
            paper
            for entry in root.findall(f"{_ATOM}entry")
            if (paper := self._normalize(entry)) is not None
        ]

    async def _request(
        self,
        client: httpx.AsyncClient,
        params: dict[str, str | int],
        *,
        ledger: ApiCallLedger | None = None,
    ) -> httpx.Response:
        for attempt in range(2):
            try:
                await self.rate_gate.wait(before_start=ledger.reserve if ledger is not None else None)
            except BudgetExhausted as error:
                raise LiteratureSourceError(
                    "API_BUDGET_EXHAUSTED", "arXiv request budget exhausted"
                ) from error
            try:
                response = await client.get(self.settings.arxiv_url, params=params)
            except httpx.RequestError as error:
                if attempt == 0:
                    continue
                raise LiteratureSourceError("SOURCE_UNAVAILABLE", "arXiv is unavailable") from error
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == 0:
                    continue
                raise LiteratureSourceError("SOURCE_UNAVAILABLE", "arXiv is unavailable")
            if response.is_error:
                raise LiteratureSourceError("SOURCE_REQUEST_FAILED", "arXiv rejected the query")
            return response
        raise AssertionError("unreachable")

    @staticmethod
    def _normalize(entry: ET.Element) -> SourcePaper | None:
        source_id = _text(entry, f"{_ATOM}id")
        title = _text(entry, f"{_ATOM}title")
        if source_id is None or title is None:
            return None
        identifiers = _arxiv_identifier(source_id)
        if identifiers is None:
            return None
        arxiv_id, source_url = identifiers
        authors = tuple(
            name
            for author in entry.findall(f"{_ATOM}author")
            if (name := _text(author, f"{_ATOM}name")) is not None
        )
        published = _text(entry, f"{_ATOM}published")
        year = int(published[:4]) if published is not None and published[:4].isdigit() else None
        doi = _text(entry, f"{_ARXIV}doi")
        return SourcePaper(
            provider="arxiv",
            provider_work_id=arxiv_id,
            title=title,
            authors=authors,
            year=year,
            venue=_text(entry, f"{_ARXIV}journal_ref"),
            abstract=_text(entry, f"{_ATOM}summary"),
            doi=doi.casefold() if doi is not None else None,
            arxiv_id=arxiv_id,
            source_url=source_url,
            landing_url=source_url,
        )
