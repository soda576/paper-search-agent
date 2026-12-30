from html.parser import HTMLParser
from urllib.parse import quote

import httpx

from paper_search.config import Settings
from paper_search.literature.sources import LiteratureQuery, LiteratureSourceError, SourcePaper
from paper_search.orchestration.budget import ApiCallLedger, BudgetExhausted


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def _plain_text(value: object) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    parser = _TextExtractor()
    parser.feed(value)
    text = " ".join("".join(parser.parts).split())
    return text or None


def _first_string(value: object) -> str | None:
    if isinstance(value, list) and value and isinstance(value[0], str):
        return value[0]
    return value if isinstance(value, str) else None


def _year(item: dict[str, object]) -> int | None:
    for key in ("published", "published-print", "published-online", "issued"):
        date = item.get(key)
        parts = date.get("date-parts") if isinstance(date, dict) else None
        if isinstance(parts, list) and parts and isinstance(parts[0], list) and parts[0]:
            value = parts[0][0]
            if isinstance(value, int):
                return value
    return None


def _license(item: dict[str, object]) -> str | None:
    licenses = item.get("license")
    if not isinstance(licenses, list):
        return None
    for entry in licenses:
        url = entry.get("URL") if isinstance(entry, dict) else None
        if not isinstance(url, str):
            continue
        lowered = url.casefold()
        if "creativecommons.org/licenses/by-sa/" in lowered:
            return "cc-by-sa"
        if "creativecommons.org/licenses/by/" in lowered:
            return "cc-by"
        if "creativecommons.org/publicdomain/zero/" in lowered:
            return "cc0"
    return None


class CrossrefSource:
    name = "crossref"

    def __init__(self, settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.settings = settings
        self.transport = transport

    async def search(
        self,
        query: LiteratureQuery,
        *,
        ledger: ApiCallLedger | None = None,
    ) -> list[SourcePaper]:
        params: dict[str, str | int] = {"query.bibliographic": query.query, "rows": query.limit}
        if query.quick_web:
            params["select"] = "DOI,title,author,published,type,container-title,abstract,URL"
        if query.venues:
            params["query.container-title"] = " ".join(query.venues)
        if query.authors:
            params["query.author"] = " ".join(query.authors)
        filters: list[str] = []
        if query.year_from is not None:
            filters.append(f"from-pub-date:{query.year_from}-01-01")
        if query.published_before is not None:
            filters.append(
                f"until-pub-date:{query.published_before.isoformat()}"
            )
        elif query.year_to is not None:
            filters.append(f"until-pub-date:{query.year_to}-12-31")
        if query.publication_types:
            filters.extend(
                f"type:{'journal-article' if value == 'journal' else value}"
                for value in query.publication_types
            )
        if filters:
            params["filter"] = ",".join(filters)
        timeout = httpx.Timeout(
            connect=self.settings.connect_timeout_seconds,
            read=self.settings.read_timeout_seconds,
            write=self.settings.read_timeout_seconds,
            pool=self.settings.connect_timeout_seconds,
        )
        headers = {"User-Agent": self.settings.user_agent}
        async with httpx.AsyncClient(transport=self.transport, timeout=timeout, headers=headers) as client:
            response = await self._request(client, params, ledger=ledger)
        payload = response.json()
        message = payload.get("message", {}) if isinstance(payload, dict) else {}
        items = message.get("items", []) if isinstance(message, dict) else []
        return [self._normalize(item) for item in items if isinstance(item, dict) and item.get("title")]

    async def _request(
        self,
        client: httpx.AsyncClient,
        params: dict[str, str | int],
        *,
        ledger: ApiCallLedger | None = None,
        doi: str | None = None,
    ) -> httpx.Response:
        for attempt in range(2):
            if ledger is not None:
                try:
                    await ledger.reserve()
                except BudgetExhausted as error:
                    raise LiteratureSourceError(
                        "API_BUDGET_EXHAUSTED", "Crossref request budget exhausted"
                    ) from error
            try:
                url = self.settings.crossref_url
                if doi is not None:
                    url = f"{url.rstrip('/')}/{quote(doi, safe='/')}"
                response = await client.get(url, params=params)
            except httpx.RequestError as error:
                if attempt == 0:
                    continue
                raise LiteratureSourceError("SOURCE_UNAVAILABLE", "Crossref is unavailable") from error
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == 0:
                    continue
                raise LiteratureSourceError("SOURCE_UNAVAILABLE", "Crossref is unavailable")
            if response.is_error and not (doi is not None and response.status_code == 404):
                raise LiteratureSourceError("SOURCE_REQUEST_FAILED", "Crossref rejected the query")
            return response
        raise AssertionError("unreachable")

    async def lookup_doi(
        self, doi: str, *, ledger: ApiCallLedger | None = None
    ) -> list[SourcePaper]:
        async with httpx.AsyncClient(
            transport=self.transport,
            headers={"User-Agent": self.settings.user_agent},
        ) as client:
            response = await self._request(client, {}, ledger=ledger, doi=doi)
        if response.status_code == 404:
            return []
        payload = response.json()
        item = payload.get("message") if isinstance(payload, dict) else None
        return [self._normalize(item)] if isinstance(item, dict) and item.get("title") else []

    @staticmethod
    def _normalize(item: dict[str, object]) -> SourcePaper:
        doi = item.get("DOI")
        normalized_doi = doi.casefold() if isinstance(doi, str) and doi else None
        authors_value = item.get("author")
        authors: list[str] = []
        if isinstance(authors_value, list):
            for author in authors_value:
                if not isinstance(author, dict):
                    continue
                name_parts = (author.get("given"), author.get("family"))
                name = " ".join(part for part in name_parts if isinstance(part, str) and part)
                if name:
                    authors.append(name)
        source_url = item.get("URL")
        if not isinstance(source_url, str) or not source_url:
            source_url = f"https://doi.org/{normalized_doi}" if normalized_doi else "https://api.crossref.org/works"
        return SourcePaper(
            provider="crossref",
            provider_work_id=doi if isinstance(doi, str) and doi else source_url,
            title=_first_string(item.get("title")) or "Untitled",
            authors=tuple(authors),
            year=_year(item),
            venue_type={"journal-article": "journal", "proceedings-article": "conference"}.get(
                item.get("type")
            ),
            venue=_first_string(item.get("container-title")),
            abstract=_plain_text(item.get("abstract")),
            doi=normalized_doi,
            source_url=source_url,
            landing_url=source_url,
            license=_license(item),
            citation_count=(
                item["is-referenced-by-count"]
                if isinstance(item.get("is-referenced-by-count"), int)
                else None
            ),
        )
