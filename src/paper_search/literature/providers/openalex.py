import re
from urllib.parse import urlparse

import httpx

from paper_search.config import Settings
from paper_search.literature.sources import LiteratureQuery, LiteratureSourceError, SourcePaper
from paper_search.orchestration.budget import ApiCallLedger, BudgetExhausted


def _abstract(value: object) -> str | None:
    if not isinstance(value, dict):
        return None
    positioned: list[tuple[int, str]] = []
    for word, positions in value.items():
        if not isinstance(word, str) or not isinstance(positions, list):
            continue
        positioned.extend((position, word) for position in positions if isinstance(position, int))
    return " ".join(word for _, word in sorted(positioned)) or None


def _arxiv_id(item: dict[str, object]) -> str | None:
    locations = item.get("locations")
    if not isinstance(locations, list):
        primary = item.get("primary_location")
        locations = [primary] if isinstance(primary, dict) else []
    for location in locations:
        if not isinstance(location, dict):
            continue
        location_id = location.get("id")
        if isinstance(location_id, str) and "arxiv.org:" in location_id.casefold():
            return re.sub(r"v\d+$", "", location_id.rsplit(":", 1)[-1])
        if isinstance(location_id, str) and "10.48550/arxiv." in location_id.casefold():
            return re.sub(r"v\d+$", "", location_id.casefold().rsplit("arxiv.", 1)[-1])
        for key in ("landing_page_url", "pdf_url"):
            value = location.get(key)
            if not isinstance(value, str):
                continue
            parsed = urlparse(value)
            if parsed.netloc.casefold() not in {"arxiv.org", "export.arxiv.org"}:
                continue
            path = parsed.path
            match = re.search(r"/(?:abs|pdf)/([^/]+?)(?:\.pdf)?$", path, re.IGNORECASE)
            if match:
                return re.sub(r"v\d+$", "", match.group(1))
    return None


class OpenAlexSource:
    name = "openalex"

    def __init__(self, settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.settings = settings
        self.transport = transport

    async def search(
        self,
        query: LiteratureQuery,
        *,
        ledger: ApiCallLedger | None = None,
    ) -> list[SourcePaper]:
        query_text = query.query.replace("*", " ").replace("?", " ").strip()
        params: dict[str, str | int] = {"per-page": query.limit}
        if self.settings.openalex_api_key:
            params["api_key"] = self.settings.openalex_api_key
        filters: list[str] = []
        if query.title_match:
            filters.append(f"title.search:{query_text}")
            params["sort"] = "cited_by_count:desc"
        else:
            params["search"] = query_text
        if query.year_from is not None:
            filters.append(f"from_publication_date:{query.year_from}-01-01")
        if query.published_before is not None:
            filters.append(
                f"to_publication_date:{query.published_before.isoformat()}"
            )
        elif query.year_to is not None:
            filters.append(f"to_publication_date:{query.year_to}-12-31")
        if query.publication_types:
            provider_types = tuple(
                "article" if value == "journal" else value
                for value in query.publication_types
            )
            filters.append(f"type:{'|'.join(provider_types)}")
        if filters:
            params["filter"] = ",".join(filters)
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
        payload = response.json()
        results = payload.get("results", []) if isinstance(payload, dict) else []
        return [self._normalize(item) for item in results if isinstance(item, dict) and item.get("title")]

    async def _request(
        self,
        client: httpx.AsyncClient,
        params: dict[str, str | int],
        *,
        ledger: ApiCallLedger | None = None,
    ) -> httpx.Response:
        for attempt in range(2):
            if ledger is not None:
                try:
                    await ledger.reserve()
                except BudgetExhausted as error:
                    raise LiteratureSourceError(
                        "API_BUDGET_EXHAUSTED", "OpenAlex request budget exhausted"
                    ) from error
            try:
                response = await client.get(self.settings.openalex_url, params=params)
            except httpx.RequestError as error:
                if attempt == 0:
                    continue
                raise LiteratureSourceError("SOURCE_UNAVAILABLE", "OpenAlex is unavailable") from error
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == 0:
                    continue
                raise LiteratureSourceError("SOURCE_UNAVAILABLE", "OpenAlex is unavailable")
            if response.is_error:
                raise LiteratureSourceError("SOURCE_REQUEST_FAILED", "OpenAlex rejected the query")
            return response
        raise AssertionError("unreachable")

    @staticmethod
    def _normalize(item: dict[str, object]) -> SourcePaper:
        raw_id = item.get("id")
        provider_work_id = raw_id.rstrip("/").rsplit("/", 1)[-1] if isinstance(raw_id, str) else "unknown"
        doi = item.get("doi")
        normalized_doi = None
        if isinstance(doi, str) and doi:
            normalized_doi = doi.casefold().removeprefix("https://doi.org/")
        authorships = item.get("authorships")
        authors: list[str] = []
        if isinstance(authorships, list):
            for authorship in authorships:
                author = authorship.get("author") if isinstance(authorship, dict) else None
                name = author.get("display_name") if isinstance(author, dict) else None
                if isinstance(name, str) and name:
                    authors.append(name)
        primary = item.get("primary_location")
        primary_location = primary if isinstance(primary, dict) else {}
        source = primary_location.get("source")
        venue = source.get("display_name") if isinstance(source, dict) else None
        best = item.get("best_oa_location")
        best_location = best if isinstance(best, dict) else {}
        landing_url = best_location.get("landing_page_url") or primary_location.get("landing_page_url")
        source_url = raw_id if isinstance(raw_id, str) else landing_url
        if not isinstance(source_url, str) or not source_url:
            source_url = "https://openalex.org"
        return SourcePaper(
            provider="openalex",
            provider_work_id=provider_work_id,
            title=str(item.get("title")),
            authors=tuple(authors),
            year=item.get("publication_year") if isinstance(item.get("publication_year"), int) else None,
            venue=venue if isinstance(venue, str) else None,
            abstract=_abstract(item.get("abstract_inverted_index")),
            doi=normalized_doi,
            arxiv_id=_arxiv_id(item),
            source_url=source_url,
            openalex_id=provider_work_id if isinstance(raw_id, str) and raw_id else None,
            landing_url=landing_url if isinstance(landing_url, str) else None,
            license=best_location.get("license") if isinstance(best_location.get("license"), str) else None,
            citation_count=(
                item["cited_by_count"]
                if isinstance(item.get("cited_by_count"), int)
                else None
            ),
        )
