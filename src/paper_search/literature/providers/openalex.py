import re
from contextlib import nullcontext
from dataclasses import replace
from time import monotonic
from urllib.parse import urlparse

import httpx

from paper_search.config import Settings
from paper_search.literature.sources import LiteratureQuery, LiteratureSourceError, SourcePaper
from paper_search.orchestration.budget import ApiCallLedger, BudgetExhausted

_WORK_FIELDS = (
    "id,title,doi,authorships,publication_year,primary_location,best_oa_location,"
    "locations,abstract_inverted_index,cited_by_count"
)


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
        self.client: httpx.AsyncClient | None = None
        self._venue_ids: dict[str, str] = {}
        self._retry_at = 0.0

    @property
    def rate_limited(self) -> bool:
        return monotonic() < self._retry_at

    def defer(self, retry_after: str) -> None:
        if retry_after.isdigit():
            self._retry_at = max(self._retry_at, monotonic() + int(retry_after))

    async def search(
        self,
        query: LiteratureQuery,
        *,
        ledger: ApiCallLedger | None = None,
    ) -> list[SourcePaper]:
        query_text = query.query.replace("*", " ").replace("?", " ").strip()
        params: dict[str, str | int] = {"per-page": query.limit, "select": _WORK_FIELDS}
        if self.settings.openalex_api_key:
            params["api_key"] = self.settings.openalex_api_key
        filters: list[str] = []
        allow_preprint = (query.include_preprints and query.year_from == query.year_to
                          and query.year_to is not None and not query.venues and not query.publication_types
                          and not query.published_before and not query.title_match)
        if query.title_match:
            filters.append(f"title.search:{query_text}")
            params["sort"] = "cited_by_count:desc"
        elif query.original_work and not re.search(r"[:,|]", query_text):
            filters.append(f"title_and_abstract.search:{query_text}")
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
            filters.append(f"to_publication_date:{query.year_to + int(allow_preprint)}-12-31")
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
        async with nullcontext(self.client) if self.client and self.transport is None else httpx.AsyncClient(
            transport=self.transport,
            timeout=timeout,
            trust_env=False,
        ) as client:
            if len(query.venues) == 1 and not query.title_match:
                venue = query.venues[0].strip()
                venue_id = await self._venue_id(client, venue, ledger)
                if venue_id:
                    filters.append(f"primary_location.source.id:{venue_id}")
                    params["filter"] = ",".join(filters)
                elif venue.casefold() not in query_text.casefold():
                    params["search"] = f"{query_text} {venue}"
            response = await self._request(client, params, ledger=ledger)
        payload = response.json()
        results = payload.get("results", []) if isinstance(payload, dict) else []
        papers = []
        for item in results:
            if not isinstance(item, dict) or not item.get("title"):
                continue
            paper = self._normalize(item)
            if allow_preprint and paper.year != query.year_to:
                # OpenAlex can group an earlier arXiv deposit under the publication year.
                match = re.fullmatch(r"(\d{2})(0[1-9]|1[0-2])\.\d{4,5}", paper.arxiv_id or "")
                if not match or 2000 + int(match[1]) != query.year_to:
                    continue
                url = f"https://arxiv.org/abs/{paper.arxiv_id}"
                paper = replace(paper, year=query.year_to, venue="arXiv", venue_type="repository",
                                doi=None, pmid=None, source_url=url, landing_url=url, license=None)
            papers.append(paper)
        return papers

    async def _venue_id(
        self, client: httpx.AsyncClient, venue: str, ledger: ApiCallLedger | None
    ) -> str | None:
        name = venue.casefold()
        if name in self._venue_ids:
            return self._venue_ids[name]
        params = {"search": venue, "per-page": 5, "select": "id,display_name"}
        if self.settings.openalex_api_key:
            params["api_key"] = self.settings.openalex_api_key
        try:
            response = await self._request(client, params, ledger=ledger,
                                           url=httpx.URL(self.settings.openalex_url).join("sources"))
        except LiteratureSourceError as error:
            if error.code == "API_BUDGET_EXHAUSTED":
                raise
            return None
        matches = {str(item.get("id", "")).rsplit("/", 1)[-1] for item in response.json().get("results", [])
                   if str(item.get("display_name", "")).casefold() == name}
        if len(matches) == 1 and re.fullmatch(r"S\d+", venue_id := matches.pop()):
            self._venue_ids[name] = venue_id
            return venue_id
        return None

    async def _request(
        self,
        client: httpx.AsyncClient,
        params: dict[str, str | int],
        *,
        ledger: ApiCallLedger | None = None,
        url: httpx.URL | None = None,
    ) -> httpx.Response:
        for attempt in range(2):
            if self.rate_limited:
                raise LiteratureSourceError("SOURCE_RATE_LIMITED", "OpenAlex is rate limited")
            if ledger is not None:
                try:
                    await ledger.reserve()
                except BudgetExhausted as error:
                    raise LiteratureSourceError(
                        "API_BUDGET_EXHAUSTED", "OpenAlex request budget exhausted"
                    ) from error
            try:
                response = await client.get(url or self.settings.openalex_url, params=params)
            except httpx.RequestError as error:
                if attempt == 0:
                    continue
                raise LiteratureSourceError("SOURCE_UNAVAILABLE", "OpenAlex is unavailable") from error
            if response.status_code == 429 and response.headers.get("retry-after"):
                self.defer(response.headers["retry-after"])
                raise LiteratureSourceError("SOURCE_RATE_LIMITED", "OpenAlex is rate limited")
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
            venue_type=source.get("type") if isinstance(source, dict) else None,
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
