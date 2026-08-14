import httpx

from paper_search.config import Settings
from paper_search.literature.sources import LiteratureQuery, LiteratureSourceError, SourcePaper
from paper_search.orchestration.budget import ApiCallLedger, AsyncRateGate, BudgetExhausted

_ERROR_KEYS = frozenset({"ERROR", "Error", "error"})


def _text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = " ".join(value.split())
    return normalized or None


def _invalid_response() -> LiteratureSourceError:
    return LiteratureSourceError("INVALID_PROVIDER_RESPONSE", "PubMed returned an invalid response")


def _json_object(response: httpx.Response) -> dict[str, object]:
    try:
        payload = response.json()
    except ValueError:
        raise _invalid_response() from None
    if not isinstance(payload, dict):
        raise _invalid_response()
    return payload


def _has_error_envelope(payload: dict[str, object]) -> bool:
    return any(key in payload for key in _ERROR_KEYS)


class PubMedSource:
    name = "pubmed"

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        rate_gate: AsyncRateGate | None = None,
    ) -> None:
        self.settings = settings
        self.transport = transport
        self.rate_gate = rate_gate or AsyncRateGate(0.1 if settings.ncbi_api_key else 1 / 3)

    async def search(
        self,
        query: LiteratureQuery,
        *,
        ledger: ApiCallLedger | None = None,
    ) -> list[SourcePaper]:
        term = query.query
        if query.published_before is not None:
            term += (
                f" AND (0001/01/01[Date - Publication] : "
                f"{query.published_before.isoformat().replace('-', '/')}[Date - Publication])"
            )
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
            esearch = await self._request(
                client,
                self.settings.pubmed_esearch_url,
                {
                    **self._common_params(),
                    "db": "pubmed",
                    "retmode": "json",
                    "retmax": min(query.limit, 100),
                    "term": term,
                },
                ledger=ledger,
            )
            ids = self._parse_esearch(esearch)
            if not ids:
                return []
            esummary = await self._request(
                client,
                self.settings.pubmed_esummary_url,
                {
                    **self._common_params(),
                    "db": "pubmed",
                    "retmode": "json",
                    "id": ",".join(ids),
                },
                ledger=ledger,
            )
        return self._parse_esummary(esummary)

    def _common_params(self) -> dict[str, str]:
        params = {"tool": self.settings.ncbi_tool}
        if self.settings.ncbi_email:
            params["email"] = self.settings.ncbi_email
        if self.settings.ncbi_api_key:
            params["api_key"] = self.settings.ncbi_api_key
        return params

    async def _request(
        self,
        client: httpx.AsyncClient,
        url: str,
        params: dict[str, str | int],
        *,
        ledger: ApiCallLedger | None,
    ) -> httpx.Response:
        try:
            await self.rate_gate.wait(before_start=ledger.reserve if ledger is not None else None)
        except BudgetExhausted as error:
            raise LiteratureSourceError(
                "API_BUDGET_EXHAUSTED", "PubMed request budget exhausted"
            ) from error
        try:
            response = await client.get(url, params=params)
        except httpx.RequestError as error:
            raise LiteratureSourceError("SOURCE_UNAVAILABLE", "PubMed is unavailable") from error
        if response.status_code == 429 or response.status_code >= 500:
            raise LiteratureSourceError("SOURCE_UNAVAILABLE", "PubMed is unavailable")
        if response.is_error:
            raise LiteratureSourceError("SOURCE_REQUEST_FAILED", "PubMed rejected the query")
        return response

    @staticmethod
    def _parse_esearch(response: httpx.Response) -> list[str]:
        payload = _json_object(response)
        result = payload.get("esearchresult")
        if (
            _has_error_envelope(payload)
            or not isinstance(result, dict)
            or _has_error_envelope(result)
            or not isinstance((ids := result.get("idlist")), list)
        ):
            raise _invalid_response()
        normalized = [_text(item) for item in ids]
        if any(identifier is None for identifier in normalized):
            raise _invalid_response()
        return [identifier for identifier in normalized if identifier is not None]

    @classmethod
    def _parse_esummary(cls, response: httpx.Response) -> list[SourcePaper]:
        payload = _json_object(response)
        result = payload.get("result")
        if (
            _has_error_envelope(payload)
            or not isinstance(result, dict)
            or _has_error_envelope(result)
            or not isinstance((uids := result.get("uids")), list)
        ):
            raise _invalid_response()
        papers = []
        for uid in uids:
            if not isinstance(uid, str) or not uid:
                raise _invalid_response()
            record = result.get(uid)
            if not isinstance(record, dict):
                raise _invalid_response()
            if not isinstance(record.get("uid"), str) or record["uid"] != uid:
                raise _invalid_response()
            if (paper := cls._normalize(record, pmid=uid)) is not None:
                papers.append(paper)
        return papers

    @staticmethod
    def _normalize(item: object, *, pmid: str) -> SourcePaper | None:
        if not isinstance(item, dict):
            return None
        title = _text(item.get("title"))
        if title is None:
            return None
        authors_value = item.get("authors")
        author_items = authors_value if isinstance(authors_value, list) else []
        authors = tuple(
            name
            for author in author_items
            if isinstance(author, dict)
            if (name := _text(author.get("name"))) is not None
        )
        pubdate = _text(item.get("pubdate"))
        year = int(pubdate[:4]) if pubdate is not None and pubdate[:4].isdigit() else None
        article_ids_value = item.get("articleids")
        article_ids = article_ids_value if isinstance(article_ids_value, list) else []
        doi = next(
            (
                value.casefold()
                for identifier in article_ids
                if isinstance(identifier, dict) and identifier.get("idtype") == "doi"
                if (value := _text(identifier.get("value"))) is not None
            ),
            None,
        )
        source_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        return SourcePaper(
            provider="pubmed",
            provider_work_id=pmid,
            title=title,
            authors=authors,
            year=year,
            venue=_text(item.get("source")),
            abstract=None,
            doi=doi,
            pmid=pmid,
            source_url=source_url,
            landing_url=source_url,
        )
