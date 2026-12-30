from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from paper_search.orchestration.budget import ApiCallLedger


class LiteratureSourceError(Exception):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class LiteratureQuery:
    query: str
    year_from: int | None = None
    year_to: int | None = None
    published_before: date | None = None
    publication_types: tuple[str, ...] = ()
    authors: tuple[str, ...] = ()
    venues: tuple[str, ...] = ()
    limit: int = 50
    title_match: bool = False
    quick_web: bool = False
    original_work: bool = False
    include_preprints: bool = False


@dataclass(frozen=True)
class SourcePaper:
    provider: str
    provider_work_id: str
    title: str
    authors: tuple[str, ...]
    year: int | None
    venue: str | None
    abstract: str | None
    doi: str | None
    source_url: str
    arxiv_id: str | None = None
    pmid: str | None = None
    openalex_id: str | None = None
    landing_url: str | None = None
    license: str | None = None
    citation_count: int | None = None
    venue_type: str | None = None


class LiteratureSource(Protocol):
    name: str

    async def search(
        self,
        query: LiteratureQuery,
        *,
        ledger: "ApiCallLedger | None" = None,
    ) -> list[SourcePaper]: ...
