import json
import math
from collections import Counter
from pathlib import Path

from pydantic import BaseModel

from paper_search.literature.candidate_pool import normalize_title
from paper_search.literature.sources import LiteratureQuery, SourcePaper
from paper_search.orchestration.budget import ApiCallLedger


class CorpusPaper(BaseModel):
    provider_work_id: str
    title: str
    authors: tuple[str, ...] = ()
    year: int | None = None
    venue: str | None = None
    abstract: str | None = None
    doi: str | None = None
    source_url: str
    arxiv_id: str | None = None
    pmid: str | None = None
    openalex_id: str | None = None
    landing_url: str | None = None
    license: str | None = None
    citation_count: int | None = None

    def to_source_paper(self) -> SourcePaper:
        return SourcePaper(
            provider="local_bm25",
            **self.model_dump(),
        )


class LocalBm25Source:
    name = "local_bm25"

    def __init__(
        self,
        corpus_path: Path,
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.corpus_path = corpus_path
        self.k1 = k1
        self.b = b
        self.papers = self._load(corpus_path)
        self.document_tokens = [
            self._tokens(
                f"{paper.title} {paper.title} {paper.abstract or ''}"
            )
            for paper in self.papers
        ]
        self.term_frequencies = [
            Counter(tokens) for tokens in self.document_tokens
        ]
        self.document_frequency = Counter(
            token
            for tokens in self.document_tokens
            for token in set(tokens)
        )
        self.average_document_length = (
            sum(len(tokens) for tokens in self.document_tokens)
            / len(self.document_tokens)
            if self.document_tokens
            else 0.0
        )

    async def search(
        self,
        query: LiteratureQuery,
        *,
        ledger: ApiCallLedger | None = None,
    ) -> list[SourcePaper]:
        del ledger
        query_tokens = self._tokens(query.query)
        scored = [
            (self._score(query_tokens, index), paper)
            for index, paper in enumerate(self.papers)
            if self._matches_filters(paper, query)
        ]
        return [
            paper.to_source_paper()
            for score, paper in sorted(
                scored,
                key=lambda item: (
                    -item[0],
                    normalize_title(item[1].title),
                    item[1].provider_work_id,
                ),
            )[: query.limit]
            if score > 0
        ]

    def _score(self, query_tokens: list[str], index: int) -> float:
        if not query_tokens or not self.papers:
            return 0.0
        frequencies = self.term_frequencies[index]
        document_length = len(self.document_tokens[index])
        score = 0.0
        for token in set(query_tokens):
            frequency = frequencies[token]
            if frequency == 0:
                continue
            document_frequency = self.document_frequency[token]
            inverse_document_frequency = math.log(
                1
                + (
                    len(self.papers)
                    - document_frequency
                    + 0.5
                )
                / (document_frequency + 0.5)
            )
            denominator = frequency + self.k1 * (
                1
                - self.b
                + self.b
                * document_length
                / max(1.0, self.average_document_length)
            )
            score += (
                inverse_document_frequency
                * frequency
                * (self.k1 + 1)
                / denominator
            )
        return score

    @staticmethod
    def _matches_filters(
        paper: CorpusPaper,
        query: LiteratureQuery,
    ) -> bool:
        if query.year_from is not None and (
            paper.year is None or paper.year < query.year_from
        ):
            return False
        if query.year_to is not None and (
            paper.year is None or paper.year > query.year_to
        ):
            return False
        if query.published_before is not None and (
            paper.year is None or paper.year > query.published_before.year
        ):
            return False
        normalized_authors = {
            normalize_title(author) for author in paper.authors
        }
        if query.authors and not all(
            any(
                normalize_title(required) in actual
                for actual in normalized_authors
            )
            for required in query.authors
        ):
            return False
        venue = normalize_title(paper.venue or "")
        return not query.venues or any(
            normalize_title(required) in venue
            for required in query.venues
        )

    @staticmethod
    def _tokens(value: str) -> list[str]:
        return normalize_title(value).split()

    @staticmethod
    def _load(path: Path) -> list[CorpusPaper]:
        if not path.is_file():
            raise ValueError(f"local corpus does not exist: {path}")
        papers = [
            CorpusPaper.model_validate(json.loads(line))
            for line in path.read_text().splitlines()
            if line.strip()
        ]
        if not papers:
            raise ValueError("local corpus must contain at least one paper")
        return papers
