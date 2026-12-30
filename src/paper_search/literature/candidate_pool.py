import re
import unicodedata
from collections import defaultdict
from datetime import UTC, datetime
from urllib.parse import urlparse
from uuid import NAMESPACE_URL, uuid5

from paper_search.literature.sources import SourcePaper
from paper_search.models import EvidenceLevel, PaperCandidate, PaperProvenance


def normalize_doi(value: str | None) -> str | None:
    if not value:
        return None
    normalized = value.casefold().strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "doi:"):
        if normalized.startswith(prefix):
            normalized = normalized.removeprefix(prefix).strip()
            break
    return normalized or None


def normalize_arxiv_id(value: str | None) -> str | None:
    if not value:
        return None
    normalized = value.casefold().strip()
    for prefix in ("https://arxiv.org/abs/", "http://arxiv.org/abs/", "arxiv:"):
        if normalized.startswith(prefix):
            normalized = normalized.removeprefix(prefix).strip()
            break
    normalized = re.sub(r"v\d+$", "", normalized)
    return normalized or None


def normalize_pmid(value: str | None) -> str | None:
    if not value:
        return None
    normalized = value.casefold().strip().removeprefix("pmid:").strip()
    parsed = urlparse(normalized)
    if parsed.netloc == "pubmed.ncbi.nlm.nih.gov":
        normalized = parsed.path.strip("/")
    return normalized or None


def normalize_openalex_id(value: str | None) -> str | None:
    if not value:
        return None
    normalized = value.strip().removeprefix("openalex:").rstrip("/")
    parsed = urlparse(normalized)
    if parsed.netloc:
        normalized = parsed.path.rstrip("/").rsplit("/", 1)[-1]
    return normalized.upper() or None


def normalize_corpus_id(
    provider: str,
    provider_work_id: str,
) -> str | None:
    if provider != "semantic_scholar":
        return None
    normalized = provider_work_id.casefold().removeprefix("corpusid:").strip()
    return normalized if normalized.isdigit() else None


def normalize_title(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    words = "".join(character for character in normalized if character.isalnum() or character.isspace())
    return re.sub(r"\s+", " ", words).strip()


class CandidatePool:
    def __init__(self, candidates: list[PaperCandidate] | None = None) -> None:
        self._candidates: dict[int, PaperCandidate] = {}
        self._matches: dict[tuple[str, str], set[int]] = defaultdict(set)
        self._next_position = 0
        for candidate in candidates or []:
            self._add_candidate(candidate.model_copy(deep=True))

    def _keys(self, candidate: PaperCandidate) -> set[tuple[str, str]]:
        keys = {(kind, value) for kind, value in self._candidate_identifiers(candidate).items() if value}
        if not keys and candidate.year is not None:
            keys.add((str(candidate.year), normalize_title(candidate.title)))
        return keys

    def _add_candidate(self, candidate: PaperCandidate) -> None:
        position = self._next_position
        self._next_position += 1
        self._candidates[position] = candidate
        for key in self._keys(candidate):
            self._matches[key].add(position)

    def add(self, paper: SourcePaper, *, query_id: str, rank: int) -> PaperCandidate:
        identifiers = self._identifiers(paper)
        matches = self._find(identifiers, paper.title, paper.year)
        provenance = PaperProvenance(
            provider=paper.provider,
            provider_work_id=paper.provider_work_id,
            source_url=paper.source_url,
            query_id=query_id,
            provider_rank=rank,
            retrieved_at=datetime.now(UTC),
        )
        if not matches:
            candidate = PaperCandidate(
                id=self._stable_candidate_id(paper, identifiers),
                doi=identifiers["doi"],
                title=paper.title,
                authors=paper.authors,
                year=paper.year,
                venue=paper.venue,
                venue_type=paper.venue_type,
                abstract=paper.abstract,
                source_url=paper.source_url,
                arxiv_id=identifiers["arxiv_id"],
                pmid=identifiers["pmid"],
                openalex_id=identifiers["openalex_id"],
                landing_url=paper.landing_url,
                license=paper.license,
                evidence_level=EvidenceLevel.ABSTRACT if paper.abstract else EvidenceLevel.METADATA,
                citation_count=paper.citation_count,
                provenance=[provenance],
            )
            self._add_candidate(candidate)
            return candidate

        position, *duplicates = matches
        candidate = self._candidates[position]
        original_keys = self._keys(candidate)
        for duplicate_position in duplicates:
            duplicate = self._candidates.pop(duplicate_position)
            for key in self._keys(duplicate):
                self._matches[key].discard(duplicate_position)
            self._merge_candidate(candidate, duplicate)
        self._merge_paper(candidate, paper, identifiers, provenance)
        current_keys = self._keys(candidate)
        for key in original_keys - current_keys:
            self._matches[key].discard(position)
        for key in current_keys - original_keys:
            self._matches[key].add(position)
        return candidate

    @staticmethod
    def _stable_candidate_id(
        paper: SourcePaper,
        identifiers: dict[str, str | None],
    ):
        identity = next(
            (
                f"{kind}:{value}"
                for kind in (
                    "doi",
                    "arxiv_id",
                    "pmid",
                    "openalex_id",
                    "corpus_id",
                )
                if (value := identifiers[kind]) is not None
            ),
            (
                f"provider:{paper.provider}:{paper.provider_work_id}"
                if paper.provider_work_id
                else f"title:{normalize_title(paper.title)}:{paper.year}"
            ),
        )
        return uuid5(NAMESPACE_URL, f"paper-search:{identity}")

    def items(self) -> list[PaperCandidate]:
        return sorted(
            self._candidates.values(),
            key=lambda candidate: min(item.provider_rank for item in candidate.provenance),
        )

    @staticmethod
    def _identifiers(paper: SourcePaper) -> dict[str, str | None]:
        return {
            "doi": normalize_doi(paper.doi),
            "arxiv_id": normalize_arxiv_id(paper.arxiv_id),
            "pmid": normalize_pmid(paper.pmid),
            "openalex_id": normalize_openalex_id(paper.openalex_id),
            "corpus_id": normalize_corpus_id(
                paper.provider,
                paper.provider_work_id,
            ),
        }

    def _find(
        self, identifiers: dict[str, str | None], title: str, year: int | None
    ) -> list[int]:
        positions = {
            position for kind, value in identifiers.items() if value
            for position in self._matches.get((kind, value), ())
        }
        stable_matches = [
            (position, existing)
            for position in sorted(positions)
            if not self._has_conflict(
                existing := self._candidate_identifiers(self._candidates[position]), identifiers
            )
        ]
        if stable_matches:
            if all(
                not self._has_conflict(left, right)
                for index, (_, left) in enumerate(stable_matches)
                for _, right in stable_matches[index + 1 :]
            ):
                return [position for position, _ in stable_matches]
            return []
        if year is None or any(identifiers.values()):
            return []
        return sorted(self._matches.get((str(year), normalize_title(title)), ()))

    @staticmethod
    def _candidate_identifiers(candidate: PaperCandidate) -> dict[str, str | None]:
        return {
            "doi": normalize_doi(candidate.doi),
            "arxiv_id": normalize_arxiv_id(candidate.arxiv_id),
            "pmid": normalize_pmid(candidate.pmid),
            "openalex_id": normalize_openalex_id(candidate.openalex_id),
            "corpus_id": next(
                (
                    corpus_id
                    for item in candidate.provenance
                    if (
                        corpus_id := normalize_corpus_id(
                            item.provider,
                            item.provider_work_id,
                        )
                    )
                    is not None
                ),
                None,
            ),
        }

    @staticmethod
    def _has_conflict(
        left: dict[str, str | None], right: dict[str, str | None]
    ) -> bool:
        return any(
            left_value is not None and right_value is not None and left_value != right_value
            for key, left_value in left.items()
            if (right_value := right[key]) is not None
        )

    @staticmethod
    def _merge_candidate(target: PaperCandidate, source: PaperCandidate) -> None:
        for provenance in source.provenance:
            CandidatePool._add_provenance(target, provenance)
        CandidatePool._fill_missing(
            target,
            CandidatePool._candidate_identifiers(source),
            source,
        )

    @staticmethod
    def _merge_paper(
        candidate: PaperCandidate,
        paper: SourcePaper,
        identifiers: dict[str, str | None],
        provenance: PaperProvenance,
    ) -> None:
        CandidatePool._add_provenance(candidate, provenance)
        CandidatePool._fill_missing(
            candidate,
            identifiers,
            paper,
        )

    @staticmethod
    def _add_provenance(candidate: PaperCandidate, provenance: PaperProvenance) -> None:
        if not any(
            item.provider == provenance.provider
            and item.provider_work_id == provenance.provider_work_id
            and item.query_id == provenance.query_id
            for item in candidate.provenance
        ):
            candidate.provenance.append(provenance)

    @staticmethod
    def _fill_missing(
        candidate: PaperCandidate,
        identifiers: dict[str, str | None],
        source: SourcePaper | PaperCandidate,
    ) -> None:
        candidate.doi = candidate.doi or identifiers["doi"]
        candidate.arxiv_id = candidate.arxiv_id or identifiers["arxiv_id"]
        candidate.pmid = candidate.pmid or identifiers["pmid"]
        candidate.openalex_id = candidate.openalex_id or identifiers["openalex_id"]
        candidate.title = candidate.title or source.title
        candidate.authors = candidate.authors or source.authors
        candidate.source_url = candidate.source_url or source.source_url
        candidate.year = candidate.year or source.year
        candidate.venue = candidate.venue or source.venue
        if candidate.venue == source.venue:
            candidate.venue_type = candidate.venue_type or source.venue_type
        candidate.abstract = candidate.abstract or source.abstract
        candidate.landing_url = candidate.landing_url or source.landing_url
        candidate.license = candidate.license or source.license
        if source.citation_count is not None:
            candidate.citation_count = max(
                candidate.citation_count or 0,
                source.citation_count,
            )
        if candidate.abstract:
            candidate.evidence_level = EvidenceLevel.ABSTRACT
