import hashlib
import tempfile
from datetime import UTC, date, datetime
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, Field

from paper_search.literature.candidate_pool import (
    normalize_arxiv_id,
    normalize_doi,
)
from paper_search.literature.identity import candidate_aliases
from paper_search.models import PaperCandidate
from paper_search.planning.models import ParsedSearchIntent
from paper_search.ranking.pre_ranker import PreRanker


class RemovedDuplicate(BaseModel):
    duplicate_rank: int = Field(ge=1)
    retained_rank: int = Field(ge=1)
    duplicate_candidate_id: UUID
    retained_candidate_id: UUID
    matching_aliases: tuple[str, ...] = Field(min_length=1)


class FusedCandidate(BaseModel):
    """One ranked stable-paper group with auditable non-gold aliases."""

    candidate: PaperCandidate
    title_aliases: tuple[str, ...] = Field(min_length=1)
    identifier_aliases: tuple[str, ...] = Field(min_length=1)
    source_urls: tuple[str, ...] = Field(min_length=1)
    member_candidate_ids: tuple[UUID, ...] = Field(min_length=1)


class DeduplicatedCandidatePool(BaseModel):
    """A derived, ranked P14 pool; never a replacement for its E3 source."""

    schema_version: int = 1
    source_snapshot_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_retrieval_mode: str = "citation-one-hop"
    case_id: str
    query: str
    query_date: date | None
    intent: ParsedSearchIntent
    source_candidate_count: int = Field(ge=0)
    candidates: tuple[FusedCandidate, ...]
    removed_duplicates: tuple[RemovedDuplicate, ...] = ()
    recorded_at: datetime


def normalized_paper_id_aliases(candidate: PaperCandidate) -> tuple[str, ...]:
    """Return one primary normalized stable identity, never a title match.

    A single canonical identity avoids transitive alias merging across
    incompatible provider metadata.  The precedence reproduces the frozen E3
    audit: arXiv, DOI, PMID, OpenAlex, Semantic Scholar CorpusID, then URL.
    """
    aliases = candidate_aliases(candidate)
    arxiv = next(
        (alias for alias in aliases if alias.startswith("arxiv:")),
        None,
    )
    if arxiv is not None:
        return (arxiv,)
    doi = normalize_doi(candidate.doi)
    arxiv_doi_prefix = "10.48550/arxiv."
    if doi and doi.startswith(arxiv_doi_prefix):
        arxiv_id = normalize_arxiv_id(doi.removeprefix(arxiv_doi_prefix))
        if arxiv_id is not None:
            return (f"arxiv:{arxiv_id}",)
    if doi is not None:
        return (f"doi:{doi}",)
    for prefix in ("pmid:", "openalex:", "corpusid:"):
        if alias := next(
            (item for item in aliases if item.startswith(prefix)),
            None,
        ):
            return (alias,)
    return (f"url:{candidate.source_url.casefold()}",)


def deduplicate_ranked_candidates(
    intent: ParsedSearchIntent,
    candidates: tuple[PaperCandidate, ...],
) -> tuple[tuple[FusedCandidate, ...], tuple[RemovedDuplicate, ...]]:
    """Rank, group by stable identity, and retain a fused highest-ranked record."""
    ranked = PreRanker().rank(intent, candidates)
    groups: dict[str, list[tuple[int, PaperCandidate]]] = {}
    removed: list[RemovedDuplicate] = []
    for rank, scored in enumerate(ranked, start=1):
        stable_id = normalized_paper_id_aliases(scored.candidate)[0]
        group = groups.setdefault(stable_id, [])
        if group:
            retained_rank, retained_candidate = group[0]
            removed.append(
                RemovedDuplicate(
                    duplicate_rank=rank,
                    retained_rank=retained_rank,
                    duplicate_candidate_id=scored.candidate.id,
                    retained_candidate_id=retained_candidate.id,
                    matching_aliases=(stable_id,),
                )
            )
        group.append((rank, scored.candidate))
    fused = tuple(_fuse_group(group) for group in groups.values())
    return fused, tuple(removed)


def _fuse_group(group: list[tuple[int, PaperCandidate]]) -> FusedCandidate:
    _, highest_ranked = group[0]
    candidate = highest_ranked.model_copy(deep=True)
    for field in (
        "doi",
        "arxiv_id",
        "pmid",
        "openalex_id",
        "landing_url",
        "license",
        "venue",
        "abstract",
        "citation_count",
    ):
        if getattr(candidate, field) is None:
            value = next(
                (
                    getattr(member, field)
                    for _, member in group[1:]
                    if getattr(member, field) is not None
                ),
                None,
            )
            setattr(candidate, field, value)
    if not candidate.authors:
        candidate.authors = next(
            (member.authors for _, member in group[1:] if member.authors),
            (),
        )
    provenance_by_key = {}
    for _, member in group:
        for provenance in member.provenance:
            provenance_by_key.setdefault(
                provenance.model_dump_json(),
                provenance,
            )
    candidate.provenance = list(provenance_by_key.values())
    title_aliases = tuple(
        dict.fromkeys(member.title for _, member in group if member.title)
    )
    identifier_aliases = tuple(
        dict.fromkeys(
            alias
            for _, member in group
            for alias in (
                *normalized_paper_id_aliases(member),
                *candidate_aliases(member),
            )
        )
    )
    source_urls = tuple(
        dict.fromkeys(
            value
            for _, member in group
            for value in (member.source_url, member.landing_url)
            if value
        )
    )
    return FusedCandidate(
        candidate=candidate,
        title_aliases=title_aliases,
        identifier_aliases=identifier_aliases,
        source_urls=source_urls,
        member_candidate_ids=tuple(member.id for _, member in group),
    )


class DeduplicatedCandidatePoolStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def save(
        self,
        *,
        case_id: str,
        query: str,
        query_date: date | None,
        intent: ParsedSearchIntent,
        source_snapshot_path: Path,
        source_candidates: tuple[PaperCandidate, ...],
    ) -> DeduplicatedCandidatePool:
        candidates, removed = deduplicate_ranked_candidates(
            intent,
            source_candidates,
        )
        snapshot = DeduplicatedCandidatePool(
            source_snapshot_sha256=_sha256_file(source_snapshot_path),
            case_id=case_id,
            query=query,
            query_date=query_date,
            intent=intent,
            source_candidate_count=len(source_candidates),
            candidates=candidates,
            removed_duplicates=removed,
            recorded_at=datetime.now(UTC),
        )
        path = self.path_for(case_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_json_atomically(path, snapshot.model_dump_json(indent=2))
        return snapshot

    def load(
        self,
        case_id: str,
        *,
        query: str,
        query_date: date | None,
    ) -> DeduplicatedCandidatePool | None:
        path = self.path_for(case_id)
        if not path.exists():
            return None
        snapshot = DeduplicatedCandidatePool.model_validate_json(path.read_text())
        if snapshot.query != query or snapshot.query_date != query_date:
            raise ValueError(f"derived candidate snapshot metadata mismatch for {case_id}")
        return snapshot

    def load_for_case(self, case_id: str) -> DeduplicatedCandidatePool | None:
        path = self.path_for(case_id)
        if not path.exists():
            return None
        return DeduplicatedCandidatePool.model_validate_json(path.read_text())

    def path_for(self, case_id: str) -> Path:
        safe_case_id = hashlib.sha256(case_id.encode()).hexdigest()[:16]
        return (
            self.root
            / "candidate-pools-v1"
            / safe_case_id
            / "normalized-id-dedup.json"
        )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json_atomically(path: Path, content: str) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as temporary:
        temporary.write(content)
        temporary.write("\n")
        temporary_path = Path(temporary.name)
    temporary_path.replace(path)
