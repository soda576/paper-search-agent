import hashlib
from collections import defaultdict
from datetime import date
from urllib.parse import urlparse
from uuid import UUID

from pydantic import BaseModel

from paper_search.literature.candidate_pool import (
    normalize_arxiv_id,
    normalize_corpus_id,
    normalize_doi,
    normalize_openalex_id,
    normalize_pmid,
    normalize_title,
)
from paper_search.models import PaperCandidate

_VENUE_ALIASES = {
    "acl": "annual meeting of the association for computational linguistics",
    "annual meeting of the association for computational linguistics": (
        "annual meeting of the association for computational linguistics"
    ),
    "cvpr": "ieee conference on computer vision and pattern recognition",
    "ieee conference on computer vision and pattern recognition": (
        "ieee conference on computer vision and pattern recognition"
    ),
    "icml": "international conference on machine learning",
    "international conference on machine learning": (
        "international conference on machine learning"
    ),
    "neurips": "neural information processing systems",
    "nips": "neural information processing systems",
    "advances in neural information processing systems": (
        "neural information processing systems"
    ),
    "neural information processing systems": (
        "neural information processing systems"
    ),
}


class CandidateAliasMap(BaseModel):
    candidate_id: UUID
    aliases: tuple[str, ...]


class VersionCluster(BaseModel):
    cluster_id: str
    member_ids: tuple[UUID, ...]
    reason: str


class IdentityAuditReport(BaseModel):
    alias_maps: tuple[CandidateAliasMap, ...]
    version_clusters: tuple[VersionCluster, ...]
    duplicate_aliases: dict[str, tuple[UUID, ...]]
    published_after_cutoff_ids: tuple[UUID, ...]
    date_precision_unknown_ids: tuple[UUID, ...]
    untrusted_source_ids: tuple[UUID, ...]


def normalize_venue_name(value: str) -> str:
    normalized = normalize_title(value)
    return _VENUE_ALIASES.get(normalized, normalized)


def is_published_after_cutoff(
    year: int | None,
    published_before: date | None,
) -> bool:
    return (
        published_before is not None
        and year is not None
        and year > published_before.year
    )


def candidate_aliases(candidate: PaperCandidate) -> tuple[str, ...]:
    aliases = [
        f"doi:{value}"
        for value in (normalize_doi(candidate.doi),)
        if value is not None
    ]
    aliases.extend(
        f"arxiv:{value}"
        for value in (normalize_arxiv_id(candidate.arxiv_id),)
        if value is not None
    )
    aliases.extend(
        f"pmid:{value}"
        for value in (normalize_pmid(candidate.pmid),)
        if value is not None
    )
    aliases.extend(
        f"openalex:{value}"
        for value in (normalize_openalex_id(candidate.openalex_id),)
        if value is not None
    )
    aliases.extend(
        f"corpusid:{corpus_id}"
        for item in candidate.provenance
        if (
            corpus_id := normalize_corpus_id(
                item.provider,
                item.provider_work_id,
            )
        )
        is not None
    )
    return tuple(dict.fromkeys(aliases))


def build_version_clusters(
    candidates: tuple[PaperCandidate, ...],
) -> tuple[VersionCluster, ...]:
    by_title: dict[str, list[PaperCandidate]] = defaultdict(list)
    for candidate in candidates:
        by_title[normalize_title(candidate.title)].append(candidate)
    clusters = []
    for title, members in by_title.items():
        if len(members) < 2:
            continue
        member_ids = tuple(
            sorted((candidate.id for candidate in members), key=str)
        )
        digest = hashlib.sha256(
            ":".join(str(item) for item in member_ids).encode()
        ).hexdigest()[:16]
        clusters.append(
            VersionCluster(
                cluster_id=f"version:{digest}",
                member_ids=member_ids,
                reason=f"exact normalized title: {title}",
            )
        )
    return tuple(sorted(clusters, key=lambda item: item.cluster_id))


def audit_identities(
    candidates: tuple[PaperCandidate, ...],
    *,
    published_before: date | None = None,
) -> IdentityAuditReport:
    alias_maps = tuple(
        CandidateAliasMap(
            candidate_id=candidate.id,
            aliases=candidate_aliases(candidate),
        )
        for candidate in candidates
    )
    by_alias: dict[str, list[UUID]] = defaultdict(list)
    for item in alias_maps:
        for alias in item.aliases:
            by_alias[alias].append(item.candidate_id)
    duplicate_aliases = {
        alias: tuple(dict.fromkeys(ids))
        for alias, ids in sorted(by_alias.items())
        if len(set(ids)) > 1
    }
    after_cutoff = ()
    precision_unknown = ()
    if published_before is not None:
        after_cutoff = tuple(
            candidate.id
            for candidate in candidates
            if is_published_after_cutoff(candidate.year, published_before)
        )
        precision_unknown = tuple(
            candidate.id
            for candidate in candidates
            if candidate.year is None
            or candidate.year == published_before.year
        )
    untrusted = tuple(
        candidate.id
        for candidate in candidates
        if not _trusted_url(candidate.source_url)
        or not any(_trusted_url(item.source_url) for item in candidate.provenance)
    )
    return IdentityAuditReport(
        alias_maps=alias_maps,
        version_clusters=build_version_clusters(candidates),
        duplicate_aliases=duplicate_aliases,
        published_after_cutoff_ids=after_cutoff,
        date_precision_unknown_ids=precision_unknown,
        untrusted_source_ids=untrusted,
    )


def _trusted_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
