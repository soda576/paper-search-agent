from datetime import date

from paper_search.literature.identity import (
    audit_identities,
    build_version_clusters,
    candidate_aliases,
    is_published_after_cutoff,
    normalize_venue_name,
)
from tests.ranking.test_pre_ranker import candidate


def test_alias_map_includes_all_stable_identifier_families() -> None:
    paper = candidate(providers=("semantic_scholar",))
    paper.arxiv_id = "arXiv:1706.03762v2"
    paper.pmid = "PMID:123"
    paper.openalex_id = "https://openalex.org/W123"
    paper.provenance[0].provider_work_id = "CorpusID:456"

    aliases = candidate_aliases(paper)

    assert aliases == (
        "doi:10.1000/example",
        "arxiv:1706.03762",
        "pmid:123",
        "openalex:W123",
        "corpusid:456",
    )


def test_version_clusters_are_explicit_and_do_not_drop_members() -> None:
    first = candidate()
    second = candidate(
        candidate_id="00000000-0000-0000-0000-000000000002"
    )

    clusters = build_version_clusters((first, second))

    assert len(clusters) == 1
    assert clusters[0].member_ids == (first.id, second.id)


def test_identity_audit_separates_future_from_date_precision_unknown() -> None:
    future = candidate(year=2026)
    boundary = candidate(
        candidate_id="00000000-0000-0000-0000-000000000002",
        year=2025,
    )
    missing = candidate(
        candidate_id="00000000-0000-0000-0000-000000000003",
        year=None,
    )

    report = audit_identities(
        (future, boundary, missing),
        published_before=date(2025, 6, 1),
    )

    assert report.published_after_cutoff_ids == (future.id,)
    assert report.date_precision_unknown_ids == (
        boundary.id,
        missing.id,
    )
    assert report.untrusted_source_ids == ()


def test_known_future_year_is_after_cutoff_but_unknown_precision_is_not() -> None:
    cutoff = date(2025, 6, 1)

    assert is_published_after_cutoff(2026, cutoff) is True
    assert is_published_after_cutoff(2025, cutoff) is False
    assert is_published_after_cutoff(None, cutoff) is False


def test_common_venue_aliases_share_canonical_name() -> None:
    assert normalize_venue_name("NeurIPS") == normalize_venue_name(
        "Advances in Neural Information Processing Systems"
    )
