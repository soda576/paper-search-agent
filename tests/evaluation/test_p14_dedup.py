from datetime import UTC, date, datetime
from pathlib import Path
from uuid import UUID

from paper_search.evaluation.p14_dedup import (
    DeduplicatedCandidatePoolStore,
    deduplicate_ranked_candidates,
    normalized_paper_id_aliases,
)
from paper_search.models import EvidenceLevel, PaperCandidate, PaperProvenance
from paper_search.planning.models import (
    GeneratedQuery,
    ParsedSearchIntent,
    QueryLanguage,
    QueryPurpose,
)


def _intent(query: str) -> ParsedSearchIntent:
    return ParsedSearchIntent(
        original_query=query,
        generated_queries=(
            GeneratedQuery(
                query_id="q0",
                text=query,
                language=QueryLanguage.EN,
                purpose=QueryPurpose.PRIMARY,
            ),
        ),
    )


def _candidate(
    *,
    candidate_id: str = "00000000-0000-0000-0000-000000000001",
    title: str = "Graph Attention Networks",
) -> PaperCandidate:
    return PaperCandidate(
        id=UUID(candidate_id),
        doi="10.1000/example",
        title=title,
        authors=("Ada Lovelace",),
        year=2024,
        venue="Journal",
        abstract="Graph attention neural network",
        source_url="https://example.test/paper",
        evidence_level=EvidenceLevel.ABSTRACT,
        provenance=[
            PaperProvenance(
                provider="crossref",
                provider_work_id="crossref-0",
                source_url="https://example.test/crossref",
                query_id="q0",
                provider_rank=1,
                retrieved_at=datetime(2026, 8, 1, tzinfo=UTC),
            )
        ],
    )


def test_normalized_aliases_match_arxiv_doi_to_arxiv_id() -> None:
    paper = _candidate()
    paper.doi = "https://doi.org/10.48550/arXiv.2301.01234v2"

    assert "arxiv:2301.01234" in normalized_paper_id_aliases(paper)


def test_normalized_aliases_use_one_primary_identifier() -> None:
    paper = _candidate()
    paper.arxiv_id = "arXiv:2301.01234v2"
    paper.pmid = "PMID:123"

    assert normalized_paper_id_aliases(paper) == ("arxiv:2301.01234",)


def test_deduplication_retains_the_highest_ranked_stable_identifier() -> None:
    first = _candidate(title="graph attention networks")
    first.arxiv_id = "arXiv:2301.01234v2"
    second = _candidate(
        candidate_id="00000000-0000-0000-0000-000000000002",
        title="unrelated title",
    )
    second.doi = "10.48550/arXiv.2301.01234"

    retained, removed = deduplicate_ranked_candidates(
        _intent("graph attention networks"),
        (first, second),
    )

    assert retained[0].candidate == first
    assert retained[0].title_aliases == ("graph attention networks", "unrelated title")
    assert removed[0].duplicate_candidate_id == second.id
    assert removed[0].retained_candidate_id == first.id


def test_deduplication_fuses_title_aliases_and_missing_source_metadata() -> None:
    first = _candidate(title="graph attention networks")
    first.arxiv_id = "2301.01234"
    first.abstract = None
    first.venue = None
    second = _candidate(
        candidate_id="00000000-0000-0000-0000-000000000002",
        title="graph attention networks: a survey title alias",
    )
    second.arxiv_id = "2301.01234v2"
    second.source_url = "https://example.test/alternate-source"
    second.provenance[0].provider = "openalex"
    second.provenance[0].provider_work_id = "W123"
    second.provenance[0].provider_rank = 10

    retained, _ = deduplicate_ranked_candidates(
        _intent("graph attention networks"),
        (first, second),
    )

    fused = retained[0]
    assert fused.candidate.title == first.title
    assert fused.candidate.abstract == second.abstract
    assert fused.candidate.venue == second.venue
    assert fused.title_aliases == (first.title, second.title)
    assert fused.source_urls == (first.source_url, second.source_url)
    assert {item.provider for item in fused.candidate.provenance} == {
        "crossref",
        "openalex",
    }


def test_deduplication_does_not_merge_candidates_without_stable_ids() -> None:
    first = _candidate()
    first.doi = None
    second = _candidate(
        candidate_id="00000000-0000-0000-0000-000000000002",
    )
    second.doi = None
    second.source_url = "https://example.test/second-paper"
    for paper in (first, second):
        paper.provenance[0].provider_work_id = "unkeyed"

    retained, removed = deduplicate_ranked_candidates(
        _intent("graph attention"),
        (first, second),
    )

    assert len(retained) == 2
    assert removed == ()


def test_derived_store_leaves_source_snapshot_untouched(tmp_path: Path) -> None:
    source = tmp_path / "frozen-e3.json"
    source.write_text('{"frozen": true}\n')
    source_before = source.read_bytes()
    paper = _candidate()
    store = DeduplicatedCandidatePoolStore(tmp_path / "derived")
    intent = _intent("graph attention")

    saved = store.save(
        case_id="case-1",
        query="graph attention",
        query_date=date(2024, 1, 1),
        intent=intent,
        source_snapshot_path=source,
        source_candidates=(paper,),
    )

    assert source.read_bytes() == source_before
    assert store.path_for("case-1").is_file()
    assert saved.source_candidate_count == 1
    assert saved.candidates[0].title_aliases == (paper.title,)
    assert store.load(
        "case-1",
        query="graph attention",
        query_date=date(2024, 1, 1),
    ) == saved
