from dataclasses import replace

from paper_search.literature.candidate_pool import CandidatePool
from paper_search.literature.sources import SourcePaper
from paper_search.models import EvidenceLevel, PaperCandidate


def paper(
    *,
    provider: str = "crossref",
    provider_work_id: str = "10.1000/example",
    doi: str | None = "10.1000/example",
    title: str = "Shared title",
    year: int | None = 2025,
    arxiv_id: str | None = None,
    pmid: str | None = None,
    openalex_id: str | None = None,
) -> SourcePaper:
    return SourcePaper(
        provider=provider,
        provider_work_id=provider_work_id,
        title=title,
        authors=("Ada Lovelace",),
        year=year,
        venue="Journal",
        abstract="Evidence",
        doi=doi,
        source_url=f"https://example.org/{provider_work_id}",
        arxiv_id=arxiv_id,
        pmid=pmid,
        openalex_id=openalex_id,
    )


def test_candidate_pool_merges_exact_doi_and_keeps_both_sources() -> None:
    pool = CandidatePool()
    pool.add(paper(), query_id="q1", rank=1)
    pool.add(
        paper(provider="openalex", provider_work_id="W123", doi="https://doi.org/10.1000/EXAMPLE"),
        query_id="q1",
        rank=2,
    )

    candidates = pool.items()

    assert len(candidates) == 1
    assert {item.provider for item in candidates[0].provenance} == {"crossref", "openalex"}


def test_candidate_pool_merges_equal_title_and_year_without_doi() -> None:
    pool = CandidatePool()
    without_doi = replace(paper(), doi=None)
    pool.add(without_doi, query_id="q1", rank=1)
    pool.add(
        replace(without_doi, provider="openalex", provider_work_id="W123"),
        query_id="q2",
        rank=3,
    )

    assert len(pool.items()) == 1


def test_candidate_pool_does_not_merge_same_title_with_different_year() -> None:
    pool = CandidatePool()
    pool.add(paper(doi=None, year=2024), query_id="q1", rank=1)
    pool.add(paper(provider_work_id="second", doi=None, year=2025), query_id="q1", rank=2)

    assert len(pool.items()) == 2


def test_candidate_pool_uses_only_metadata_or_abstract_evidence() -> None:
    candidate = CandidatePool().add(paper(), query_id="q1", rank=1)

    assert candidate.evidence_level == EvidenceLevel.ABSTRACT
    assert {level.value for level in EvidenceLevel} == {"METADATA", "ABSTRACT"}


def test_candidate_pool_preserves_stable_ids() -> None:
    candidate = CandidatePool().add(
        paper(arxiv_id="2401.00001", pmid="12345", openalex_id="W123"),
        query_id="q1",
        rank=1,
    )

    assert (candidate.arxiv_id, candidate.pmid, candidate.openalex_id) == (
        "2401.00001",
        "12345",
        "W123",
    )


def test_candidate_pool_generates_deterministic_candidate_ids() -> None:
    first = CandidatePool().add(paper(), query_id="q0", rank=1)
    second = CandidatePool().add(paper(), query_id="q0", rank=1)

    assert first.id == second.id


def test_candidate_pool_normalizes_stable_ids() -> None:
    candidate = CandidatePool().add(
        paper(
            doi="HTTPS://DOI.ORG/10.1000/Example ",
            arxiv_id="arXiv:1706.03762v5",
            pmid="PMID: 12345678",
            openalex_id="https://openalex.org/W123",
        ),
        query_id="q1",
        rank=1,
    )

    assert (candidate.doi, candidate.arxiv_id, candidate.pmid, candidate.openalex_id) == (
        "10.1000/example",
        "1706.03762",
        "12345678",
        "W123",
    )


def test_pool_merges_stable_ids_after_prefix_whitespace_normalization() -> None:
    pool = CandidatePool()
    pool.add(
        paper(doi="DOI: 10.1000/example ", arxiv_id="arXiv: 1706.03762v2"),
        query_id="q0",
        rank=1,
    )
    pool.add(
        paper(provider="semantic_scholar", doi="10.1000/example", arxiv_id="1706.03762"),
        query_id="q1",
        rank=2,
    )

    candidates = pool.items()

    assert len(candidates) == 1
    assert (candidates[0].doi, candidates[0].arxiv_id) == ("10.1000/example", "1706.03762")


def test_pool_merges_by_arxiv_id_and_fills_missing_doi() -> None:
    pool = CandidatePool()
    pool.add(paper(provider="arxiv", doi=None, arxiv_id="1706.03762"), query_id="q0", rank=1)
    pool.add(
        paper(
            provider="semantic_scholar",
            doi="10.48550/arXiv.1706.03762",
            arxiv_id="arXiv:1706.03762v2",
        ),
        query_id="q1",
        rank=2,
    )

    candidate = pool.items()[0]

    assert candidate.arxiv_id == "1706.03762"
    assert candidate.doi == "10.48550/arxiv.1706.03762"
    assert {item.query_id for item in candidate.provenance} == {"q0", "q1"}


def test_pool_merges_by_pmid() -> None:
    pool = CandidatePool()
    pool.add(paper(provider="pubmed", doi=None, pmid="12345678"), query_id="q0", rank=1)
    pool.add(paper(provider="crossref", doi=None, pmid="PMID: 12345678"), query_id="q0", rank=2)

    assert len(pool.items()) == 1


def test_pool_merges_by_openalex_id() -> None:
    pool = CandidatePool()
    pool.add(paper(provider="openalex", doi=None, openalex_id="W123"), query_id="q0", rank=1)
    pool.add(
        paper(
            provider="semantic_scholar",
            doi=None,
            openalex_id="https://openalex.org/works/W123",
        ),
        query_id="q1",
        rank=2,
    )

    assert len(pool.items()) == 1


def test_pool_merges_semantic_scholar_corpus_id() -> None:
    pool = CandidatePool()
    pool.add(
        paper(
            provider="semantic_scholar",
            provider_work_id="CorpusID:12345",
            doi=None,
        ),
        query_id="q0",
        rank=1,
    )
    pool.add(
        paper(
            provider="semantic_scholar",
            provider_work_id="corpusid:12345",
            doi=None,
        ),
        query_id="q1",
        rank=2,
    )

    assert len(pool.items()) == 1
    assert {item.query_id for item in pool.items()[0].provenance} == {
        "q0",
        "q1",
    }


def test_pool_keeps_provenance_for_each_query_of_the_same_provider_record() -> None:
    pool = CandidatePool()
    pool.add(paper(), query_id="q0", rank=1)
    pool.add(paper(), query_id="q1", rank=1)

    candidate = pool.items()[0]

    assert {item.query_id for item in candidate.provenance} == {"q0", "q1"}


def test_pool_bridge_record_merges_two_identifier_candidates_transitively() -> None:
    pool = CandidatePool()
    pool.add(
        replace(paper(provider="crossref", arxiv_id=None), abstract=None, landing_url=None, license=None),
        query_id="q0",
        rank=1,
    )
    pool.add(
        replace(
            paper(provider="arxiv", provider_work_id="1706.03762", doi=None, arxiv_id="1706.03762"),
            venue=None,
            abstract=None,
        ),
        query_id="q1",
        rank=2,
    )
    assert len(pool.items()) == 2

    pool.add(
        replace(
            paper(
                provider="semantic_scholar",
                provider_work_id="bridge",
                doi="10.1000/example",
                arxiv_id="arXiv:1706.03762v4",
                pmid="PMID: 12345678",
                openalex_id="https://openalex.org/W123",
            ),
            venue="Bridge venue",
            year=2025,
            abstract="Bridge abstract",
            landing_url="https://example.org/landing",
            license="cc-by",
        ),
        query_id="q2",
        rank=3,
    )

    candidates = pool.items()

    assert len(candidates) == 1
    candidate = candidates[0]
    assert (candidate.doi, candidate.arxiv_id, candidate.pmid, candidate.openalex_id) == (
        "10.1000/example",
        "1706.03762",
        "12345678",
        "W123",
    )
    assert candidate.venue == "Journal"
    assert candidate.abstract == "Bridge abstract"
    assert candidate.landing_url == "https://example.org/landing"
    assert candidate.license == "cc-by"
    assert candidate.evidence_level == EvidenceLevel.ABSTRACT
    assert {item.query_id for item in candidate.provenance} == {"q0", "q1", "q2"}


def test_pool_keeps_conflicting_identifier_closure_separate() -> None:
    pool = CandidatePool()
    pool.add(
        paper(provider="crossref", provider_work_id="A", doi="10.1000/a", pmid="111"),
        query_id="q0",
        rank=1,
    )
    pool.add(
        paper(
            provider="arxiv",
            provider_work_id="B",
            doi=None,
            arxiv_id="x",
            pmid="222",
        ),
        query_id="q1",
        rank=2,
    )
    pool.add(
        paper(
            provider="semantic_scholar",
            provider_work_id="C",
            doi="10.1000/a",
            arxiv_id="x",
        ),
        query_id="q2",
        rank=3,
    )

    candidates = pool.items()

    assert len(candidates) == 3
    assert {(candidate.doi, candidate.arxiv_id, candidate.pmid) for candidate in candidates} == {
        ("10.1000/a", None, "111"),
        (None, "x", "222"),
        ("10.1000/a", "x", None),
    }
    assert [{item.query_id for item in candidate.provenance} for candidate in candidates] == [
        {"q0"},
        {"q1"},
        {"q2"},
    ]


def test_pool_does_not_title_year_merge_conflicting_stable_ids() -> None:
    pool = CandidatePool()
    pool.add(paper(doi=None, arxiv_id="1706.03762"), query_id="q0", rank=1)
    pool.add(paper(doi=None, arxiv_id="1706.03763"), query_id="q1", rank=2)

    assert len(pool.items()) == 2


def test_pool_enriches_only_missing_metadata() -> None:
    pool = CandidatePool()
    pool.add(
        replace(
            paper(doi=None, pmid="12345678"),
            abstract=None,
            landing_url=None,
            license=None,
            venue=None,
            year=None,
        ),
        query_id="q0",
        rank=1,
    )
    pool.add(
        replace(
            paper(
                provider="openalex",
                doi="10.1000/enriched",
                pmid="PMID: 12345678",
                arxiv_id="arXiv:1706.03762v2",
                openalex_id="https://openalex.org/W123",
                title="Replacement title",
            ),
            authors=("Grace Hopper",),
            year=2025,
            venue="Enriched journal",
            abstract="Enriched abstract",
            landing_url="https://example.org/landing",
            license="cc-by",
        ),
        query_id="q1",
        rank=2,
    )

    candidate = pool.items()[0]

    assert candidate.title == "Shared title"
    assert candidate.authors == ("Ada Lovelace",)
    assert (candidate.doi, candidate.arxiv_id, candidate.pmid, candidate.openalex_id) == (
        "10.1000/enriched",
        "1706.03762",
        "12345678",
        "W123",
    )
    assert (candidate.year, candidate.venue, candidate.abstract) == (
        2025,
        "Enriched journal",
        "Enriched abstract",
    )
    assert (candidate.landing_url, candidate.license) == ("https://example.org/landing", "cc-by")
    assert candidate.evidence_level == EvidenceLevel.ABSTRACT


def test_pool_fills_blank_title_authors_and_source_url() -> None:
    pool = CandidatePool()
    pool.add(
        replace(
            paper(doi=None, pmid="12345678"),
            title="",
            authors=(),
            source_url="",
            year=None,
            venue=None,
            abstract=None,
            landing_url=None,
            license=None,
        ),
        query_id="q0",
        rank=1,
    )
    pool.add(
        replace(
            paper(
                provider="openalex",
                doi="10.1000/enriched",
                pmid="12345678",
                arxiv_id="1706.03762",
                openalex_id="W123",
            ),
            year=2025,
            venue="Enriched journal",
            abstract="Enriched abstract",
            landing_url="https://example.org/landing",
            license="cc-by",
        ),
        query_id="q1",
        rank=2,
    )

    candidate = pool.items()[0]

    assert candidate.title == "Shared title"
    assert candidate.authors == ("Ada Lovelace",)
    assert candidate.source_url == "https://example.org/10.1000/example"
    assert (candidate.doi, candidate.arxiv_id, candidate.pmid, candidate.openalex_id) == (
        "10.1000/enriched",
        "1706.03762",
        "12345678",
        "W123",
    )
    assert (candidate.year, candidate.venue, candidate.abstract) == (
        2025,
        "Enriched journal",
        "Enriched abstract",
    )
    assert (candidate.landing_url, candidate.license) == ("https://example.org/landing", "cc-by")


def test_candidate_stable_ids_are_optional_for_legacy_payloads() -> None:
    candidate = CandidatePool().add(paper(), query_id="q1", rank=1)
    payload = candidate.model_dump(exclude={"arxiv_id", "pmid", "openalex_id"})

    restored = PaperCandidate.model_validate(payload)

    assert (restored.arxiv_id, restored.pmid, restored.openalex_id) == (None, None, None)
