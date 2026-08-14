import pytest

from paper_search.orchestration.source_router import SourceRouter
from paper_search.planning.models import (
    GeneratedQuery,
    ParsedSearchIntent,
    QueryLanguage,
    QueryPurpose,
)


def intent_for(query: str) -> ParsedSearchIntent:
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


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "graph representation learning",
            ("openalex", "semantic_scholar", "arxiv"),
        ),
        ("BERT paper", ("openalex", "semantic_scholar", "arxiv")),
        ("transformer preprint on arxiv", ("openalex", "semantic_scholar", "arxiv")),
        ("clinical depression treatment trial", ("openalex", "semantic_scholar", "pubmed")),
        ("DOI and journal metadata for BERT", ("openalex", "semantic_scholar", "crossref")),
    ],
)
def test_router_selects_at_most_three_domain_sources(
    query: str,
    expected: tuple[str, ...],
) -> None:
    selection = SourceRouter().select(intent_for(query))

    assert selection.providers == expected
    assert selection.reasons.keys() == set(expected)


def test_router_uses_pubmed_before_other_domain_matches() -> None:
    selection = SourceRouter().select(intent_for("clinical arxiv DOI metadata"))

    assert selection.providers == ("openalex", "semantic_scholar", "pubmed")
    assert selection.reasons == {
        "openalex": "broad scholarly coverage",
        "semantic_scholar": "broad relevance and citation metadata",
        "pubmed": "biomedical query",
    }


@pytest.mark.parametrize(
    ("original", "supplemental", "expected"),
    [
        (
            "find a vision model",
            "image pre-training",
            ("arxiv", "semantic_scholar"),
        ),
        (
            "clinical trial",
            "depression treatment",
            ("pubmed", "arxiv", "semantic_scholar"),
        ),
        ("journal metadata", "paper DOI", ("crossref", "openalex")),
        (
            "historical economics",
            "institutional change",
            ("semantic_scholar", "openalex"),
        ),
    ],
)
def test_supplemental_router_selects_focused_sources(
    original: str,
    supplemental: str,
    expected: tuple[str, ...],
) -> None:
    intent = intent_for(original)
    query = GeneratedQuery(
        query_id="q1",
        text=supplemental,
        language=QueryLanguage.EN,
        purpose=QueryPurpose.TOPIC,
    )

    assert SourceRouter().select_supplemental(intent, query).providers == expected


def test_supplemental_title_query_uses_partial_title_fallbacks() -> None:
    intent = intent_for("find one landmark vision paper")
    query = GeneratedQuery(
        query_id="q1",
        text="An Image is Worth 16x16 Words",
        language=QueryLanguage.EN,
        purpose=QueryPurpose.TITLE,
    )

    selection = SourceRouter().select_supplemental(intent, query)

    assert selection.providers == ("openalex",)
    assert selection.reasons["openalex"] == "fast partial-title match"
    assert SourceRouter.select_title_fallback().providers == (
        "semantic_scholar",
        "arxiv",
    )
