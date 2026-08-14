from paper_search.planning.models import (
    GeneratedQuery,
    ParsedSearchIntent,
    QueryLanguage,
    QueryPurpose,
)
from paper_search.planning.source_query_adapter import adapt_query_text


def _intent() -> ParsedSearchIntent:
    return ParsedSearchIntent(
        original_query="查找今年 Neurocomputing 上的多模态情感识别论文",
        semantic_query="multimodal emotion recognition",
        authors=("Jane Doe",),
        venues=("Neurocomputing",),
        generated_queries=(
            GeneratedQuery(
                query_id="q0",
                text="查找今年 Neurocomputing 上的多模态情感识别论文",
                language=QueryLanguage.MIXED,
                purpose=QueryPurpose.PRIMARY,
            ),
        ),
    )


def test_primary_query_uses_audited_semantic_query_and_missing_metadata() -> None:
    query = adapt_query_text(
        "semantic_scholar",
        _intent().generated_queries[0],
        _intent(),
    )

    assert query == "multimodal emotion recognition Neurocomputing Jane Doe"


def test_crossref_keeps_native_metadata_out_of_search_text() -> None:
    query = adapt_query_text(
        "crossref",
        _intent().generated_queries[0],
        _intent(),
    )

    assert query == "multimodal emotion recognition"


def test_focused_query_is_not_rewritten() -> None:
    intent = _intent()
    focused = GeneratedQuery(
        query_id="q1",
        text="audio visual emotion recognition",
        language=QueryLanguage.EN,
        purpose=QueryPurpose.TOPIC,
    )

    assert adapt_query_text("openalex", focused, intent) == focused.text


def test_primary_query_without_semantic_analysis_is_preserved() -> None:
    intent = _intent().model_copy(update={"semantic_query": None})

    assert (
        adapt_query_text("openalex", intent.generated_queries[0], intent)
        == intent.original_query
    )
