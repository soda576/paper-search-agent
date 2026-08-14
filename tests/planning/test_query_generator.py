import pytest

from paper_search.planning.models import (
    GeneratedQuery,
    ParsedSearchIntent,
    QueryLanguage,
    QueryPurpose,
    QueryTaskType,
)
from paper_search.planning.query_generator import (
    DeterministicQueryGenerator,
    QueryAugmentation,
    citation_seed_query,
    detect_query_language,
    deterministic_search_variant,
    is_probable_title,
)


def make_intent() -> ParsedSearchIntent:
    original = "multimodal depression"
    return ParsedSearchIntent(
        original_query=original,
        generated_queries=(
            GeneratedQuery(
                query_id="q0",
                text=original,
                language=QueryLanguage.EN,
                purpose=QueryPurpose.PRIMARY,
            ),
        ),
    )


def test_generator_always_keeps_original_as_q0() -> None:
    intent = make_intent()
    queries = DeterministicQueryGenerator().generate(intent, QueryAugmentation())

    assert queries[0].query_id == "q0"
    assert queries[0].text == intent.original_query
    assert queries[0].purpose is QueryPurpose.PRIMARY


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "Papers citing the DistilBERT paper after 2022 with more than 50 citations",
            "DistilBERT",
        ),
        ("articles that cite Attention Is All You Need", "Attention Is All You Need"),
        ("查找引用了BERT的论文", "BERT"),
        ("papers about DistilBERT", None),
    ],
)
def test_citation_seed_query_extracts_only_explicit_seed(
    query: str,
    expected: str | None,
) -> None:
    assert citation_seed_query(query) == expected


def test_citation_query_adds_seed_title_lookup() -> None:
    original = "Papers citing the DistilBERT paper after 2022"
    intent = make_intent().model_copy(
        update={
            "original_query": original,
            "task_type": QueryTaskType.METADATA_FILTER,
        }
    )

    queries = DeterministicQueryGenerator().generate(intent, QueryAugmentation())

    assert [(query.text, query.purpose) for query in queries[:2]] == [
        (original, QueryPurpose.PRIMARY),
        ("DistilBERT", QueryPurpose.CITATION_SEED),
    ]


def test_generator_deduplicates_normalized_queries() -> None:
    intent = make_intent()
    augmentation = QueryAugmentation(
        translations=("Speech depression", " speech   depression "),
    )

    queries = DeterministicQueryGenerator().generate(intent, augmentation)

    assert [query.text for query in queries].count("Speech depression") == 1


def test_semantic_topic_query_runs_before_translation_fallback() -> None:
    queries = DeterministicQueryGenerator().generate(
        make_intent(),
        QueryAugmentation(
            translations=("多模态情感识别",),
            topic_queries=("multimodal emotion recognition",),
        ),
    )

    assert [(query.text, query.purpose) for query in queries[1:]] == [
        ("multimodal emotion recognition", QueryPurpose.TOPIC),
        ("多模态情感识别", QueryPurpose.TRANSLATION),
    ]


def test_known_paper_promotes_model_semantic_query_to_semantic_search() -> None:
    intent = make_intent().model_copy(update={"task_type": QueryTaskType.KNOWN_PAPER})
    queries = DeterministicQueryGenerator().generate(
        intent,
        QueryAugmentation(
            semantic_query="BART denoising sequence-to-sequence pretraining",
            topic_queries=("BART model Lewis et al",),
        ),
    )

    assert [(query.text, query.purpose) for query in queries[:3]] == [
        ("multimodal depression", QueryPurpose.PRIMARY),
        (
            "BART denoising sequence-to-sequence pretraining",
            QueryPurpose.TOPIC,
        ),
        ("BART model Lewis et al", QueryPurpose.TOPIC),
    ]


def test_generator_caps_additions_at_eleven_after_q0() -> None:
    augmentation = QueryAugmentation(
        translations=tuple(f"query {index}" for index in range(13))
    )

    queries = DeterministicQueryGenerator().generate(make_intent(), augmentation)

    assert len(queries) == 12
    assert [query.query_id for query in queries] == [
        f"q{index}" for index in range(12)
    ]


def test_empty_augmentation_returns_only_q0() -> None:
    queries = DeterministicQueryGenerator().generate(make_intent(), QueryAugmentation())

    assert len(queries) == 1
    assert queries[0].query_id == "q0"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Attention Is All You Need 论文", "Attention Is All You Need"),
        (
            "查找 BERT: Pre-training of Deep Bidirectional Transformers 论文",
            "BERT Pre-training of Deep Bidirectional Transformers",
        ),
        ("查找 2020 年 Transformer 在 ImageNet 上的论文", "Transformer ImageNet"),
        ("查找多模态抑郁识别论文", None),
        ("graph representation learning", None),
    ],
)
def test_deterministic_search_variant_removes_non_search_terms(
    text: str,
    expected: str | None,
) -> None:
    assert deterministic_search_variant(text) == expected


def test_mixed_query_adds_clean_search_variant_as_q1() -> None:
    original = "Attention Is All You Need 论文"
    intent = make_intent().model_copy(update={"original_query": original})

    queries = DeterministicQueryGenerator().generate(intent, QueryAugmentation())

    assert [(query.query_id, query.text, query.purpose) for query in queries] == [
        ("q0", original, QueryPurpose.PRIMARY),
        ("q1", "Attention Is All You Need", QueryPurpose.TITLE),
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Graph Attention Networks", True),
        ("Deep Residual Learning for Image Recognition", True),
        ("multimodal depression", False),
        ("Find papers about Graph Attention Networks", False),
        ("图注意力网络", False),
    ],
)
def test_probable_title_detection(text: str, expected: bool) -> None:
    assert is_probable_title(text) is expected


def test_english_title_adds_title_match_round() -> None:
    original = "Graph Attention Networks"
    intent = make_intent().model_copy(update={"original_query": original})

    queries = DeterministicQueryGenerator().generate(intent, QueryAugmentation())

    assert [(query.query_id, query.text, query.purpose) for query in queries] == [
        ("q0", original, QueryPurpose.PRIMARY),
        ("q1", original, QueryPurpose.TITLE),
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("多模态抑郁识别", QueryLanguage.ZH),
        ("multimodal depression", QueryLanguage.EN),
        ("多模态 depression", QueryLanguage.MIXED),
    ],
)
def test_query_language_detection_is_deterministic(
    text: str,
    expected: QueryLanguage,
) -> None:
    assert detect_query_language(text) is expected
