from datetime import UTC, datetime
from uuid import UUID

import pytest

from paper_search.models import EvidenceLevel, PaperCandidate, PaperProvenance
from paper_search.planning.models import GeneratedQuery, ParsedSearchIntent, QueryLanguage, QueryPurpose
from paper_search.ranking.pre_ranker import PreRanker


def intent_for(
    query: str, *, year_from: int | None = None, year_to: int | None = None
) -> ParsedSearchIntent:
    return ParsedSearchIntent(
        original_query=query,
        year_from=year_from,
        year_to=year_to,
        generated_queries=(
            GeneratedQuery(
                query_id="q0",
                text=query,
                language=QueryLanguage.EN,
                purpose=QueryPurpose.PRIMARY,
            ),
        ),
    )


def candidate(
    *,
    candidate_id: str = "00000000-0000-0000-0000-000000000001",
    title: str = "Graph Attention Networks",
    year: int | None = 2024,
    venue: str | None = "Journal",
    abstract: str | None = "Graph attention neural network",
    providers: tuple[str, ...] = ("crossref",),
    query_ids: tuple[str, ...] = ("q0",),
    ranks: tuple[int, ...] | None = None,
) -> PaperCandidate:
    ranks = ranks or tuple(1 for _ in providers)
    provenance = [
        PaperProvenance(
            provider=provider,
            provider_work_id=f"{provider}-{index}",
            source_url=f"https://example.test/{provider}",
            query_id=query_ids[index % len(query_ids)],
            provider_rank=ranks[index],
            retrieved_at=datetime(2026, 7, 23, tzinfo=UTC),
        )
        for index, provider in enumerate(providers)
    ]
    return PaperCandidate(
        id=UUID(candidate_id),
        doi="10.1000/example",
        title=title,
        authors=("Ada Lovelace",),
        year=year,
        venue=venue,
        abstract=abstract,
        source_url="https://example.test/paper",
        evidence_level=EvidenceLevel.ABSTRACT if abstract else EvidenceLevel.METADATA,
        provenance=provenance,
    )


def test_cross_source_title_match_uses_normalized_hits_and_fixed_score() -> None:
    strong = candidate(
        title="Graph Attention Networks",
        providers=("openalex", "semantic_scholar"),
        query_ids=("q0", "q1"),
    )
    weak = candidate(
        candidate_id="00000000-0000-0000-0000-000000000002",
        title="Unrelated paper",
        abstract=None,
    )

    ranked = PreRanker().rank(intent_for("graph attention networks"), [weak, strong])

    assert ranked[0].candidate.id == strong.id
    assert ranked[0].features["cross_source_hits"] == pytest.approx(2 / 3)
    assert ranked[0].features["cross_query_hits"] == pytest.approx(2 / 3)
    assert ranked[0].features["title_coverage"] == 1.0
    assert ranked[0].features["evidence_coverage"] == 1.0
    assert ranked[0].score == pytest.approx(
        0.15 + 0.15 * 2 / 3 + 0.10 * 2 / 3 + 0.30 + 0.15 + 0.10 + 0.05
    )


def test_year_mismatch_scores_zero_when_intent_has_year_constraint() -> None:
    matching = candidate(candidate_id="00000000-0000-0000-0000-000000000002", year=2024)
    missing = candidate(candidate_id="00000000-0000-0000-0000-000000000003", year=None)
    out_of_range = candidate(candidate_id="00000000-0000-0000-0000-000000000004", year=2020)

    ranked = PreRanker().rank(
        intent_for("graph attention", year_from=2023, year_to=2025),
        [missing, out_of_range, matching],
    )

    by_id = {item.candidate.id: item for item in ranked}
    assert by_id[matching.id].features["year_match"] == 1.0
    assert by_id[missing.id].features["year_match"] == 0.0
    assert by_id[out_of_range.id].features["year_match"] == 0.0


def test_missing_abstract_remains_ranked_and_only_reduces_completeness() -> None:
    without_abstract = candidate(abstract=None)

    ranked = PreRanker().rank(intent_for("graph attention"), [without_abstract])

    assert [item.candidate.id for item in ranked] == [without_abstract.id]
    assert ranked[0].features["metadata_completeness"] == 0.75


def test_equal_scores_sort_by_uuid_string() -> None:
    later_id = candidate(candidate_id="00000000-0000-0000-0000-00000000000b", providers=())
    earlier_id = candidate(candidate_id="00000000-0000-0000-0000-00000000000a", providers=())

    ranked = PreRanker().rank(intent_for("graph attention"), [later_id, earlier_id])

    assert [item.candidate.id for item in ranked] == [earlier_id.id, later_id.id]


def test_empty_provenance_is_safe_and_has_no_provider_or_cross_hit_credit() -> None:
    without_provenance = candidate(providers=())

    ranked = PreRanker().rank(intent_for("graph attention"), [without_provenance])

    assert ranked[0].features["provider_rr"] == 0.0
    assert ranked[0].features["cross_source_hits"] == 0.0
    assert ranked[0].features["cross_query_hits"] == 0.0


def test_supplemental_query_can_raise_title_coverage_without_changing_default() -> None:
    paper = candidate(title="An Image is Worth 16x16 Words")
    search_intent = intent_for("查找纯 Transformer 图像分类论文")
    ranker = PreRanker()

    default = ranker.rank(search_intent, [paper])[0]
    evolved = ranker.rank(
        search_intent,
        [paper],
        supplemental_queries=("An Image is Worth 16x16 Words Vision Transformer",),
    )[0]

    assert default.features["title_coverage"] == 0
    assert evolved.features["title_coverage"] > 0
    assert evolved.score > default.score


def test_semantic_query_outranks_generic_high_provider_rank_record() -> None:
    search_intent = intent_for("查找图神经网络论文").model_copy(
        update={
            "semantic_query": "graph neural networks",
            "topics": ("graph neural networks",),
        }
    )
    generic = candidate(
        title="Editorial Board",
        abstract=None,
        ranks=(1,),
    )
    relevant = candidate(
        candidate_id="00000000-0000-0000-0000-000000000002",
        title="Collaborative Graph Neural Networks for Augmented Graphs",
        ranks=(10,),
    )

    ranked = PreRanker().rank(search_intent, [generic, relevant])

    assert ranked[0].candidate.id == relevant.id
    assert ranked[0].features["title_coverage"] == 1.0
    assert ranked[1].features["title_coverage"] == 0.0


def test_generated_title_query_scores_mixed_language_exact_title() -> None:
    search_intent = intent_for(
        "Generative Adversarial Networks 生成对抗网络"
    ).model_copy(
        update={
            "generated_queries": (
                GeneratedQuery(
                    query_id="q0",
                    text="Generative Adversarial Networks 生成对抗网络",
                    language=QueryLanguage.MIXED,
                    purpose=QueryPurpose.PRIMARY,
                ),
                GeneratedQuery(
                    query_id="q1",
                    text="Generative Adversarial Networks",
                    language=QueryLanguage.EN,
                    purpose=QueryPurpose.TITLE,
                ),
            )
        }
    )

    scored = PreRanker().rank(
        search_intent,
        [candidate(title="Generative Adversarial Networks")],
    )[0]

    assert scored.features["title_coverage"] == 1.0
