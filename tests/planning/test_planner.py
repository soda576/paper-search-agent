from datetime import date

import pytest

from paper_search.models import CreateSearch
from paper_search.planning import QueryPlanner as PublicQueryPlanner
from paper_search.planning.models import CriterionKind
from paper_search.planning.planner import QueryPlanner
from paper_search.planning.provider import QueryAnalysisProviderError
from paper_search.planning.query_generator import QueryAugmentation


class FailingAugmenter:
    async def augment(self, _intent):
        raise RuntimeError("provider unavailable")


def test_query_planner_is_exported_from_planning_package() -> None:
    assert PublicQueryPlanner is QueryPlanner


@pytest.mark.asyncio
async def test_planner_preserves_evaluation_publication_cutoff() -> None:
    planner = QueryPlanner(reference_year=2026)

    intent = await planner.plan(
        CreateSearch(
            query="papers about data pruning",
            published_before=date(2024, 10, 1),
        )
    )

    assert intent.published_before == date(2024, 10, 1)


@pytest.mark.asyncio
async def test_planner_falls_back_when_augmentation_fails() -> None:
    planner = QueryPlanner(reference_year=2026, augmenter=FailingAugmenter())

    intent = await planner.plan(CreateSearch(query="语音文本多模态抑郁识别"))

    assert intent.generated_queries[0].text == "语音文本多模态抑郁识别"
    assert intent.warnings[-1].code == "QUERY_AUGMENTATION_FAILED"


@pytest.mark.asyncio
async def test_planner_records_safe_query_augmentation_diagnostic() -> None:
    class DiagnosingAugmenter:
        async def augment(self, _intent):
            raise QueryAnalysisProviderError(
                error_type="HTTP_STATUS",
                safe_error_code="HTTP_429",
                attempt_number=3,
                model="deepseek-v4-pro",
                http_status=429,
            )

    intent = await QueryPlanner(
        reference_year=2026,
        augmenter=DiagnosingAugmenter(),
    ).plan(CreateSearch(query="语音文本多模态抑郁识别"))

    warning = intent.warnings[-1]
    assert warning.code == "QUERY_AUGMENTATION_FAILED"
    assert warning.error_type == "HTTP_STATUS"
    assert warning.http_status == 429
    assert warning.attempt_number == 3
    assert warning.model == "deepseek-v4-pro"
    assert warning.safe_error_code == "HTTP_429"


@pytest.mark.asyncio
async def test_augmented_queries_cannot_replace_explicit_years() -> None:
    class StaticAugmenter:
        async def augment(self, _intent):
            return QueryAugmentation(translations=("multimodal depression",))

    planner = QueryPlanner(reference_year=2026, augmenter=StaticAugmenter())
    intent = await planner.plan(
        CreateSearch(query="2022年以来的多模态抑郁识别", year_from=2023)
    )

    assert intent.year_from == 2023


@pytest.mark.asyncio
async def test_model_cannot_replace_deterministic_current_year() -> None:
    class StaleAugmenter:
        async def augment(self, _intent):
            return QueryAugmentation(year_from=2024, year_to=2024)

    intent = await QueryPlanner(
        reference_year=2026,
        augmenter=StaleAugmenter(),
    ).plan(CreateSearch(query="查找今年的多模态情感识别论文"))

    assert (intent.year_from, intent.year_to) == (2026, 2026)


@pytest.mark.asyncio
async def test_planner_builds_criteria_for_all_explicit_constraints() -> None:
    planner = QueryPlanner(reference_year=2026)

    intent = await planner.plan(
        CreateSearch(query="2021至2025年期刊论文，排除综述，中科院二区及以上")
    )

    assert [criterion.kind for criterion in intent.verification_criteria] == [
        CriterionKind.YEAR,
        CriterionKind.PUBLICATION_TYPE,
        CriterionKind.EXCLUSION,
        CriterionKind.QUALITY,
    ]


@pytest.mark.asyncio
async def test_planner_keeps_citation_threshold_as_hard_criterion() -> None:
    intent = await QueryPlanner(reference_year=2026).plan(
        CreateSearch(query="Papers citing DistilBERT after 2022 with more than 50 citations")
    )

    assert intent.citation_count_min == 51
    criterion = next(
        item
        for item in intent.verification_criteria
        if item.kind is CriterionKind.CITATION_COUNT
    )
    assert criterion.value == "51"


@pytest.mark.asyncio
async def test_planner_assigns_stable_criteria_and_query_ids() -> None:
    class StaticAugmenter:
        async def augment(self, _intent):
            return QueryAugmentation(
                topics=("depression detection",),
                topic_queries=("depression detection",),
            )

    planner = QueryPlanner(reference_year=2026, augmenter=StaticAugmenter())
    command = CreateSearch(query="2022年以来的多模态抑郁识别")

    first = await planner.plan(command)
    second = await planner.plan(command)

    assert first.model_dump() == second.model_dump()
    assert [item.criterion_id for item in first.verification_criteria] == ["c0", "c1"]
    assert first.verification_criteria[1].kind is CriterionKind.TOPIC
    assert [item.query_id for item in first.generated_queries] == ["q0", "q1"]


@pytest.mark.asyncio
async def test_planner_preserves_named_venue_and_uses_topic_query() -> None:
    class StaticAugmenter:
        async def augment(self, _intent):
            return QueryAugmentation(
                semantic_query="multimodal emotion recognition",
                topics=("multimodal emotion recognition",),
                venues=("Neurocomputing",),
                year_from=2026,
                year_to=2026,
                topic_queries=("multimodal emotion recognition",),
            )

    intent = await QueryPlanner(
        reference_year=2026,
        augmenter=StaticAugmenter(),
    ).plan(
        CreateSearch(
            query="查找2026年的Neurocomputing上的多模态情感识别论文",
            use_crawler=True,
        )
    )

    assert intent.venues == ("Neurocomputing",)
    assert [item.kind for item in intent.verification_criteria] == [
        CriterionKind.YEAR,
        CriterionKind.VENUE,
        CriterionKind.TOPIC,
    ]
    assert [(item.text, item.purpose.value) for item in intent.generated_queries] == [
        ("查找2026年的Neurocomputing上的多模态情感识别论文", "PRIMARY"),
        ("multimodal emotion recognition", "TOPIC"),
    ]
