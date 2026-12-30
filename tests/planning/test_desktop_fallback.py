import pytest

from paper_search.models import CreateSearch
from paper_search.planning.models import CriterionKind, QueryPurpose
from paper_search.planning.planner import QueryPlanner
from paper_search.planning.source_query_adapter import adapt_query_text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "topic", "venue"),
    [
        (
            "查找2026年发表在neurocomputing期刊中的有关于情感计算的论文",
            "affective computing",
            "neurocomputing",
        ),
        ("查找2024年发表在Neurocomputing期刊中的图像分割论文", "image segmentation", "Neurocomputing"),
        ("查找2025年发表在Neurocomputing期刊中的语音识别论文", "speech recognition", "Neurocomputing"),
        ("查找2026年发表在Neural Computation期刊的情感计算论文", "affective computing", "Neural Computation"),
        ("multimodal sentiment analysis\n追加条件：2024 年以来的论文", "multimodal sentiment analysis", None),
        ("graph attention networks\n追加条件：2020 年以后", "graph attention networks", None),
    ],
)
async def test_desktop_preserves_topic_under_filters(query, topic, venue):
    intent = await QueryPlanner(reference_year=2026).plan(CreateSearch(query=query, desktop_mode="deep"))
    assert intent.venues == ((venue,) if venue else ())
    filters = {(c.kind, c.value) for c in intent.verification_criteria if c.required}
    assert (CriterionKind.TOPIC, topic) in filters
    if venue:
        assert (CriterionKind.VENUE, venue) in filters
    assert adapt_query_text("openalex", intent.generated_queries[0], intent) == topic
    assert all(q.purpose != QueryPurpose.TITLE for q in intent.generated_queries)


@pytest.mark.asyncio
async def test_desktop_separates_modalities_from_task():
    intent = await QueryPlanner(reference_year=2026).plan(
        CreateSearch(query="找十篇语音和文本双模态的抑郁检测论文", desktop_mode="balanced")
    )
    assert intent.topics == ("depression detection",)
    assert intent.modalities == ("speech", "text")
    assert intent.semantic_query == "speech text depression detection"


@pytest.mark.asyncio
async def test_described_invention_searches_content_instead_of_title():
    intent = await QueryPlanner(reference_year=2026).plan(
        CreateSearch(
            query="查找2017年提出Transformer，用自注意力代替传统循环神经网络的论文", desktop_mode="balanced"
        )
    )
    assert intent.semantic_query == "Transformer attention"
    assert intent.topics == ("Transformer",)
    assert intent.title_hint is None
    assert len(intent.generated_queries) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("sufficient", [True, False])
async def test_skip_only_rate_limited_retry_when_other_sources_fully_match(sufficient):
    import asyncio

    import httpx

    from paper_search.config import Settings
    from paper_search.literature.providers.semantic_scholar import SemanticScholarSource
    from paper_search.literature.search_service import SearchService
    from paper_search.repository import SearchRepository
    from tests.literature.test_candidate_pool import paper

    calls = []
    limited = asyncio.Event()

    def rate_limited(request):
        calls.append(request)
        limited.set()
        return httpx.Response(429)

    class OpenAlex:
        name = "openalex"

        async def search(self, query, *, ledger):
            await ledger.reserve()
            await limited.wait()
            return [paper(title="Graph attention" if sufficient else "Other subject")]

    source = SemanticScholarSource(
        Settings(), transport=httpx.MockTransport(rate_limited), retry_backoff_seconds=0.2
    )
    service = SearchService(
        SearchRepository(":memory:"), [OpenAlex(), source], planner=QueryPlanner(reference_year=2026)
    )
    await service.search(CreateSearch(query="graph attention", top_k=1, desktop_mode="balanced"))
    assert len(calls) == (1 if sufficient else 2)


@pytest.mark.asyncio
async def test_dual_modal_search_requires_combined_speech_and_text_evidence():
    from dataclasses import replace

    from paper_search.literature.search_service import SearchService
    from paper_search.repository import SearchRepository
    from tests.literature.test_candidate_pool import paper

    class OpenAlex:
        name = "openalex"

        async def search(self, query, *, ledger):
            await ledger.reserve()
            return [
                replace(paper(title=title, doi=f"10.1000/{n}", provider_work_id=str(n)), abstract=None)
                for n, title in enumerate(
                    [
                        "Speech vs. text for depression detection",
                        "Multimodal speech, facial and text fusion for depression detection",
                        "Multimodal speech and text fusion for depression detection",
                    ]
                )
            ]

    service = SearchService(
        SearchRepository(":memory:"), [OpenAlex()], planner=QueryPlanner(reference_year=2026)
    )
    result = await service.search(
        CreateSearch(query="语音和文本双模态抑郁检测", top_k=1, desktop_mode="balanced")
    )
    assert [p.title for p in service.results(result.id).items] == [
        "Multimodal speech and text fusion for depression detection"
    ]


@pytest.mark.asyncio
async def test_paper_quota_omits_supplement_records_but_keeps_the_paper():
    from dataclasses import replace

    from paper_search.literature.search_service import SearchService
    from paper_search.repository import SearchRepository
    from tests.literature.test_candidate_pool import paper

    class OpenAlex:
        name = "openalex"

        async def search(self, query, *, ledger):
            await ledger.reserve()
            return [
                replace(
                    paper(title="Multimodal sentiment analysis: public reproducibility package"),
                    abstract="This record provides a reproducibility package for our work.",
                ),
                paper(title="Multimodal sentiment analysis", doi="10.1000/other", provider_work_id="W2"),
            ]

    service = SearchService(
        SearchRepository(":memory:"), [OpenAlex()], planner=QueryPlanner(reference_year=2026)
    )
    result = await service.search(CreateSearch(query="多模态情感分析", top_k=2, desktop_mode="balanced"))
    papers = service.results(result.id)
    assert [p.title for p in papers.items] == ["Multimodal sentiment analysis"]
    assert not papers.additional_items


@pytest.mark.asyncio
@pytest.mark.parametrize(("text", "keywords"), [
    ("查找 2022 年在图像分类上使用多尺度特征融合的论文", {"image", "classification"}),
    ("查找 2021 年采用 ConvMixer 用于目标检测的论文", {"convmixer", "object", "detection"}),
    ("查找 EfficientNet 论文：使用复合缩放", {"efficientnet"}),
    ("Learning Deep Representations 论文", {"learning", "deep", "representations"}),
])
async def test_desktop_description_keeps_content_alongside_year(text, keywords):
    intent = await QueryPlanner(reference_year=2026).plan(CreateSearch(query=text, desktop_mode="balanced"))
    assert keywords <= set((intent.semantic_query or "").lower().split())
    assert any(c.kind is CriterionKind.TOPIC and c.required for c in intent.verification_criteria)


@pytest.mark.asyncio
@pytest.mark.parametrize("sufficient", [True, False])
async def test_balanced_search_waits_for_slow_source_when_evidence_is_missing(sufficient):
    import asyncio

    from paper_search.literature.search_service import SearchService
    from paper_search.repository import SearchRepository
    from tests.literature.test_candidate_pool import paper

    completed = []

    class First:
        name = "openalex"

        async def search(self, query, *, ledger):
            await ledger.reserve()
            return [paper(title="Graph attention" if sufficient else "Unrelated")]

    class Second:
        name = "semantic_scholar"

        async def search(self, query, *, ledger):
            await ledger.reserve()
            await asyncio.sleep(0.45)
            completed.append(True)
            return [paper(title="Graph attention", provider_work_id="W2", doi="10.1000/other")]

    service = SearchService(SearchRepository(":memory:"), [First(), Second()],
                            planner=QueryPlanner(reference_year=2026))
    result = await service.search(CreateSearch(query="graph attention", top_k=1, desktop_mode="balanced"))
    assert [item.title for item in service.results(result.id).items] == ["Graph attention"]
    assert bool(completed) is not sufficient


@pytest.mark.asyncio
async def test_trailing_acronym_keeps_the_domain_to_avoid_namesakes():
    query = "查找2022年在 Document Understanding 上训练，并在 FUNSD 上验证的 HAT 论文"
    intent = await QueryPlanner(reference_year=2026).plan(CreateSearch(query=query, desktop_mode="balanced"))
    assert intent.semantic_query == "HAT Document Understanding"
    assert intent.topics == ("HAT Document Understanding",)


@pytest.mark.asyncio
async def test_long_description_keeps_distinctive_late_terms():
    from paper_search.literature.search_service import SearchService

    query = ("Find the 2019 paper that casts every text-based NLP problem into a unified text-to-text "
             "format and introduces the Colossal Clean Crawled Corpus")
    planned = await QueryPlanner(reference_year=2026).plan(CreateSearch(query=query, desktop_mode="balanced"))
    intent = SearchService._desktop_intent(planned)
    assert "Colossal Clean Crawled Corpus" in adapt_query_text(
        "openalex", intent.generated_queries[0], intent
    )
