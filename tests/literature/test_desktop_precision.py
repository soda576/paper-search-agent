import httpx
import pytest

from paper_search.config import Settings
from paper_search.literature.providers.openalex import OpenAlexSource
from paper_search.literature.search_service import SearchService
from paper_search.models import CreateSearch
from paper_search.planning.planner import QueryPlanner
from paper_search.repository import SearchRepository


def work(i, title, year, arxiv=None, *, source="conference", author="Ada Baker"):
    return {
        "id": f"https://openalex.org/W{i}", "title": title, "publication_year": year,
        "doi": f"https://doi.org/10.1000/{i}",
        "authorships": [{"author": {"display_name": author}}],
        "primary_location": {"source": {"type": source, "display_name": "Example"}},
        "abstract_inverted_index": {word: [j] for j, word in enumerate(title.split())},
        "locations": [{"landing_page_url": f"https://arxiv.org/abs/{arxiv}"}] if arxiv else [],
    }


async def search(query, records, calls):
    def handler(req):
        calls.append(req.url.params)
        filters = req.url.params.get("filter", "")
        rows = [r for r in records if "to_publication_date:2021-12-31" not in filters
                or r["publication_year"] <= 2021]
        return httpx.Response(200, json={"results": rows})

    source = OpenAlexSource(Settings(), transport=httpx.MockTransport(handler))
    service = SearchService(SearchRepository(":memory:"), [source], planner=QueryPlanner(reference_year=2026))
    result = await service.search(CreateSearch(query=query, desktop_mode="balanced", top_k=10))
    return service.results(result.id).items


@pytest.mark.asyncio
async def test_preprint_year_is_not_the_journal_year():
    records = [work(1, "Sparse image classification", 2022, "2112.01234"),
               work(2, "Other image classification", 2022, "2201.01555")]
    found = await search("查找 2021 年使用稀疏编码进行图像分类的论文", records, [])
    assert len(found) == 1
    assert found[0].year == 2021 and found[0].venue == "arXiv"
    assert found[0].arxiv_id == "2112.01234" and found[0].doi is None
    assert found[0].source_url == "https://arxiv.org/abs/2112.01234"
    calls = []
    assert not await search("查找 2021 年正式发表的使用稀疏编码进行图像分类的论文", records, calls)
    assert all("2022-12-31" not in c.get("filter", "") for c in calls)


@pytest.mark.asyncio
async def test_topic_results_skip_book_and_duplicate_editions():
    rows = [work(1, "Graph learning", 2021, source="ebook platform"),
            work(2, "Graph learning: a survey", 2020, "2004.00112", source="repository"),
            work(3, "Graph learning: a survey", 2021),
            work(4, "Graph learning in medicine", 2021)]
    result = await search("graph learning", rows, [])
    assert {x.title for x in result} == {"Graph learning: a survey", "Graph learning in medicine"}
    assert len(result) == 2


@pytest.mark.asyncio
async def test_same_title_with_different_authors_does_not_collapse():
    title = "Graph Learning with Neighborhoods"
    rows = [work(1, title, 2021, "2101.00123", source="repository"), work(2, title, 2022),
            work(3, title, 2022, author="Other Author")]
    result = await search(title, rows, [])
    assert len(result) == 2
    assert any(p.arxiv_id == "2101.00123" and p.doi == "10.1000/2" for p in result)
    assert any(p.authors == ("Other Author",) and not p.arxiv_id for p in result)


@pytest.mark.asyncio
@pytest.mark.parametrize(("title","expected"), [("A graph model",True), ("Unrelated title",False)])
async def test_arxiv_metadata_requires_identity_and_title(title, expected):
    from paper_search.literature.providers.arxiv import ArxivSource

    def handler(req):
        assert str(req.url) == "https://arxiv.org/abs/2012.00123"
        return httpx.Response(200, text=f"""
            <meta name="citation_arxiv_id" content="2012.00123"/>
            <meta name="citation_title" content="{title}"/>
            <meta name="citation_abstract" content="Graphs &amp; data."/>""")

    provider = ArxivSource(Settings(), transport=httpx.MockTransport(handler))
    assert await provider.abstract_by_id("2012.00123", "A graph model") == (
        "Graphs & data." if expected else None
    )
    assert await provider.abstract_by_id("../other", title) is None


@pytest.mark.asyncio
async def test_hyphenated_terms_count_as_the_same_evidence():
    records = [work(1, "Real-time object detection on a single chip", 2021)]
    result = await search("查找 2021 年使用芯片进行实时目标检测的论文", records, [])
    assert len(result) == 1


@pytest.mark.asyncio
async def test_original_claim_beats_followup_and_never_relaxes_year():
    continuation = work(1, "Graph alignment revisited", 2021)
    continuation["cited_by_count"] = 100
    continuation["abstract_inverted_index"] = {"Graph": [0], "alignment": [1], "was": [2], "proposed": [3]}
    original = work(2, "Graph alignment for networks", 2021)
    original["abstract_inverted_index"] = {
        "We": [0], "introduce": [1], "graph": [2], "alignment": [3], "for": [4], "networks": [5],
    }
    original["cited_by_count"] = 2000
    outside = work(3, "Graph alignment", 2023)
    outside["cited_by_count"] = 100000
    result = await search("查找 2021 年提出 Graph alignment 的论文", [continuation, original, outside], [])
    assert result[0].title == original["title"]
    assert all(p.year == 2021 for p in result)


@pytest.mark.parametrize(("text", "expected"), [
    ("查找 2022 年使用多任务弱监督训练、无需微调的语音识别论文", True),
    ("查找 ECCV 2020 通过采样并聚合邻域特征生成嵌入的 GraphLearn 论文", True),
    ("查找 2022 年使用多任务训练的语音识别相关论文", False),
    ("查找 2022 年使用多任务训练的语音识别综述论文", False),
    ("查找 2022 年使用多任务训练的十篇语音识别论文", False),
])
@pytest.mark.asyncio
async def test_descriptive_query_can_end_with_model_or_task(text, expected):
    from paper_search.planning.task_router import original_description

    intent = await QueryPlanner(reference_year=2026).plan(CreateSearch(query=text))
    assert original_description(intent) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("outage", [True, False])
async def test_retry_filters_after_outage_but_relax_after_true_empty(outage):
    filters = []

    def handler(req):
        if req.url.path.endswith("sources"):
            return httpx.Response(200, json={"results": [{"id": "S42", "display_name": "Neurocomputing"}]})
        filters.append(req.url.params.get("filter", ""))
        if len(filters) == 1:
            if outage:
                raise TimeoutError
            return httpx.Response(200, json={"results": []})
        row = work(19, "Adaptive image segmentation", 2024, source="journal")
        row["primary_location"]["source"]["display_name"] = "Neurocomputing"
        return httpx.Response(200, json={"results": [row]})

    source = OpenAlexSource(Settings(), transport=httpx.MockTransport(handler))
    service = SearchService(SearchRepository(":memory:"), [source], planner=QueryPlanner(reference_year=2026))
    result = await service.search(CreateSearch(query="查找2024年发表在Neurocomputing期刊中的图像分割论文",
                                               desktop_mode="balanced", top_k=10))
    assert len(filters) == 2
    assert ("primary_location.source.id:S42" in filters[-1]) == outage
    assert ("to_publication_date:2024-12-31" in filters[-1]) == outage
    assert len(service.results(result.id).items) == 1


@pytest.mark.asyncio
async def test_original_method_details_beat_a_highly_cited_neighbor():
    near = work(1, "Video indexing for text retrieval", 2020)
    near["cited_by_count"] = 50000
    lead = work(2, "Late interaction for text retrieval", 2020)
    lead["cited_by_count"] = 100
    lead["abstract_inverted_index"] = {
        "late": [0], "interaction": [1], "independent": [2], "encoding": [3],
    }
    result = await search(
        "Find the 2020 paper that uses late interaction with independent encoding for text retrieval",
        [near, lead],
        [],
    )
    assert result[0].title == lead["title"]


@pytest.mark.asyncio
async def test_venue_in_description_breaks_tie_between_similar_papers():
    other = work(1, "Learning graph representations", 2020)
    target = work(2, "Learning graph representations efficiently", 2020)
    target["primary_location"]["source"]["display_name"] = "Nature"
    results = await search(
        "Find the 2020 Nature paper on learning graph representations", [other, target], []
    )
    assert results[0].venue == "Nature"


@pytest.mark.asyncio
async def test_empty_title_index_can_recover_exact_title_without_accepting_mentions():
    calls = []
    def handler(req):
        calls.append(req.url.params)
        rows = [] if "title.search:" in req.url.params.get("filter", "") else [
            work(1, "Extending Unsupervised Video Retrieval", 2021),
            work(2, "Unsupervised Video Retrieval", 2020),
        ]
        return httpx.Response(200, json={"results": rows})

    source = OpenAlexSource(Settings(), transport=httpx.MockTransport(handler))
    service = SearchService(SearchRepository(":memory:"), [source], planner=QueryPlanner(reference_year=2026))
    result = await service.search(CreateSearch(query="Unsupervised Video Retrieval", desktop_mode="balanced"))
    assert [x.title for x in service.results(result.id).items] == ["Unsupervised Video Retrieval"]
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_natural_question_drops_instruction_but_keeps_subject_for_verification():
    calls = []
    results = await search("Which papers study long document summarization with sparse attention?",
                           [work(1, "Long document summarization with sparse attention", 2022),
                            work(2, "Sparse attention for image classification", 2022)], calls)
    assert calls[0]["search"] == "long document summarization sparse attention"
    assert [p.doi for p in results] == ["10.1000/1"]


@pytest.mark.asyncio
async def test_bilingual_exact_name_prefers_earlier_identical_title():
    records = [work(1, "Graph Attention Networks", 2023), work(2, "Graph Attention Networks", 2017)]
    results = await search("Graph Attention Networks 图注意力网络", records, [])
    assert results[0].year == 2017


@pytest.mark.asyncio
async def test_rate_limit_reuses_pause_and_recovers_exact_title_from_arxiv(monkeypatch):
    from paper_search.literature.providers.arxiv import ArxivSource
    from paper_search.orchestration.budget import AsyncRateGate

    now = 1000
    calls = []
    monkeypatch.setattr("paper_search.literature.providers.openalex.monotonic", lambda: now, raising=False)

    def handler(req):
        calls.append(req.url.host)
        if req.url.host == "api.openalex.org":
            return httpx.Response(429, headers={"Retry-After": "30"})
        return httpx.Response(200, text='''
            <feed xmlns="http://www.w3.org/2005/Atom">
                <entry><id>https://arxiv.org/abs/2101.00112</id><title>Fast Graph Alignment</title>
                <published>2021-01-01T00:00:00Z</published><summary>A graph.</summary></entry>
                <entry><id>https://arxiv.org/abs/2101.00113</id><title>Fast Graph Alignment Revisited</title>
                <published>2021-01-01T00:00:00Z</published></entry>
            </feed>''')

    transport = httpx.MockTransport(handler)
    sources = [
        OpenAlexSource(Settings(), transport=transport),
        ArxivSource(Settings(), transport=transport, rate_gate=AsyncRateGate(0)),
    ]
    service = SearchService(SearchRepository(":memory:"), sources, planner=QueryPlanner(reference_year=2026))
    for now in (1000, 1010, 1031):  # noqa: B007 - consumed by the patched clock
        result = await service.search(
            CreateSearch(query="Fast Graph Alignment", desktop_mode="balanced", refresh=True)
        )
        assert [p.arxiv_id for p in service.results(result.id).items] == ["2101.00112"]
    assert calls.count("api.openalex.org") == 2


@pytest.mark.asyncio
async def test_unidentified_conference_copy_does_not_hide_linked_preprint():
    article = work(1, "Graph alignment", 2021)
    article.pop("doi")
    preprint = work(2, "Graph alignment", 2021, "2101.00112", source="repository")
    preprint["doi"] = "https://doi.org/10.48550/arxiv.2101.00112"
    results = await search("graph alignment", [article, preprint], [])
    assert len(results) == 1
    assert results[0].arxiv_id == "2101.00112"
