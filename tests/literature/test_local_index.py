import json

import pytest

from paper_search.literature.providers.local_index import LocalIndexSource, build_index
from paper_search.literature.search_service import SearchService
from paper_search.models import CreateSearch
from paper_search.planning.planner import QueryPlanner
from paper_search.repository import SearchRepository


@pytest.mark.asyncio
async def test_local_search_persists_new_queries_and_filters_year_without_calling_online(tmp_path):
    corpus = tmp_path / "papers.jsonl"
    corpus.write_text(
        "\n".join(
            json.dumps(paper)
            for paper in [
                {
                    "provider_work_id": "p1",
                    "title": "Keyword regression with explicit years",
                    "year": 2021,
                    "arxiv_id": "2101.12345",
                    "source_url": "https://arxiv.org/abs/2101.12345",
                },
                {
                    "provider_work_id": "p2",
                    "title": "Keyword regression and benchmarking",
                    "year": 2024,
                    "arxiv_id": "2401.12345",
                    "source_url": "https://arxiv.org/abs/2401.12345",
                },
            ]
        )
    )
    path = tmp_path / "papers.sqlite3"
    assert build_index(corpus, path) == 2
    source = LocalIndexSource(path)

    class NoOnlineModel:
        async def augment(self, _):
            pytest.fail("Local index must not call the remote query planner")

    search = SearchService(
        SearchRepository(":memory:"),
        [source],
        planner=QueryPlanner(reference_year=2026, augmenter=NoOnlineModel()),
    )
    assert search.capabilities().local_search_available
    for query in ("keyword regression after 2022", "arXiv:2401.12345"):
        result = await search.search(CreateSearch(query=query, desktop_mode="local"))
        items = search.results(result.id).items
        assert [paper.year for paper in items] == [2024]
        assert result.metrics.api_calls == 0
        assert search.repository.candidate(result.id, items[0].id) is not None
