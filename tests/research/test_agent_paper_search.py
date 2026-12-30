from types import SimpleNamespace

import pytest

from paper_search.config import Settings
from paper_search.research.wiring import _make_search_adapter
from tests.research import fakes


@pytest.mark.asyncio
async def test_research_search_checks_year_and_topic_before_limiting():
    candidate = fakes.fixture_papers()["a"]
    records = [
        candidate.model_copy(update={"year": 2018, "title": "Image classification"}),
        candidate.model_copy(update={"year": 2025, "title": "Database systems", "abstract": None}),
        candidate.model_copy(update={"year": 2025, "title": "Image classification with small datasets"}),
    ]
    received = []

    class Controller:
        async def run(self, intent, budget, use_query_evolution=False):
            received.append(intent)
            return SimpleNamespace(api_calls=1, candidates=records)

    search = _make_search_adapter(Settings(), SimpleNamespace(controller=Controller()), None)
    ctx = fakes.job_context()
    results = await search("查找2025年图像分类的论文", limit=1, ctx=ctx)
    assert received[0].year_from == received[0].year_to == 2025
    assert received[0].semantic_query == "image classification"
    assert [p.title for p in results] == [records[-1].title]
    assert ctx.ledger.usage.api_calls == 1
