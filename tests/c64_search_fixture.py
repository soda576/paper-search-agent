"""Offline C64 demo: controlled metadata and one simulated ranker provider response."""

from pathlib import Path

from paper_search.api import create_app
from paper_search.config import Settings
from paper_search.library import LibraryService
from paper_search.literature.search_service import SearchService
from paper_search.planning.planner import QueryPlanner
from paper_search.ranking.p15_final_ranker import P15FinalRanker
from paper_search.repository import (
    LibraryRepository,
    SearchJobRepository,
    SearchRepository,
    SummaryCacheRepository,
)
from paper_search.research.repository import ResearchRepository
from paper_search.research.wiring import build_research_services
from paper_search.search_jobs import SearchJobService
from paper_search.summaries import PaperSummaryService
from tests.literature.test_search_service import FixtureController, fixed_execution
from tests.ranking.test_p15_final_ranker import FrozenP15Client, _candidates
from tests.test_api import ApiSummaryProvider


class ControlledController(FixtureController):
    query_evolver = object()
    citation_expander = object()

    def __init__(self):
        candidates = [
            item.model_copy(update={
                "title": f"[CONTROLLED — 非真实学术结果] Graph attention {index}",
                "abstract": f"Controlled metadata {index}; offline C64 product demonstration.",
            })
            for index, item in enumerate(_candidates(100), start=1)
        ]
        super().__init__(fixed_execution().model_copy(update={"candidates": tuple(candidates)}))

    async def continue_with_crawler(self, _intent, initial, _budget, **_kwargs):
        return initial

    async def continue_with_expansion(self, _intent, initial, _seeds, _budget, **_kwargs):
        return initial


def build_fixture(data_dir: Path):
    data_dir.mkdir(parents=True, exist_ok=True)
    database = str(data_dir / "controlled.sqlite3")
    searches = SearchRepository(database)
    ranker = FrozenP15Client()
    service = SearchService(
        searches, [], planner=QueryPlanner(reference_year=2026),
        controller=ControlledController(), p15_final_ranker=P15FinalRanker(ranker),
        p23_output_strategy_enabled=True,
    )
    summaries = PaperSummaryService(searches, SummaryCacheRepository(database), ApiSummaryProvider())
    library = LibraryService(LibraryRepository(database), searches, summaries)
    settings = Settings(data_dir=data_dir, selector_provider="custom", selector_base_url=None,
                        selector_api_key=None, selector_model=None)
    research = build_research_services(
        settings, ResearchRepository(str(data_dir / "controlled-research.sqlite3")),
        searches=service, library=library,
    )
    app = create_app(
        service, jobs=SearchJobService(SearchJobRepository(database), service),
        summaries=summaries, library=library, settings=settings, research=research,
    )
    app.state.controlled_ranker = ranker
    return app
