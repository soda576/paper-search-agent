import os
import tempfile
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
from paper_search.runtime_config import RuntimeConfigStore
from paper_search.search_jobs import SearchJobService
from paper_search.summaries import PaperSummaryService, SummaryProviderResult
from tests.test_api import FrozenCompetitionController, FrozenP15Client, TwentySource


class BrowserSummaryProvider:
    model = "deepseek-v4-flash"

    async def summarize(self, papers):
        return SummaryProviderResult(
            summaries={
                paper.id: (
                    "该论文围绕图注意力方法展开研究，并依据摘要说明其核心问题与方法设计。"
                )
                for paper in papers
            },
            prompt_tokens=120,
            completion_tokens=45,
        )


fixture_data_dir = os.environ.get("BROWSER_FIXTURE_DATA_DIR")
temporary_data_dir = (
    tempfile.TemporaryDirectory(prefix="paper-search-browser-")
    if not fixture_data_dir
    else None
)
database_path = str(Path(fixture_data_dir or temporary_data_dir.name) / "searches.sqlite3")
Path(database_path).parent.mkdir(parents=True, exist_ok=True)
source = TwentySource()
search_repository = SearchRepository(database_path)
search_service = SearchService(
    search_repository,
    [source],
    planner=QueryPlanner(reference_year=2026),
    controller=FrozenCompetitionController(source),
    p15_final_ranker=P15FinalRanker(FrozenP15Client()),
    p23_output_strategy_enabled=True,
)
summary_service = PaperSummaryService(
    search_repository,
    SummaryCacheRepository(database_path),
    BrowserSummaryProvider(),
)
app = create_app(
    search_service,
    jobs=SearchJobService(SearchJobRepository(database_path), search_service),
    summaries=summary_service,
    library=LibraryService(
        LibraryRepository(database_path),
        search_repository,
        summary_service,
    ),
    runtime_config=RuntimeConfigStore(Path(database_path).parent / "runtime.env"),
    settings=Settings(
        data_dir=Path(database_path).parent,
        selector_provider="custom",
        selector_base_url="https://fixture.example/v1",
        selector_api_key="fixture-only-key",
        selector_model="fixture-model",
    ),
)
