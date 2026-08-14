from collections.abc import Sequence

from pydantic import BaseModel

from paper_search.agents.crawler import (
    BoundedCrawler,
    CrawlerAction,
    CrawlerDecision,
    CrawlerGoal,
    CrawlerQueryType,
    CrawlerTrace,
)
from paper_search.models import PaperCandidate
from paper_search.planning.models import (
    GeneratedQuery,
    ParsedSearchIntent,
    QueryPurpose,
)
from paper_search.planning.query_generator import (
    detect_query_language,
    is_probable_title,
)


class QueryEvolution(BaseModel):
    queries: tuple[GeneratedQuery, ...]
    decision: CrawlerDecision
    trace: CrawlerTrace


class QueryEvolver:
    def __init__(self, crawler: BoundedCrawler) -> None:
        self.crawler = crawler

    async def evolve(
        self,
        intent: ParsedSearchIntent,
        high_results: Sequence[PaperCandidate],
        history: Sequence[CrawlerDecision] = (),
        *,
        goal: CrawlerGoal | None = None,
    ) -> QueryEvolution:
        outcome = await self.crawler.decide(
            intent,
            high_results,
            history,
            goal=goal,
        )
        queries: tuple[GeneratedQuery, ...] = ()
        if outcome.decision.action is CrawlerAction.SEARCH:
            query_id = f"q{len(intent.generated_queries) + len(history)}"
            text = outcome.decision.query or ""
            queries = (
                GeneratedQuery(
                    query_id=query_id,
                    text=text,
                    language=detect_query_language(text),
                    purpose=(
                        QueryPurpose.TITLE
                        if (
                            outcome.decision.query_type is CrawlerQueryType.TITLE
                            or (
                                outcome.decision.query_type is None
                                and is_probable_title(text)
                            )
                        )
                        else (
                            QueryPurpose.METHOD
                            if outcome.decision.query_type
                            is CrawlerQueryType.METHOD
                            else QueryPurpose.APPLICATION
                            if outcome.decision.query_type
                            is CrawlerQueryType.APPLICATION
                            else QueryPurpose.LIMITATION
                            if outcome.decision.query_type
                            is CrawlerQueryType.LIMITATION
                            else QueryPurpose.TOPIC
                        )
                    ),
                ),
            )
        return QueryEvolution(
            queries=queries,
            decision=outcome.decision,
            trace=outcome.trace,
        )
