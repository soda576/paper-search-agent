import pytest

from paper_search.agents.crawler import (
    BoundedCrawler,
    CrawlerAction,
    CrawlerDecision,
    CrawlerGoal,
    CrawlerProviderResult,
    CrawlerQueryType,
)
from paper_search.planning.models import (
    GeneratedQuery,
    ParsedSearchIntent,
    QueryLanguage,
    QueryPurpose,
)
from paper_search.planning.query_evolver import QueryEvolver
from tests.ranking.test_pre_ranker import candidate


def intent() -> ParsedSearchIntent:
    query = "multimodal depression"
    return ParsedSearchIntent(
        original_query=query,
        generated_queries=(
            GeneratedQuery(
                query_id="q0",
                text=query,
                language=QueryLanguage.EN,
                purpose=QueryPurpose.PRIMARY,
            ),
        ),
    )


class FixedProvider:
    name = "fixed"
    model = "fixture-model"

    def __init__(self, decision: CrawlerDecision) -> None:
        self.decision = decision

    async def decide(self, _intent, _candidates, _history, *, max_output_tokens):
        return CrawlerProviderResult(
            decision=self.decision,
            prompt_tokens=100,
            completion_tokens=20,
        )


class GoalRecordingProvider(FixedProvider):
    def __init__(self, decision: CrawlerDecision) -> None:
        super().__init__(decision)
        self.goal = None

    async def decide(
        self,
        _intent,
        _candidates,
        _history,
        *,
        max_output_tokens,
        goal=None,
    ):
        self.goal = goal
        return CrawlerProviderResult(
            decision=self.decision,
            prompt_tokens=100,
            completion_tokens=20,
        )


@pytest.mark.asyncio
async def test_search_decision_becomes_one_generated_query() -> None:
    crawler = BoundedCrawler(
        FixedProvider(
            CrawlerDecision(
                action=CrawlerAction.SEARCH,
                query="multimodal depression detection speech text",
                reason="Missing modality-specific query",
            )
        )
    )

    evolution = await QueryEvolver(crawler).evolve(intent(), [candidate()])

    assert [
        (query.query_id, query.text, query.language, query.purpose)
        for query in evolution.queries
    ] == [
        (
            "q1",
            "multimodal depression detection speech text",
            QueryLanguage.EN,
            QueryPurpose.TOPIC,
        )
    ]
    assert evolution.trace.action is CrawlerAction.SEARCH


@pytest.mark.asyncio
async def test_title_like_search_decision_becomes_title_query() -> None:
    crawler = BoundedCrawler(
        FixedProvider(
            CrawlerDecision(
                action=CrawlerAction.SEARCH,
                query="Graph Attention Networks",
                query_type=CrawlerQueryType.TITLE,
                reason="Likely canonical title",
            )
        )
    )

    evolution = await QueryEvolver(crawler).evolve(intent(), [candidate()])

    assert evolution.queries[0].purpose is QueryPurpose.TITLE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query_type", "purpose"),
    [
        (CrawlerQueryType.METHOD, QueryPurpose.METHOD),
        (CrawlerQueryType.APPLICATION, QueryPurpose.APPLICATION),
        (CrawlerQueryType.LIMITATION, QueryPurpose.LIMITATION),
    ],
)
async def test_paper_driven_search_preserves_query_focus(
    query_type: CrawlerQueryType,
    purpose: QueryPurpose,
) -> None:
    crawler = BoundedCrawler(
        FixedProvider(
            CrawlerDecision(
                action=CrawlerAction.SEARCH,
                query="contrastive multimodal representation",
                query_type=query_type,
                reason="Paper evidence suggests a new direction",
            )
        )
    )

    evolution = await QueryEvolver(crawler).evolve(intent(), [candidate()])

    assert evolution.queries[0].purpose is purpose


@pytest.mark.asyncio
@pytest.mark.parametrize("action", [CrawlerAction.STOP, CrawlerAction.EXPAND])
async def test_non_search_decision_does_not_create_a_query(action: CrawlerAction) -> None:
    decision = (
        CrawlerDecision(
            action=action,
            seed_ids=("00000000-0000-0000-0000-000000000001",),
            reason="Expand a supplied seed",
        )
        if action is CrawlerAction.EXPAND
        else CrawlerDecision(action=action, reason="Enough coverage")
    )
    crawler = BoundedCrawler(FixedProvider(decision))

    evolution = await QueryEvolver(crawler).evolve(intent(), [candidate()])

    assert evolution.queries == ()
    assert evolution.decision.action is action


@pytest.mark.asyncio
async def test_history_advances_query_id_without_reusing_existing_ids() -> None:
    crawler = BoundedCrawler(
        FixedProvider(
            CrawlerDecision(
                action=CrawlerAction.SEARCH,
                query="speech depression benchmark",
                reason="Missing benchmark query",
            )
        )
    )
    previous = CrawlerDecision(
        action=CrawlerAction.SEARCH,
        query="multimodal depression detection",
        reason="First complementary query",
    )

    evolution = await QueryEvolver(crawler).evolve(
        intent(),
        [candidate()],
        history=(previous,),
    )

    assert evolution.queries[0].query_id == "q2"


@pytest.mark.asyncio
async def test_supervisor_goal_is_forwarded_to_crawler() -> None:
    provider = GoalRecordingProvider(
        CrawlerDecision(
            action=CrawlerAction.SEARCH,
            query="MELD multimodal emotion recognition",
            reason="Address missing dataset coverage",
        )
    )
    goal = CrawlerGoal(
        target_criterion_ids=("c2",),
        instruction="Find papers using the MELD dataset",
    )

    evolution = await QueryEvolver(BoundedCrawler(provider)).evolve(
        intent(),
        [candidate()],
        goal=goal,
    )

    assert provider.goal == goal
    assert evolution.queries[0].text == "MELD multimodal emotion recognition"
