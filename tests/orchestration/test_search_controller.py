import asyncio
from datetime import date

import pytest

from paper_search.agents.crawler import (
    BoundedCrawler,
    CrawlerAction,
    CrawlerDecision,
    CrawlerProviderResult,
    CrawlerQueryType,
)
from paper_search.citations.expander import (
    CitationExpander,
    RelatedPaper,
)
from paper_search.citations.models import RelationType
from paper_search.literature.sources import LiteratureQuery, LiteratureSourceError
from paper_search.orchestration.budget import ApiCallLedger
from paper_search.orchestration.models import ProviderCallStatus, SearchBudget, StopReason
from paper_search.orchestration.source_router import RouteSelection
from paper_search.planning.models import (
    GeneratedQuery,
    ParsedSearchIntent,
    QueryLanguage,
    QueryPurpose,
    QueryTaskType,
)
from paper_search.planning.query_evolver import QueryEvolver
from tests.literature.test_candidate_pool import paper
from tests.ranking.test_pre_ranker import candidate as ranked_candidate


class FixedRouter:
    def __init__(self, *providers: str) -> None:
        self.selection = RouteSelection(
            providers=providers,
            reasons={provider: f"{provider} selected for test" for provider in providers},
        )

    def select(self, _: ParsedSearchIntent) -> RouteSelection:
        return self.selection

    def select_supplemental(
        self,
        _: ParsedSearchIntent,
        __: GeneratedQuery,
    ) -> RouteSelection:
        return RouteSelection(
            providers=self.selection.providers[:1],
            reasons={
                self.selection.providers[0]: "focused supplemental test route"
            },
        )

    def select_title_fallback(self) -> RouteSelection:
        providers = self.selection.providers[1:]
        return RouteSelection(
            providers=providers,
            reasons={
                provider: "title fallback selected for test"
                for provider in providers
            },
        )


class RecordingSource:
    def __init__(self, name: str, *, papers_by_query: dict[str, list] | None = None) -> None:
        self.name = name
        self.papers_by_query = papers_by_query or {}
        self.queries: list[LiteratureQuery] = []
        self.ledgers: list[ApiCallLedger | None] = []

    async def search(self, query: LiteratureQuery, *, ledger: ApiCallLedger | None = None):
        assert ledger is not None
        await ledger.reserve()
        self.queries.append(query)
        self.ledgers.append(ledger)
        return self.papers_by_query.get(
            query.query,
            [
                paper(
                    provider=self.name,
                    provider_work_id=query.query,
                    doi=f"10.1000/{self.name}-{query.query}",
                )
            ],
        )


class BlockingSource(RecordingSource):
    def __init__(self, name: str, gate: asyncio.Event) -> None:
        super().__init__(name)
        self.gate = gate
        self.started = asyncio.Event()

    async def search(self, query: LiteratureQuery, *, ledger: ApiCallLedger | None = None):
        assert ledger is not None
        await ledger.reserve()
        self.queries.append(query)
        self.started.set()
        await self.gate.wait()
        return [
            paper(
                provider=self.name,
                provider_work_id=f"{self.name}-{query.query}",
                doi=f"10.1000/{self.name}-{query.query}",
            )
        ]


class FailingSource(RecordingSource):
    async def search(self, query: LiteratureQuery, *, ledger: ApiCallLedger | None = None):
        assert ledger is not None
        await ledger.reserve()
        self.queries.append(query)
        raise LiteratureSourceError("SOURCE_UNAVAILABLE", "failed for test")


class SlowSource(RecordingSource):
    async def search(self, query: LiteratureQuery, *, ledger: ApiCallLedger | None = None):
        assert ledger is not None
        await ledger.reserve()
        self.queries.append(query)
        await asyncio.sleep(1)
        return []


class TimedOutSource(RecordingSource):
    async def search(self, query: LiteratureQuery, *, ledger: ApiCallLedger | None = None):
        assert ledger is not None
        await ledger.reserve()
        self.queries.append(query)
        raise TimeoutError


class DelayedSource(RecordingSource):
    def __init__(self, name: str, delay: float) -> None:
        super().__init__(name)
        self.delay = delay

    async def search(self, query: LiteratureQuery, *, ledger: ApiCallLedger | None = None):
        assert ledger is not None
        await ledger.reserve()
        self.queries.append(query)
        await asyncio.sleep(self.delay)
        return [
            paper(
                provider=self.name,
                provider_work_id=f"{self.name}-{query.query}",
                doi=f"10.1000/{self.name}-{query.query}",
            )
        ]


class SupplementalDelayedSource(RecordingSource):
    async def search(self, query: LiteratureQuery, *, ledger: ApiCallLedger | None = None):
        if query.query == "speech text depression detection":
            await asyncio.sleep(0.05)
        return await super().search(query, ledger=ledger)


def intent_with_q0_and_q1() -> ParsedSearchIntent:
    return ParsedSearchIntent(
        original_query="multimodal depression",
        generated_queries=(
            GeneratedQuery(
                query_id="q0",
                text="multimodal depression",
                language=QueryLanguage.EN,
                purpose=QueryPurpose.PRIMARY,
            ),
            GeneratedQuery(
                query_id="q1",
                text="depression multimodal survey",
                language=QueryLanguage.EN,
                purpose=QueryPurpose.TOPIC,
            ),
        ),
    )


def intent_with_q0_q1_and_q2() -> ParsedSearchIntent:
    intent = intent_with_q0_and_q1()
    return intent.model_copy(
        update={
            "generated_queries": (
                *intent.generated_queries,
                GeneratedQuery(
                    query_id="q2",
                    text="depression multimodal method",
                    language=QueryLanguage.EN,
                    purpose=QueryPurpose.METHOD,
                ),
            )
        }
    )


class CrawlerProvider:
    name = "crawler"
    model = "fixture-model"

    def __init__(self, decisions: list[CrawlerDecision]) -> None:
        self.decisions = decisions
        self.calls = 0

    async def decide(self, _intent, _candidates, _history, *, max_output_tokens):
        decision = self.decisions[min(self.calls, len(self.decisions) - 1)]
        self.calls += 1
        return CrawlerProviderResult(
            decision=decision,
            prompt_tokens=100,
            completion_tokens=20,
        )


class ExpandingCrawlerProvider(CrawlerProvider):
    def __init__(self) -> None:
        super().__init__([])

    async def decide(self, _intent, candidates, _history, *, max_output_tokens):
        self.calls += 1
        return CrawlerProviderResult(
            decision=CrawlerDecision(
                action=CrawlerAction.EXPAND,
                seed_ids=(candidates[0].id,),
                reason="Expand the strongest seed",
            ),
            prompt_tokens=100,
            completion_tokens=20,
        )


class FixedCitationProvider:
    name = "semantic_scholar"

    def __init__(self) -> None:
        self.limits = []
        self.relation_types = []

    async def related(
        self,
        seed,
        *,
        limit,
        ledger,
        relation_type=RelationType.REFERENCES,
    ):
        await ledger.reserve()
        self.limits.append(limit)
        self.relation_types.append(relation_type)
        return [
            RelatedPaper(
                paper=paper(
                    provider=self.name,
                    provider_work_id="related-work",
                    doi="10.1000/related-work",
                ),
                relation_type=RelationType.REFERENCES,
            )
        ]


def controller(
    *sources: RecordingSource,
    monotonic=None,
    provider_timeout_seconds=6.0,
    supplemental_provider_timeout_seconds=10.0,
    crawler_provider: CrawlerProvider | None = None,
    citation_expander: CitationExpander | None = None,
):
    from paper_search.orchestration.search_controller import SearchController

    options = {} if monotonic is None else {"monotonic": monotonic}
    return SearchController(
        {source.name: source for source in sources},
        FixedRouter(*(source.name for source in sources)),
        query_evolver=(
            QueryEvolver(BoundedCrawler(crawler_provider))
            if crawler_provider is not None
            else None
        ),
        citation_expander=citation_expander,
        provider_timeout_seconds=provider_timeout_seconds,
        supplemental_provider_timeout_seconds=supplemental_provider_timeout_seconds,
        **options,
    )


def test_citation_direction_uses_cited_by_for_papers_citing_a_seed() -> None:
    from paper_search.orchestration.search_controller import SearchController

    search_intent = ParsedSearchIntent(
        original_query="Papers citing DistilBERT after 2022",
        task_type=QueryTaskType.METADATA_FILTER,
        generated_queries=(
            GeneratedQuery(
                query_id="q0",
                text="Papers citing DistilBERT after 2022",
                language=QueryLanguage.EN,
                purpose=QueryPurpose.PRIMARY,
            ),
        ),
    )

    assert (
        SearchController._citation_relation_type(search_intent)
        is RelationType.CITED_BY
    )


@pytest.mark.asyncio
async def test_same_round_sources_start_concurrently() -> None:
    gate = asyncio.Event()
    first = BlockingSource("openalex", gate)
    second = BlockingSource("semantic_scholar", gate)
    task = asyncio.create_task(controller(first, second).run(intent_with_q0_and_q1(), SearchBudget()))

    await asyncio.wait_for(asyncio.gather(first.started.wait(), second.started.wait()), timeout=0.2)
    gate.set()
    execution = await task

    assert execution.api_calls == 4


@pytest.mark.asyncio
async def test_provisional_candidates_arrive_while_a_provider_is_still_running() -> None:
    slow = BlockingSource("semantic_scholar", asyncio.Event())
    quick = RecordingSource("openalex")
    preview = asyncio.Event()

    def publish(papers) -> bool:
        assert {source.provider for item in papers for source in item.provenance} == {"openalex"}
        preview.set()
        return True

    task = asyncio.create_task(controller(quick, slow).run(
        intent_with_q0_and_q1(), SearchBudget(max_rounds=1), on_provisional=publish,
    ))
    try:
        await asyncio.wait_for(slow.started.wait(), timeout=1)
        await asyncio.wait_for(preview.wait(), timeout=1)
        assert not task.done()
    finally:
        slow.gate.set()
        execution = await task
    assert {source.provider for item in execution.candidates for source in item.provenance} == {
        "openalex", "semantic_scholar",
    }


@pytest.mark.asyncio
async def test_runs_q0_then_q1_in_separate_rounds() -> None:
    source = RecordingSource("openalex")

    preview_rounds = []
    execution = await controller(source).run(
        intent_with_q0_and_q1(), SearchBudget(),
        on_first_candidates=lambda papers: preview_rounds.append((len(source.queries), len(papers))),
    )

    assert preview_rounds == [(1, 1)]
    assert [round_.query_ids for round_ in execution.rounds] == [("q0",), ("q1",)]
    assert [query.query for query in source.queries] == [
        "multimodal depression",
        "depression multimodal survey",
    ]


@pytest.mark.asyncio
async def test_primary_query_is_adapted_per_provider_and_traced() -> None:
    openalex = RecordingSource("openalex")
    crossref = RecordingSource("crossref")
    base_intent = intent_with_q0_and_q1()
    intent = base_intent.model_copy(
        update={
            "semantic_query": "multimodal depression detection",
            "authors": ("Jane Doe",),
            "venues": ("Neurocomputing",),
            "generated_queries": (base_intent.generated_queries[0],),
        }
    )

    execution = await controller(openalex, crossref).run(intent, SearchBudget())

    assert openalex.queries[0].query == (
        "multimodal depression detection Jane Doe"
    )
    assert crossref.queries[0].query == "multimodal depression detection"
    assert openalex.queries[0].venues == ("Neurocomputing",)
    assert crossref.queries[0].authors == ("Jane Doe",)
    assert [call.query_text for call in execution.rounds[0].calls] == [
        "multimodal depression detection Jane Doe",
        "multimodal depression detection",
    ]


@pytest.mark.asyncio
async def test_duplicate_result_has_zero_new_unique_count() -> None:
    duplicate = paper(provider="openalex", provider_work_id="same-work")
    source = RecordingSource(
        "openalex",
        papers_by_query={"multimodal depression": [duplicate], "depression multimodal survey": [duplicate]},
    )

    execution = await controller(source).run(intent_with_q0_and_q1(), SearchBudget())

    duplicate_call = execution.rounds[1].calls[0]
    assert duplicate_call.new_unique_count == 0


@pytest.mark.asyncio
async def test_execution_aggregates_candidate_contribution_by_query() -> None:
    duplicate = paper(
        provider="openalex",
        provider_work_id="same-work",
        doi="10.1000/same-work",
    )
    added = paper(
        provider="openalex",
        provider_work_id="new-work",
        doi="10.1000/new-work",
    )
    source = RecordingSource(
        "openalex",
        papers_by_query={
            "multimodal depression": [duplicate],
            "depression multimodal survey": [duplicate, added],
        },
    )

    execution = await controller(source).run(intent_with_q0_and_q1(), SearchBudget())

    assert [
        (
            item.query_id,
            item.retrieved_candidate_count,
            item.new_unique_count,
            item.marginal_yield,
        )
        for item in execution.query_contributions
    ] == [
        ("q0", 1, 1, 1.0),
        ("q1", 2, 1, 0.5),
    ]
    assert execution.query_contributions[1].purposes == (QueryPurpose.TOPIC,)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("task_type", "expected_second_query"),
    [
        (QueryTaskType.KNOWN_PAPER, "Graph Attention Networks"),
        (QueryTaskType.PAPER_SET, "graph neural network topic"),
    ],
)
async def test_task_type_routes_second_query(
    task_type: QueryTaskType,
    expected_second_query: str,
) -> None:
    source = RecordingSource("openalex")
    base = intent_with_q0_and_q1()
    intent = base.model_copy(
        update={
            "task_type": task_type,
            "generated_queries": (
                base.generated_queries[0],
                GeneratedQuery(
                    query_id="q1",
                    text="Graph Attention Networks",
                    language=QueryLanguage.EN,
                    purpose=QueryPurpose.TITLE,
                ),
                GeneratedQuery(
                    query_id="q2",
                    text="graph neural network topic",
                    language=QueryLanguage.EN,
                    purpose=QueryPurpose.TOPIC,
                ),
            ),
        }
    )

    await controller(source).run(intent, SearchBudget())

    expected_queries = (
        [expected_second_query, "multimodal depression"]
        if task_type is QueryTaskType.KNOWN_PAPER
        else ["multimodal depression", expected_second_query]
    )
    assert [query.query for query in source.queries] == expected_queries


@pytest.mark.asyncio
async def test_records_each_papers_rank_within_its_provider_results() -> None:
    first = paper(provider="openalex", provider_work_id="first", doi="10.1000/first")
    second = paper(provider="openalex", provider_work_id="second", doi="10.1000/second")
    source = RecordingSource(
        "openalex",
        papers_by_query={
            "multimodal depression": [first, second],
            "depression multimodal survey": [],
        },
    )

    execution = await controller(source).run(intent_with_q0_and_q1(), SearchBudget())

    assert [
        candidate.provenance[0].provider_rank for candidate in execution.candidates
    ] == [1, 2]


@pytest.mark.asyncio
async def test_exhausted_budget_does_not_send_a_second_round_request() -> None:
    source = RecordingSource("openalex")

    execution = await controller(source).run(
        intent_with_q0_and_q1(), SearchBudget(max_api_calls=1)
    )

    assert execution.api_calls == 1
    assert [query.query for query in source.queries] == ["multimodal depression"]
    assert execution.stop_reason is StopReason.BUDGET_EXHAUSTED
    assert execution.rounds[-1].stop_reason is StopReason.BUDGET_EXHAUSTED


@pytest.mark.asyncio
async def test_deadline_timeout_records_provider_timeout_and_deadline_stop_reason() -> None:
    source = SlowSource("openalex")

    execution = await controller(source).run(
        intent_with_q0_and_q1(), SearchBudget(max_elapsed_ms=100)
    )

    assert execution.stop_reason is StopReason.DEADLINE_EXCEEDED
    assert execution.rounds[0].calls[0].status is ProviderCallStatus.TIMEOUT
    assert execution.rounds[0].calls[0].error_code == "PROVIDER_TIMEOUT"
    assert execution.rounds[-1].stop_reason is StopReason.DEADLINE_EXCEEDED


@pytest.mark.asyncio
async def test_one_provider_timeout_does_not_stop_second_round_or_mark_global_deadline() -> None:
    timed_out = TimedOutSource("openalex")
    successful = RecordingSource("semantic_scholar")

    execution = await controller(timed_out, successful).run(intent_with_q0_and_q1(), SearchBudget())

    assert [round_.query_ids for round_ in execution.rounds] == [("q0",), ("q1",)]
    assert execution.rounds[0].calls[0].status is ProviderCallStatus.TIMEOUT
    assert execution.rounds[0].calls[0].error_code == "PROVIDER_TIMEOUT"
    assert execution.stop_reason is StopReason.COMPLETE


@pytest.mark.asyncio
async def test_per_provider_timeout_leaves_time_for_second_round() -> None:
    slow = DelayedSource("openalex", delay=0.1)
    successful = RecordingSource("semantic_scholar")

    execution = await controller(
        slow,
        successful,
        provider_timeout_seconds=0.02,
    ).run(intent_with_q0_and_q1(), SearchBudget(max_elapsed_ms=500))

    assert [round_.query_ids for round_ in execution.rounds] == [("q0",), ("q1",)]
    assert [round_.calls[0].status for round_ in execution.rounds] == [
        ProviderCallStatus.TIMEOUT,
        ProviderCallStatus.TIMEOUT,
    ]
    assert execution.stop_reason is StopReason.COMPLETE


@pytest.mark.asyncio
async def test_global_deadline_uses_loop_time_when_trace_monotonic_is_constant() -> None:
    source = SlowSource("openalex")

    execution = await controller(source, monotonic=lambda: 0).run(
        intent_with_q0_and_q1(), SearchBudget(max_elapsed_ms=100)
    )

    assert execution.stop_reason is StopReason.DEADLINE_EXCEEDED
    assert execution.rounds[0].calls[0].status is ProviderCallStatus.TIMEOUT


@pytest.mark.asyncio
async def test_external_cancellation_propagates_without_a_timeout_record() -> None:
    gate = asyncio.Event()
    source = BlockingSource("openalex", gate)
    task = asyncio.create_task(controller(source).run(intent_with_q0_and_q1(), SearchBudget()))

    await asyncio.wait_for(source.started.wait(), timeout=0.2)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_all_failed_providers_stop_with_all_providers_failed() -> None:
    first = FailingSource("openalex")
    second = FailingSource("semantic_scholar")

    execution = await controller(first, second).run(intent_with_q0_and_q1(), SearchBudget())

    assert execution.stop_reason is StopReason.ALL_PROVIDERS_FAILED
    assert [call.status for call in execution.rounds[0].calls] == [
        ProviderCallStatus.FAILED,
        ProviderCallStatus.FAILED,
    ]
    assert execution.rounds[-1].stop_reason is StopReason.ALL_PROVIDERS_FAILED


@pytest.mark.asyncio
async def test_controller_executes_all_available_initial_queries_within_budget() -> None:
    source = RecordingSource("openalex")

    execution = await controller(source).run(
        intent_with_q0_q1_and_q2(), SearchBudget(max_rounds=4)
    )

    assert [round_.query_ids for round_ in execution.rounds] == [
        ("q0",),
        ("q1",),
        ("q2",),
    ]
    assert execution.stop_reason is StopReason.COMPLETE
    assert execution.rounds[-1].stop_reason is StopReason.COMPLETE


@pytest.mark.asyncio
async def test_no_supplemental_query_records_round_stop_reason() -> None:
    source = RecordingSource("openalex")
    two_query_intent = intent_with_q0_and_q1()
    intent = two_query_intent.model_copy(
        update={"generated_queries": (two_query_intent.generated_queries[0],)}
    )

    execution = await controller(source).run(intent, SearchBudget())

    assert execution.stop_reason is StopReason.NO_SUPPLEMENTAL_QUERIES
    assert execution.rounds[-1].stop_reason is StopReason.NO_SUPPLEMENTAL_QUERIES


@pytest.mark.asyncio
async def test_marginal_gain_stop_reason_is_persisted_on_last_round() -> None:
    initial_papers = [
        paper(provider="openalex", provider_work_id=f"work-{index}", doi=f"10.1000/work-{index}")
        for index in range(30)
    ]
    source = RecordingSource(
        "openalex",
        papers_by_query={
            "multimodal depression": initial_papers,
            "depression multimodal survey": initial_papers,
        },
    )

    execution = await controller(source).run(intent_with_q0_and_q1(), SearchBudget())

    assert execution.stop_reason is StopReason.MARGINAL_GAIN_LOW
    assert execution.rounds[-1].stop_reason is StopReason.MARGINAL_GAIN_LOW


@pytest.mark.asyncio
async def test_deep_search_does_not_stop_before_complementary_queries_on_low_gain() -> None:
    first_papers = [
        paper(
            provider_work_id=f"seed-{index}",
            doi=f"10.1000/seed-{index}",
        )
        for index in range(30)
    ]
    source = RecordingSource(
        "openalex",
        papers_by_query={
            "multimodal depression": first_papers,
            "depression multimodal survey": [],
        },
    )

    execution = await controller(source).run(
        intent_with_q0_and_q1(),
        SearchBudget(max_rounds=2),
        use_query_evolution=True,
    )

    assert [query.query for query in source.queries] == [
        "multimodal depression",
        "depression multimodal survey",
    ]
    assert execution.stop_reason is not StopReason.MARGINAL_GAIN_LOW


@pytest.mark.asyncio
async def test_completed_calls_and_candidates_follow_provider_order_after_reverse_completion() -> None:
    first = DelayedSource("openalex", 0.02)
    second = DelayedSource("semantic_scholar", 0)

    execution = await controller(first, second).run(
        intent_with_q0_and_q1(), SearchBudget(max_rounds=1)
    )

    assert [call.provider for call in execution.rounds[0].calls] == ["openalex", "semantic_scholar"]
    assert [item.provenance[0].provider for item in execution.candidates] == [
        "openalex",
        "semantic_scholar",
    ]


@pytest.mark.asyncio
async def test_opt_in_crawler_executes_complementary_query_after_b2_rounds() -> None:
    source = RecordingSource("openalex")
    crawler_provider = CrawlerProvider(
        [
            CrawlerDecision(
                action=CrawlerAction.SEARCH,
                query="speech text depression detection",
                reason="Missing modality query",
            ),
            CrawlerDecision(action=CrawlerAction.STOP, reason="Coverage is sufficient"),
        ]
    )

    execution = await controller(
        source,
        crawler_provider=crawler_provider,
    ).run(
        intent_with_q0_and_q1(),
        SearchBudget(max_rounds=4, max_model_tokens=2_400),
        use_query_evolution=True,
    )

    assert [query.query for query in source.queries] == [
        "multimodal depression",
        "depression multimodal survey",
        "speech text depression detection",
    ]
    assert [trace.action for trace in execution.crawler_traces] == [
        CrawlerAction.SEARCH,
        CrawlerAction.STOP,
    ]
    assert execution.stop_reason is StopReason.CRAWLER_STOP
    assert execution.api_calls == 3


@pytest.mark.asyncio
async def test_configured_crawler_does_not_change_default_b2_execution() -> None:
    source = RecordingSource("openalex")
    crawler_provider = CrawlerProvider(
        [
            CrawlerDecision(
                action=CrawlerAction.SEARCH,
                query="speech text depression detection",
                reason="Missing modality query",
            )
        ]
    )

    execution = await controller(
        source,
        crawler_provider=crawler_provider,
    ).run(intent_with_q0_and_q1(), SearchBudget())

    assert [query.query for query in source.queries] == [
        "multimodal depression",
        "depression multimodal survey",
    ]
    assert execution.crawler_traces == ()
    assert crawler_provider.calls == 0


@pytest.mark.asyncio
async def test_crawler_continuation_reuses_b2_candidates_and_remaining_api_budget() -> None:
    source = RecordingSource("openalex")
    crawler_provider = CrawlerProvider(
        [
            CrawlerDecision(
                action=CrawlerAction.SEARCH,
                query="speech text depression detection",
                reason="Missing modality query",
            ),
            CrawlerDecision(action=CrawlerAction.STOP, reason="Coverage is sufficient"),
        ]
    )
    search_controller = controller(source, crawler_provider=crawler_provider)
    baseline = await search_controller.run(
        intent_with_q0_and_q1(),
        SearchBudget(),
    )

    expanded = await search_controller.continue_with_crawler(
        intent_with_q0_and_q1(),
        baseline,
        SearchBudget(max_rounds=4, max_model_tokens=4_000),
    )

    assert expanded.api_calls == baseline.api_calls + 1
    assert len(expanded.candidates) == len(baseline.candidates) + 1
    assert [round_.query_ids for round_ in expanded.rounds] == [
        ("q0",),
        ("q1",),
        ("q2",),
    ]
    assert expanded.stop_reason is StopReason.CRAWLER_STOP


@pytest.mark.asyncio
async def test_title_crawler_falls_back_after_primary_source_failure() -> None:
    primary = FailingSource("openalex")
    fallback = RecordingSource(
        "semantic_scholar",
        papers_by_query={
            "Graph Attention Networks": [
                paper(
                    provider="semantic_scholar",
                    provider_work_id="title-hit",
                    arxiv_id="1710.10903",
                )
            ]
        },
    )
    crawler_provider = CrawlerProvider(
        [
            CrawlerDecision(
                action=CrawlerAction.SEARCH,
                query="Graph Attention Networks",
                query_type=CrawlerQueryType.TITLE,
                reason="Likely canonical title",
            )
        ]
    )
    search_controller = controller(
        primary,
        fallback,
        crawler_provider=crawler_provider,
    )
    baseline = await search_controller.run(intent_with_q0_and_q1(), SearchBudget())

    expanded = await search_controller.continue_with_crawler(
        intent_with_q0_and_q1(),
        baseline,
        SearchBudget(max_rounds=4, max_model_tokens=4_000),
    )

    assert [round_.providers for round_ in expanded.rounds[-2:]] == [
        ("openalex",),
        ("semantic_scholar",),
    ]
    assert expanded.rounds[-2].calls[0].status is ProviderCallStatus.FAILED
    assert fallback.queries[-1].title_match is False
    assert any(candidate.arxiv_id == "1710.10903" for candidate in expanded.candidates)


@pytest.mark.asyncio
async def test_crawler_round_can_use_longer_timeout_without_changing_b2_timeout() -> None:
    source = SupplementalDelayedSource("openalex")
    crawler_provider = CrawlerProvider(
        [
            CrawlerDecision(
                action=CrawlerAction.SEARCH,
                query="speech text depression detection",
                reason="Missing modality query",
            )
        ]
    )
    search_controller = controller(
        source,
        crawler_provider=crawler_provider,
        provider_timeout_seconds=0.02,
        supplemental_provider_timeout_seconds=0.2,
    )
    baseline = await search_controller.run(intent_with_q0_and_q1(), SearchBudget())

    expanded = await search_controller.continue_with_crawler(
        intent_with_q0_and_q1(),
        baseline,
        SearchBudget(max_rounds=4, max_model_tokens=4_000),
    )

    assert all(
        call.status is ProviderCallStatus.COMPLETED
        for search_round in expanded.rounds
        for call in search_round.calls
    )


@pytest.mark.asyncio
async def test_crawler_can_run_after_b2_marginal_gain_stop() -> None:
    initial_papers = [
        paper(
            provider="openalex",
            provider_work_id=f"work-{index}",
            doi=f"10.1000/work-{index}",
        )
        for index in range(30)
    ]
    source = RecordingSource(
        "openalex",
        papers_by_query={
            "multimodal depression": initial_papers,
            "depression multimodal survey": initial_papers,
        },
    )
    crawler_provider = CrawlerProvider(
        [
            CrawlerDecision(
                action=CrawlerAction.SEARCH,
                query="speech text depression detection",
                reason="Candidate count does not prove coverage",
            )
        ]
    )
    search_controller = controller(source, crawler_provider=crawler_provider)
    baseline = await search_controller.run(intent_with_q0_and_q1(), SearchBudget())

    expanded = await search_controller.continue_with_crawler(
        intent_with_q0_and_q1(),
        baseline,
        SearchBudget(max_rounds=4, max_model_tokens=4_000),
    )

    assert baseline.stop_reason is StopReason.MARGINAL_GAIN_LOW
    assert crawler_provider.calls == 2
    assert len(expanded.rounds) == len(baseline.rounds) + 1


@pytest.mark.asyncio
async def test_expand_action_adds_one_hop_candidates_with_shared_budget() -> None:
    source = RecordingSource("openalex")
    crawler_provider = ExpandingCrawlerProvider()
    citation_expander = CitationExpander(
        {"semantic_scholar": FixedCitationProvider()}
    )
    search_controller = controller(
        source,
        crawler_provider=crawler_provider,
        citation_expander=citation_expander,
    )
    baseline = await search_controller.run(intent_with_q0_and_q1(), SearchBudget())

    expanded = await search_controller.continue_with_crawler(
        intent_with_q0_and_q1(),
        baseline,
        SearchBudget(max_rounds=4, max_model_tokens=4_000),
    )

    assert expanded.api_calls == baseline.api_calls + 1
    assert len(expanded.citation_relations) == 1
    assert len(expanded.citation_added_candidate_ids) == 1
    assert expanded.citation_failures == ()
    assert expanded.citation_expansion_stats[0].added_unique_count == 1
    assert expanded.citation_expansion_stats[0].marginal_yield == 1.0


@pytest.mark.asyncio
async def test_single_query_evolution_can_forbid_citation_expansion() -> None:
    source = RecordingSource("openalex")
    crawler_provider = ExpandingCrawlerProvider()
    search_controller = controller(
        source,
        crawler_provider=crawler_provider,
        citation_expander=CitationExpander(
            {"semantic_scholar": FixedCitationProvider()}
        ),
    )
    baseline = await search_controller.run(
        intent_with_q0_and_q1(),
        SearchBudget(),
    )

    evolved = await search_controller.continue_with_crawler(
        intent_with_q0_and_q1(),
        baseline,
        SearchBudget(max_rounds=4, max_model_tokens=4_000),
        max_query_evolution_steps=1,
        allow_citation_expansion=False,
    )

    assert crawler_provider.calls == 1
    assert evolved.crawler_traces[0].action is CrawlerAction.EXPAND
    assert evolved.citation_added_candidate_ids == ()


@pytest.mark.asyncio
async def test_explicit_cited_by_query_finds_seed_without_target_year_filter() -> None:
    original = "Papers citing DistilBERT after 2022 with more than 50 citations"
    search_intent = ParsedSearchIntent(
        original_query=original,
        task_type=QueryTaskType.METADATA_FILTER,
        year_from=2023,
        citation_count_min=51,
        generated_queries=(
            GeneratedQuery(
                query_id="q0",
                text=original,
                language=QueryLanguage.EN,
                purpose=QueryPurpose.PRIMARY,
            ),
            GeneratedQuery(
                query_id="q1",
                text="DistilBERT",
                language=QueryLanguage.EN,
                purpose=QueryPurpose.CITATION_SEED,
            ),
        ),
    )
    seed = paper(
        provider="openalex",
        provider_work_id="distilbert",
        doi="10.48550/arxiv.1910.01108",
        title="DistilBERT, a distilled version of BERT",
    )
    source = RecordingSource(
        "openalex",
        papers_by_query={original: [], "DistilBERT": [seed]},
    )
    citation_provider = FixedCitationProvider()
    search_controller = controller(
        source,
        crawler_provider=CrawlerProvider([]),
        citation_expander=CitationExpander(
            {"semantic_scholar": citation_provider}
        ),
    )

    baseline = await search_controller.run(search_intent, SearchBudget())
    expanded = await search_controller.continue_with_crawler(
        search_intent,
        baseline,
        SearchBudget(max_rounds=4, max_model_tokens=4_000),
    )

    assert source.queries[1].year_from is None
    assert citation_provider.limits == [100]
    assert citation_provider.relation_types == [RelationType.CITED_BY]
    assert len(expanded.citation_added_candidate_ids) == 1
    assert expanded.crawler_traces == ()


@pytest.mark.asyncio
async def test_query_date_hard_filters_known_future_year_from_candidate_pool() -> None:
    search_intent = intent_with_q0_and_q1().model_copy(
        update={"published_before": date(2024, 6, 1)}
    )
    source = RecordingSource(
        "openalex",
        papers_by_query={
            "multimodal depression": [
                paper(provider="openalex", provider_work_id="past", year=2023),
                paper(provider="openalex", provider_work_id="future", year=2025),
            ],
            "depression multimodal survey": [],
        },
    )

    execution = await controller(source).run(search_intent, SearchBudget())

    assert [candidate.year for candidate in execution.candidates] == [2023]


def test_exact_title_hit_skips_unnecessary_query_evolution() -> None:
    search_intent = intent_with_q0_and_q1().model_copy(
        update={
            "generated_queries": (
                intent_with_q0_and_q1().generated_queries[0],
                GeneratedQuery(
                    query_id="q1",
                    text="Graph Attention Networks",
                    language=QueryLanguage.EN,
                    purpose=QueryPurpose.TITLE,
                ),
            )
        }
    )

    assert controller(RecordingSource("openalex"))._needs_evolution(
        search_intent,
        [ranked_candidate(title="Graph Attention Networks")],
    ) is False
    assert controller(RecordingSource("openalex"))._needs_evolution(
        search_intent,
        [ranked_candidate(title="Unrelated paper")],
    ) is True


@pytest.mark.asyncio
async def test_deep_search_uses_serper_only_after_academic_rounds() -> None:
    from paper_search.orchestration.search_controller import SearchController

    academic = RecordingSource("openalex")
    serper = RecordingSource("serper")
    search_controller = SearchController(
        {"openalex": academic, "serper": serper},
        FixedRouter("openalex"),
    )

    execution = await search_controller.run(
        intent_with_q0_q1_and_q2(),
        SearchBudget(max_rounds=10),
        use_query_evolution=True,
    )

    assert [query.query for query in academic.queries] == [
        "multimodal depression",
        "depression multimodal survey",
        "depression multimodal method",
    ]
    assert [query.query for query in serper.queries] == [
        "depression multimodal survey",
        "depression multimodal method",
        "multimodal depression",
    ]
    assert [round_.providers for round_ in execution.rounds] == [
        ("openalex",),
        ("openalex",),
        ("openalex",),
        ("serper",),
        ("serper",),
        ("serper",),
    ]


@pytest.mark.asyncio
async def test_deep_search_queries_every_configured_academic_source() -> None:
    from paper_search.orchestration.search_controller import SearchController

    sources = {
        name: RecordingSource(name)
        for name in (
            "openalex",
            "semantic_scholar",
            "crossref",
            "arxiv",
            "pubmed",
        )
    }
    search_controller = SearchController(
        sources,
        FixedRouter("openalex"),
    )

    execution = await search_controller.run(
        intent_with_q0_and_q1(),
        SearchBudget(max_api_calls=20, max_rounds=4),
        use_query_evolution=True,
    )

    assert all(len(source.queries) == 2 for source in sources.values())
    assert execution.rounds[0].providers == tuple(sources)
