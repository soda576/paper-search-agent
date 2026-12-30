import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from paper_search.agents.supervisor import (
    BoundedSupervisor,
    SupervisorAction,
    SupervisorDecision,
    SupervisorProviderResult,
)
from paper_search.citations.models import RelationType
from paper_search.literature.search_service import SearchService
from paper_search.literature.sources import LiteratureQuery, LiteratureSourceError
from paper_search.models import CreateSearch, SearchRead, SearchStatus
from paper_search.orchestration.budget import ApiCallLedger
from paper_search.orchestration.models import (
    ProviderCallStatus,
    SearchBudget,
    SearchExecution,
)
from paper_search.orchestration.search_controller import SearchController
from paper_search.orchestration.source_router import RouteSelection
from paper_search.planning.planner import QueryPlanner
from paper_search.planning.query_generator import QueryAugmentation
from paper_search.ranking.p15_final_ranker import P15FinalRanker
from paper_search.repository import SearchRepository
from paper_search.verification.model_selector import (
    ModelVerificationTrace,
    SelectionOutcome,
)
from paper_search.verification.models import RelevanceBand, VerificationResult
from tests.literature.test_candidate_pool import paper


class FixedSource:
    name = "fixed"

    async def search(self, _: LiteratureQuery, *, ledger: ApiCallLedger | None = None):
        return [paper()]


class FailedSource:
    name = "failed"

    async def search(self, _: LiteratureQuery, *, ledger: ApiCallLedger | None = None):
        raise LiteratureSourceError("SOURCE_UNAVAILABLE", "api_key=provider-secret")


class RecordingSource:
    name = "recording"

    def __init__(self) -> None:
        self.queries: list[LiteratureQuery] = []
        self.ledgers: list[ApiCallLedger | None] = []

    async def search(self, query: LiteratureQuery, *, ledger: ApiCallLedger | None = None):
        self.queries.append(query)
        self.ledgers.append(ledger)
        return [paper()]


class LegacyRouter:
    def __init__(self, *providers: str) -> None:
        self.selection = RouteSelection(
            providers=providers,
            reasons={provider: "legacy fixture provider" for provider in providers},
        )

    def select(self, _):
        return self.selection


def service_with_sources(repository: SearchRepository, *sources) -> SearchService:
    return SearchService(
        repository,
        sources,
        planner=QueryPlanner(reference_year=2026),
        controller=SearchController(
            {source.name: source for source in sources}, LegacyRouter(*(source.name for source in sources))
        ),
    )


class FixtureAugmenter:
    async def augment(self, _):
        return QueryAugmentation(topic_queries=("graph attention networks",))


class FixtureController:
    def __init__(self, execution: SearchExecution) -> None:
        self.execution = execution
        self.intents = []
        self.budgets: list[SearchBudget] = []

    async def run(
        self,
        intent,
        budget: SearchBudget,
        *,
        use_query_evolution: bool = False,
        on_first_candidates=None,
    ) -> SearchExecution:
        self.intents.append(intent)
        self.budgets.append(budget)
        if on_first_candidates and self.execution.candidates:
            on_first_candidates(list(self.execution.candidates))
        return self.execution.model_copy(deep=True)


class ContinuingController(FixtureController):
    query_evolver = object()

    def __init__(self, execution: SearchExecution) -> None:
        super().__init__(execution)
        self.continuation_budgets: list[SearchBudget] = []

    async def continue_with_crawler(
        self,
        intent,
        initial: SearchExecution,
        budget: SearchBudget,
    ) -> SearchExecution:
        self.intents.append(intent)
        self.continuation_budgets.append(budget)
        return initial.model_copy(update={"elapsed_ms": initial.elapsed_ms + 7})


def fixed_execution() -> SearchExecution:
    payload_path = Path(__file__).parents[1] / "fixtures" / "c2_execution.json"
    return SearchExecution.model_validate(json.loads(payload_path.read_text()))


def service_with_controller(
    controller: FixtureController,
    *,
    augmenter: FixtureAugmenter | None = None,
    model_selector=None,
) -> SearchService:
    return SearchService(
        SearchRepository(":memory:"),
        [],
        planner=QueryPlanner(reference_year=2026, augmenter=augmenter),
        controller=controller,
        model_selector=model_selector,
    )


@pytest.mark.asyncio
async def test_search_completes_when_one_source_fails() -> None:
    repository = SearchRepository(":memory:")
    service = service_with_sources(repository, FailedSource(), FixedSource())

    result = await service.search(CreateSearch(query="multimodal depression", top_k=10))

    assert result.status is SearchStatus.COMPLETED
    assert result.provider_summary["failed"]["status"] == "failed"
    assert result.provider_summary["fixed"]["count"] == 1
    assert "provider-secret" not in result.model_dump_json()
    assert len(repository.results(result.id)) == 1


@pytest.mark.asyncio
async def test_search_persists_intent_but_executes_only_q0() -> None:
    source = RecordingSource()
    service = service_with_sources(SearchRepository(":memory:"), source)

    search = await service.search(CreateSearch(query="2021年以来的多模态抑郁识别"))
    restored = service.get(search.id)

    assert restored is not None
    assert restored.intent is not None
    assert restored.intent.year_from == 2021
    assert [query.query for query in source.queries] == ["2021年以来的多模态抑郁识别"]
    assert [round_["query_ids"] for round_ in restored.execution_trace["rounds"]] == [["q0"]]


@pytest.mark.asyncio
async def test_search_passes_an_api_ledger_to_each_source() -> None:
    source = RecordingSource()
    service = service_with_sources(SearchRepository(":memory:"), source)

    await service.search(CreateSearch(query="multimodal depression", top_k=10))

    assert len(source.ledgers) == 1
    assert isinstance(source.ledgers[0], ApiCallLedger)


def test_repository_loads_legacy_search_without_intent() -> None:
    current = SearchRead(
        id=uuid4(),
        query="multimodal depression",
        top_k=10,
        status=SearchStatus.COMPLETED,
        provider_summary={},
        created_at=datetime.now(UTC),
    )

    legacy_payload = current.model_dump(exclude={"intent"})
    legacy = SearchRead.model_validate(legacy_payload)

    assert legacy.intent is None


@pytest.mark.asyncio
async def test_service_persists_budgeted_execution_trace_and_ranked_top_k() -> None:
    controller = FixtureController(fixed_execution())
    service = service_with_controller(controller, augmenter=FixtureAugmenter())

    created = await service.search(CreateSearch(query="graph attention", top_k=2))
    restored = service.get(created.id)

    assert restored is not None
    assert restored.execution_trace is not None
    assert restored.execution_trace["api_calls"] <= 12
    assert restored.execution_trace["rounds"][0]["query_ids"] == ["q0"]
    assert restored.execution_trace["rounds"][1]["query_ids"] == ["q1"]
    assert "candidates" not in restored.execution_trace
    assert restored.adaptive_summary is not None
    assert restored.adaptive_summary.stage == "observation_only"
    assert restored.adaptive_summary.enabled_roles == (
        "QUERY_ROUTER",
        "EVIDENCE_JUDGE",
        "HARNESS",
    )
    assert (
        restored.execution_trace["adaptive_observation"]["behavior_mode"]
        == "observation_only"
    )
    assert "query_evolver" in restored.execution_trace[
        "adaptive_observation"
    ]["disabled_modules"]
    assert restored.metrics is not None
    assert restored.metrics.mode.value == "FAST"
    assert restored.metrics.api_calls == restored.execution_trace["api_calls"]
    assert restored.metrics.model_tokens == 0
    assert restored.metrics.result_count == 2
    assert [str(item.id) for item in service.results(created.id).items] == [
        "00000000-0000-0000-0000-000000000002",
        "00000000-0000-0000-0000-000000000001",
    ]
    assert [query.query_id for query in controller.intents[0].generated_queries] == ["q0", "q1"]
    assert all(item.relevance_band is not None for item in service.results(created.id).items)
    assert all(item.ranking_score is not None for item in service.results(created.id).items)


@pytest.mark.asyncio
async def test_service_uses_p15r_top_five_as_formal_results_and_keeps_more_separate() -> None:
    from paper_search.evaluation.p15_compact import (
        P15Configuration,
        P15ModelTrace,
        P15RankerRecord,
    )

    class FrozenClient:
        configuration = P15Configuration()

        async def rank(self, pool):
            ids = tuple(item.candidate.id for item in pool.candidates[:20])
            ranked = tuple(reversed(ids))
            return P15RankerRecord(
                case_id=pool.case_id,
                source_snapshot_sha256=pool.source_snapshot_sha256,
                configuration_fingerprint=self.configuration.fingerprint,
                candidate_ids=ids,
                ranked_candidate_ids=ranked,
                scores={candidate_id: 100 - index for index, candidate_id in enumerate(ranked)},
                trace=P15ModelTrace(
                    model="deepseek-v4-flash",
                    actual_model="deepseek-v4-flash",
                    finish_reason="stop",
                    prompt_tokens=200,
                    completion_tokens=20,
                    elapsed_ms=15,
                ),
            )

    execution = fixed_execution().model_copy(
        update={
            "candidates": tuple(
                candidate.model_copy(
                    update={
                        "id": UUID(
                            f"00000000-0000-0000-0000-{index:012d}"
                        ),
                        "doi": f"10.1000/p15-{index}",
                        "title": f"Graph attention {index}",
                        "source_url": f"https://example.test/p15-{index}",
                    }
                )
                for index, candidate in enumerate(
                    [fixed_execution().candidates[0]] * 20,
                    start=20,
                )
            )
        }
    )
    execution = execution.model_copy(update={"candidates": tuple(reversed(execution.candidates))})

    class CompetitionController(FixtureController):
        query_evolver = object()
        citation_expander = object()

        def __init__(self, execution):
            super().__init__(execution)
            self.evolver_options: list[tuple[int, bool]] = []
            self.expansion_requests: list[tuple[tuple[UUID, ...], RelationType | None]] = []

        async def continue_with_crawler(self, _intent, initial, _budget, **_kwargs):
            self.evolver_options.append(
                (_kwargs["max_query_evolution_steps"], _kwargs["allow_citation_expansion"])
            )
            return initial.model_copy(deep=True)

        async def continue_with_expansion(self, _intent, initial, _seeds, _budget, **_kwargs):
            self.expansion_requests.append((_seeds, _kwargs.get("relation_type")))
            return initial.model_copy(deep=True)

    controller = CompetitionController(execution)

    class FailingPreRanker:
        def rank(self, *_args, **_kwargs):
            raise AssertionError("competition mode must preserve frozen E3 ordering")

    final_ranker = P15FinalRanker(FrozenClient())
    service = SearchService(
        SearchRepository(":memory:"),
        [],
        planner=QueryPlanner(reference_year=2026),
        controller=controller,
        pre_ranker=FailingPreRanker(),
        p15_final_ranker=final_ranker,
    )

    stages: list[tuple[str, str]] = []
    created = await service.search(
        CreateSearch(query="graph attention", top_k=50, competition_mode=True),
        progress=lambda key, status, _message, _elapsed: stages.append((key, status)),
    )
    results = service.results(created.id)

    assert results is not None
    assert stages.index(("academic_search", "completed")) < stages.index(("query_evolver", "running"))
    expected_input_ids = [
        str(item.candidate.id)
        for item in final_ranker._pool(
            created.intent,
            list(execution.candidates),
            case_id=str(created.id),
        ).candidates[:20]
    ]
    expected_ranked_ids = list(reversed(expected_input_ids))
    assert [str(item.id) for item in results.items] == expected_ranked_ids[:5]
    assert [str(item.id) for item in results.additional_items] == expected_ranked_ids[5:]
    assert created.metrics is not None
    assert created.metrics.result_count == 5
    assert created.metrics.model_tokens == 220
    assert created.execution_trace["p15r_final_ranker"]["status"] == "completed"
    assert created.execution_trace["p15r_final_ranker"]["ranker_input_candidate_ids"] == expected_input_ids
    assert created.execution_trace["competition_pipeline"]["citation_relation_type"] == "REFERENCES"
    assert controller.evolver_options == [(1, False)]
    assert len(controller.expansion_requests) == 1
    assert len(controller.expansion_requests[0][0]) <= 3
    assert controller.expansion_requests[0][1] is RelationType.REFERENCES


@pytest.mark.asyncio
async def test_regular_search_keeps_the_requested_top_k_when_p15r_is_configured() -> None:
    controller = FixtureController(fixed_execution())
    service = SearchService(
        SearchRepository(":memory:"),
        [],
        planner=QueryPlanner(reference_year=2026),
        controller=controller,
        p15_final_ranker=P15FinalRanker(),
    )

    created = await service.search(CreateSearch(query="graph attention", top_k=2))
    results = service.results(created.id)

    assert results is not None
    assert len(results.items) == 2
    assert results.additional_items == []
    assert "p15r_final_ranker" not in created.execution_trace


@pytest.mark.asyncio
async def test_service_can_reproduce_b2_without_evidence_reranking() -> None:
    controller = FixtureController(fixed_execution())
    service = service_with_controller(controller)

    created = await service.search(
        CreateSearch(query="graph attention", top_k=2),
        apply_evidence_reranking=False,
    )

    assert all(item.relevance_band is None for item in service.results(created.id).items)


@pytest.mark.asyncio
async def test_deep_search_reserves_a_separate_crawler_deadline() -> None:
    controller = ContinuingController(fixed_execution())
    service = service_with_controller(controller)

    created = await service.search(
        CreateSearch(query="graph attention", top_k=2, use_crawler=True)
    )

    assert controller.budgets == [SearchBudget()]
    assert controller.continuation_budgets == [
        SearchBudget(max_rounds=4, max_model_tokens=4_000)
    ]
    assert created.metrics is not None
    assert created.metrics.mode.value == "DEEP"
    assert created.metrics.retrieval_elapsed_ms == fixed_execution().elapsed_ms + 7


class FixtureModelSelector:
    async def select(self, _, candidates):
        by_id = {str(item.id): item for item in candidates}
        return SelectionOutcome(
            results={
                by_id["00000000-0000-0000-0000-000000000001"].id: VerificationResult(
                    candidate_id=by_id["00000000-0000-0000-0000-000000000001"].id,
                    band=RelevanceBand.HIGH,
                    score=1.0,
                    reasons=("model-selected",),
                ),
                by_id["00000000-0000-0000-0000-000000000002"].id: VerificationResult(
                    candidate_id=by_id["00000000-0000-0000-0000-000000000002"].id,
                    band=RelevanceBand.PENDING_VERIFICATION,
                    score=0.0,
                    reasons=("model-pending",),
                ),
            },
            trace=ModelVerificationTrace(
                status="completed",
                provider="fixture",
                model="fixture-model",
                candidate_count=2,
                batch_count=1,
                prompt_tokens=100,
                completion_tokens=20,
                total_tokens=120,
                elapsed_ms=5,
                fallback_count=0,
            ),
        )


class RecordingModelSelector:
    def __init__(self, model: str) -> None:
        self.model = model
        self.calls: list[tuple] = []

    async def select(self, _, candidates):
        self.calls.append(tuple(candidates))
        return SelectionOutcome(
            results={
                candidate.id: VerificationResult(
                    candidate_id=candidate.id,
                    band=RelevanceBand.HIGH,
                    score=1.0,
                    reasons=(f"selected-by-{self.model}",),
                )
                for candidate in candidates
            },
            trace=ModelVerificationTrace(
                status="completed",
                provider="fixture",
                model=self.model,
                candidate_count=len(candidates),
                batch_count=1,
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                elapsed_ms=1,
                fallback_count=0,
            ),
        )


class BoundaryReviewSupervisorProvider:
    name = "fixture"
    model = "qwen3.7-max"

    def __init__(self) -> None:
        self.calls = 0

    async def decide(self, state, *, max_output_tokens):
        self.calls += 1
        if self.calls == 1:
            return SupervisorProviderResult(
                decision=SupervisorDecision(
                    action=SupervisorAction.VERIFY,
                    candidate_ids=(state.candidate_ids[0],),
                    reason="review ranking boundary",
                ),
                prompt_tokens=20,
                completion_tokens=5,
            )
        return SupervisorProviderResult(
            decision=SupervisorDecision(
                action=SupervisorAction.STOP,
                reason="coverage sufficient",
            ),
            prompt_tokens=20,
            completion_tokens=5,
        )


def test_refchain_seeds_fill_high_confidence_then_partial_candidates() -> None:
    candidates = list(fixed_execution().candidates)
    first, second = candidates
    verifications = {
        first.id: VerificationResult(
            candidate_id=first.id,
            band=RelevanceBand.PARTIAL,
            score=0.95,
            reasons=("partial",),
        ),
        second.id: VerificationResult(
            candidate_id=second.id,
            band=RelevanceBand.HIGH,
            score=0.8,
            reasons=("high",),
        ),
    }

    seed_ids = SearchService._refchain_seed_ids(
        candidates,
        verifications,
        limit=2,
    )

    assert seed_ids == (second.id, first.id)


@pytest.mark.asyncio
async def test_supervised_workflow_uses_strong_selector_for_boundary_review(
    monkeypatch,
) -> None:
    controller = FixtureController(fixed_execution())
    controller.query_evolver = object()
    selector = RecordingModelSelector("qwen3.7-plus")
    review_selector = RecordingModelSelector("qwen3.7-max")
    supervisor_provider = BoundaryReviewSupervisorProvider()
    service = SearchService(
        SearchRepository(":memory:"),
        [],
        planner=QueryPlanner(reference_year=2026),
        controller=controller,
        model_selector=selector,
        review_selector=review_selector,
        supervisor=BoundedSupervisor(supervisor_provider),
    )
    monkeypatch.setattr(
        "paper_search.literature.search_service.jointly_supported_candidate_ids",
        lambda _intent, candidates, _verifications: (candidates[0].id,),
    )

    created = await service.search(
        CreateSearch(query="graph attention", top_k=2, use_supervisor=True)
    )

    assert len(selector.calls) == 1
    assert len(review_selector.calls) == 1
    assert len(review_selector.calls[0]) == 1
    assert [
        trace["model"]
        for trace in created.execution_trace["model_verifications"]
    ] == ["qwen3.7-plus", "qwen3.7-max"]
    assert [
        trace["action"]
        for trace in created.execution_trace["supervisor_traces"]
    ] == ["VERIFY", "STOP"]
    assert {
        item["band"]
        for item in created.execution_trace["candidate_verifications"]
    } == {"HIGH"}
    assert created.metrics is not None
    assert created.metrics.model_tokens == 80
    assert len(service.results(created.id).items) == 2


@pytest.mark.asyncio
async def test_service_uses_model_selector_and_records_sanitized_usage() -> None:
    service = service_with_controller(
        FixtureController(fixed_execution()),
        model_selector=FixtureModelSelector(),
    )

    created = await service.search(
        CreateSearch(
            query="graph attention",
            top_k=2,
            use_model_selector=True,
        )
    )
    results = service.results(created.id)

    assert results is not None
    assert str(results.items[0].id) == "00000000-0000-0000-0000-000000000001"
    assert results.items[0].match_reasons == ("model-selected",)
    assert created.execution_trace["model_verification"] == {
        "status": "completed",
        "provider": "fixture",
        "model": "fixture-model",
        "candidate_count": 2,
        "batch_count": 1,
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "elapsed_ms": 5,
        "fallback_count": 0,
        "fallback_reasons": [],
        "fallback_diagnostics": [],
    }
    assert created.metrics is not None
    assert created.metrics.model_tokens == 120


@pytest.mark.asyncio
async def test_configured_model_selector_remains_off_without_request_opt_in() -> None:
    service = service_with_controller(
        FixtureController(fixed_execution()),
        model_selector=FixtureModelSelector(),
    )

    created = await service.search(CreateSearch(query="graph attention", top_k=2))

    assert "model_verification" not in created.execution_trace


@pytest.mark.asyncio
async def test_service_creates_a_new_default_budget_for_each_command() -> None:
    controller = FixtureController(fixed_execution())
    service = service_with_controller(controller)

    await service.search(CreateSearch(query="graph attention"))
    await service.search(CreateSearch(query="graph attention"))

    assert controller.budgets[0] == SearchBudget()
    assert controller.budgets[0] is not controller.budgets[1]


@pytest.mark.asyncio
async def test_service_marks_partial_provider_failure_completed() -> None:
    execution = fixed_execution()
    controller = FixtureController(execution)
    service = service_with_controller(controller)

    result = await service.search(CreateSearch(query="graph attention"))

    assert result.status is SearchStatus.COMPLETED
    assert result.provider_summary == {
        "openalex": {"status": "completed", "count": 2},
        "semantic_scholar": {
            "status": "failed",
            "code": "SOURCE_UNAVAILABLE",
            "detail": "Provider call failed",
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "error_code"),
    [
        (ProviderCallStatus.TIMEOUT, "PROVIDER_TIMEOUT"),
        (ProviderCallStatus.BUDGET_EXHAUSTED, "API_BUDGET_EXHAUSTED"),
    ],
)
async def test_service_keeps_successful_provider_search_completed(
    status: ProviderCallStatus,
    error_code: str,
) -> None:
    execution = fixed_execution()
    first_round = execution.rounds[0].model_copy(
        update={
            "calls": (
                execution.rounds[0].calls[0],
                execution.rounds[0].calls[1].model_copy(
                    update={"status": status, "error_code": error_code}
                ),
            )
        }
    )
    service = service_with_controller(
        FixtureController(execution.model_copy(update={"rounds": (first_round, *execution.rounds[1:])}))
    )

    result = await service.search(CreateSearch(query="graph attention"))

    assert result.status is SearchStatus.COMPLETED


@pytest.mark.asyncio
async def test_service_marks_total_provider_failure_failed() -> None:
    execution = fixed_execution()
    failed_round = execution.rounds[0].model_copy(
        update={
            "calls": tuple(
                call.model_copy(
                    update={
                        "status": ProviderCallStatus.TIMEOUT,
                        "candidate_count": 0,
                        "error_code": "PROVIDER_TIMEOUT",
                    }
                )
                for call in execution.rounds[0].calls
            )
        }
    )
    controller = FixtureController(
        execution.model_copy(update={"rounds": (failed_round,), "api_calls": 2})
    )
    service = service_with_controller(controller)

    result = await service.search(CreateSearch(query="graph attention"))

    assert result.status is SearchStatus.FAILED
    assert result.error == {
        "code": "ALL_SOURCES_FAILED",
        "providers": {
            "openalex": {"code": "PROVIDER_TIMEOUT", "detail": "Provider call failed"},
            "semantic_scholar": {"code": "PROVIDER_TIMEOUT", "detail": "Provider call failed"},
        },
    }


def test_repository_loads_legacy_search_without_execution_trace() -> None:
    current = SearchRead(
        id=uuid4(),
        query="multimodal depression",
        top_k=10,
        status=SearchStatus.COMPLETED,
        provider_summary={},
        created_at=datetime.now(UTC),
    )

    legacy_payload = current.model_dump(exclude={"execution_trace"})

    assert SearchRead.model_validate(legacy_payload).execution_trace is None
    assert SearchRead.model_validate(legacy_payload).metrics is None


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("all_miss", [False, True])
async def test_supervisor_preserves_stable_approval_order_and_fallback(
    monkeypatch, fallback, all_miss
) -> None:
    from unittest.mock import AsyncMock

    from paper_search.literature.search_service import _AgentWorkflowOutcome

    execution = fixed_execution()
    # Keep two members of each tier to check stability within the tier.
    names = ["other-a", "high", "joint-a", "protected", "joint-b", "other-b", "excluded"]
    candidates = [
        execution.candidates[0].model_copy(update={
            "id": UUID(int=index + 100), "title": name,
            "relevance_band": RelevanceBand.EXCLUDED if name == "excluded" else RelevanceBand.PARTIAL,
        })
        for index, name in enumerate(names)
    ]
    execution = execution.model_copy(update={"candidates": tuple(candidates)})
    controller = FixtureController(execution)
    controller.query_evolver = object()
    service = service_with_controller(controller, model_selector=FixtureModelSelector())
    service.supervisor = BoundedSupervisor(BoundaryReviewSupervisorProvider())
    verifications = {
        candidate.id: VerificationResult(
            candidate_id=candidate.id,
            band=RelevanceBand.HIGH if name == "high" and not all_miss else RelevanceBand.PARTIAL,
            score=0.5,
            reasons=("fixture",),
        )
        for name, candidate in zip(names, candidates, strict=True)
    }
    monkeypatch.setattr(service, "_run_supervised_workflow", AsyncMock(return_value=_AgentWorkflowOutcome(
        execution=execution,
        verifications=verifications,
        supervisor_traces=[],
        selector_traces=[{"fallback_count": int(fallback)}],
    )))
    monkeypatch.setattr(service.reranker, "rank", lambda *_args: candidates)
    monkeypatch.setattr(
        "paper_search.literature.search_service.jointly_supported_candidate_ids",
        lambda *_args: () if all_miss else (candidates[2].id, candidates[4].id),
    )
    monkeypatch.setattr(
        service, "_exact_title_candidate_ids",
        lambda *_args: set() if all_miss else {candidates[3].id},
    )

    created = await service.search(CreateSearch(query="graph attention", top_k=10, use_supervisor=True))

    expected = [] if all_miss else ["joint-a", "joint-b", "high", "protected"]
    if fallback:
        expected = names[:-1] if all_miss else [*expected, "other-a", "other-b"]
    assert [item.title for item in service.results(created.id).items] == expected
