from uuid import UUID

import pytest
from pydantic import ValidationError

from paper_search.agents.crawler import (
    CrawlerAction,
    CrawlerDecision,
    CrawlerQueryType,
)
from paper_search.agents.supervisor import SupervisorAction, SupervisorDecision
from paper_search.orchestration.models import (
    ActionSpec,
    ActionType,
    AgentRole,
    BudgetState,
    PoolType,
    ProviderCall,
    ProviderCallStatus,
    SearchBudget,
    SearchExecution,
    SearchRound,
    SearchState,
    StopReason,
)
from paper_search.planning.models import QueryPurpose


def test_search_budget_defaults_and_bounds_model_tokens() -> None:
    budget = SearchBudget()

    assert (
        budget.max_api_calls,
        budget.max_rounds,
        budget.max_elapsed_ms,
        budget.max_model_tokens,
    ) == (12, 2, 15_000, 0)
    assert SearchBudget(max_model_tokens=2_400).max_model_tokens == 2_400
    with pytest.raises(ValidationError):
        SearchBudget(max_model_tokens=1_000_001)


def test_search_round_records_provider_call_contract() -> None:
    call = ProviderCall(
        round_number=1,
        query_id="q0",
        provider="openalex",
        status=ProviderCallStatus.COMPLETED,
        candidate_count=3,
        new_unique_count=2,
    )
    round_ = SearchRound(
        round_number=1,
        query_ids=("q0",),
        providers=("openalex",),
        route_reasons={"openalex": "primary"},
        calls=(call,),
        unique_candidate_count=2,
        stop_reason=StopReason.COMPLETE,
    )

    assert round_.calls == (call,)
    assert round_.stop_reason is StopReason.COMPLETE


def test_search_execution_reports_source_contributions() -> None:
    completed = ProviderCall(
        round_number=1,
        query_id="q0",
        provider="openalex",
        status=ProviderCallStatus.COMPLETED,
        candidate_count=8,
        new_unique_count=6,
    )
    failed = ProviderCall(
        round_number=2,
        query_id="q1",
        provider="openalex",
        status=ProviderCallStatus.TIMEOUT,
        error_code="PROVIDER_TIMEOUT",
    )
    execution = SearchExecution(
        candidates=(),
        rounds=(
            SearchRound(
                round_number=1,
                query_ids=("q0",),
                providers=("openalex",),
                route_reasons={"openalex": "primary"},
                calls=(completed,),
                unique_candidate_count=6,
            ),
            SearchRound(
                round_number=2,
                query_ids=("q1",),
                providers=("openalex",),
                route_reasons={"openalex": "supplemental"},
                calls=(failed,),
                unique_candidate_count=6,
            ),
        ),
        api_calls=2,
        elapsed_ms=10,
        stop_reason=StopReason.COMPLETE,
    )

    contribution = execution.source_contributions[0]

    assert contribution.provider == "openalex"
    assert contribution.call_count == 2
    assert contribution.completed_call_count == 1
    assert contribution.retrieved_candidate_count == 8
    assert contribution.new_unique_count == 6
    assert contribution.failure_count == 1


def test_action_spec_maps_existing_crawler_and_supervisor_actions() -> None:
    crawler = ActionSpec.from_crawler_decision(
        CrawlerDecision(
            action=CrawlerAction.SEARCH,
            query="graph neural networks",
            query_type=CrawlerQueryType.METHOD,
            reason="cover method",
        ),
        action_id="crawler-1",
    )
    supervisor = ActionSpec.from_supervisor_decision(
        SupervisorDecision(
            action=SupervisorAction.VERIFY,
            candidate_ids=(
                UUID("00000000-0000-0000-0000-000000000001"),
            ),
            reason="verify boundary",
        ),
        action_id="supervisor-1",
    )

    assert crawler.proposed_by is AgentRole.QUERY_EVOLVER
    assert crawler.action_type is ActionType.SEARCH_METHOD
    assert crawler.query_text == "graph neural networks"
    assert supervisor.proposed_by is AgentRole.EVIDENCE_JUDGE
    assert supervisor.action_type is ActionType.VERIFY_FRONTIER
    assert supervisor.candidate_ids == (
        UUID("00000000-0000-0000-0000-000000000001"),
    )


def test_action_signature_is_stable_for_equivalent_inputs() -> None:
    first = ActionSpec(
        action_id="a1",
        proposed_by=AgentRole.QUERY_EVOLVER,
        action_type=ActionType.SEARCH_TOPIC,
        target_criterion_ids=("c2", "c1"),
        query_text="  Graph   Learning ",
        source_names=("openalex", "crossref"),
    )
    second = ActionSpec(
        action_id="a2",
        proposed_by=AgentRole.QUERY_EVOLVER,
        action_type=ActionType.SEARCH_TOPIC,
        target_criterion_ids=("c1", "c2"),
        query_text="graph learning",
        source_names=("crossref", "openalex"),
    )

    assert first.action_signature == second.action_signature


def test_search_execution_maps_legacy_rounds_to_action_records() -> None:
    call = ProviderCall(
        round_number=1,
        query_id="q0",
        provider="openalex",
        status=ProviderCallStatus.COMPLETED,
        query_text="graph learning",
        candidate_count=3,
        new_unique_count=2,
    )
    execution = SearchExecution(
        candidates=(),
        rounds=(
            SearchRound(
                round_number=1,
                query_ids=("q0",),
                providers=("openalex",),
                route_reasons={"openalex": "primary"},
                calls=(call,),
                unique_candidate_count=2,
                query_text="graph learning",
                query_purpose=QueryPurpose.TOPIC,
            ),
        ),
        api_calls=1,
        elapsed_ms=10,
        stop_reason=StopReason.COMPLETE,
    )

    specs, outcomes = execution.to_action_records()

    assert len(specs) == len(outcomes) == 1
    assert specs[0].action_id == outcomes[0].action_id
    assert specs[0].action_type is ActionType.SEARCH_TOPIC
    assert outcomes[0].retrieved_count == 3
    assert outcomes[0].new_unique_count == 2
    assert outcomes[0].provider_calls[0].status is ProviderCallStatus.COMPLETED


def test_search_state_round_trip_and_runtime_only_gain_contract() -> None:
    state = SearchState(
        original_query="graph learning",
        action_history=(
            ActionSpec(
                action_id="a1",
                proposed_by=AgentRole.QUERY_ROUTER,
                action_type=ActionType.SEARCH_TOPIC,
                query_text="graph learning",
            ),
        ),
        related_pool=(
            UUID("00000000-0000-0000-0000-000000000001"),
        ),
        pool_assignments={
            "00000000-0000-0000-0000-000000000001": PoolType.RELATED,
        },
        budget_state=BudgetState(
            max_api_calls=12,
            max_rounds=2,
            max_elapsed_ms=15_000,
        ),
    )

    restored = SearchState.model_validate_json(state.model_dump_json())

    assert restored == state
    assert "offline_oracle_gain" not in restored.model_dump(mode="json")
    with pytest.raises(ValidationError, match="runtime state"):
        SearchState(
            original_query="graph learning",
            trace_metadata={"gold_ids": ["forbidden"]},
        )
