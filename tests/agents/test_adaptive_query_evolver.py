from paper_search.agents.query_evolver import AdaptiveQueryEvolver
from paper_search.orchestration.models import (
    ActionOutcome,
    ActionSpec,
    ActionType,
    AgentRole,
    ProviderCallStatus,
    RuntimeProxyGain,
    SearchState,
)
from tests.agents.test_evidence_judge import intent
from tests.ranking.test_pre_ranker import candidate


def test_evolver_proposes_three_to_eight_gap_bound_actions() -> None:
    current = SearchState(
        original_query=intent().original_query,
        coverage_matrix={"c0": True, "c1": False, "c2": False},
    )

    proposal = AdaptiveQueryEvolver().propose(
        intent(),
        current,
        (candidate(),),
    )

    assert 3 <= len(proposal.actions) <= 8
    assert proposal.uncovered_criterion_ids == ("c1", "c2")
    assert all(action.target_criterion_ids for action in proposal.actions)
    assert {
        action.target_criterion_ids[0] for action in proposal.actions
    } == {"c1", "c2"}


def test_evolver_uses_distinct_channels_for_unstructured_query() -> None:
    current = SearchState(original_query="graph learning")

    proposal = AdaptiveQueryEvolver().propose(
        intent().model_copy(
            update={"verification_criteria": (), "original_query": "graph learning"}
        ),
        current,
        (),
    )

    assert len(proposal.actions) == 3
    assert len(
        {action.action_signature.value for action in proposal.actions}
    ) == 3


def test_unstructured_query_uses_topic_keywords_before_candidate_title() -> None:
    unstructured = intent().model_copy(
        update={
            "verification_criteria": (),
            "original_query": (
                "Could you suggest research that investigates a "
                "clustering-based efficient attention mechanism within "
                "Transformer models?"
            ),
        }
    )

    proposal = AdaptiveQueryEvolver().propose(
        unstructured,
        SearchState(original_query=unstructured.original_query),
        (candidate(title="Unrelated but lexically similar paper"),),
    )

    assert all(
        action.query_text
        == (
            "clustering-based efficient attention mechanism Transformer models"
        )
        for action in proposal.actions[:3]
    )


def test_two_zero_gain_actions_force_a_dimension_switch() -> None:
    previous = ActionSpec(
        action_id="previous",
        proposed_by=AgentRole.QUERY_EVOLVER,
        action_type=ActionType.SEARCH_DATASET,
        target_criterion_ids=("c1",),
        query_text="MELD",
        channel="criterion:c1:semantic_scholar",
        source_names=("semantic_scholar",),
    )
    zero = ActionOutcome(
        action_id="previous",
        execution_status=ProviderCallStatus.COMPLETED,
        observed_gain=RuntimeProxyGain(api_cost=1),
    )
    current = SearchState(
        original_query=intent().original_query,
        coverage_matrix={"c0": True, "c1": False, "c2": True},
        action_history=(previous, previous.model_copy(update={"action_id": "p2"})),
        action_outcomes=(zero, zero.model_copy(update={"action_id": "p2"})),
    )

    proposal = AdaptiveQueryEvolver().propose(
        intent(),
        current,
        (candidate(),),
    )

    assert proposal.zero_gain_streak == 2
    assert all(
        action.action_type is not ActionType.SEARCH_DATASET
        for action in proposal.actions
    )
    assert proposal.actions[0].action_type is ActionType.SEARCH_TOPIC
