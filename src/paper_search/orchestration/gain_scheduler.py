from dataclasses import dataclass

from paper_search.orchestration.models import (
    ActionOutcome,
    ActionSpec,
    SearchState,
)


@dataclass(frozen=True)
class RankedAction:
    action: ActionSpec
    expected_score: float


class GainScheduler:
    def rank(
        self,
        actions: tuple[ActionSpec, ...],
        state: SearchState,
    ) -> tuple[RankedAction, ...]:
        ranked = tuple(
            RankedAction(action=action, expected_score=self.expected_score(action, state))
            for action in actions
        )
        return tuple(
            sorted(
                ranked,
                key=lambda item: (
                    -item.expected_score,
                    item.action.action_signature.value,
                    item.action.action_id,
                ),
            )
        )

    @staticmethod
    def expected_score(action: ActionSpec, state: SearchState) -> float:
        uncovered = {
            criterion_id
            for criterion_id, coverage in state.coverage_matrix.items()
            if not bool(coverage)
        }
        targeted_gap_count = len(uncovered.intersection(action.target_criterion_ids))
        previous_types = {item.action_type for item in state.action_history}
        previous_sources = {
            source for item in state.action_history for source in item.source_names
        }
        semantic_novelty = 1.0 if action.action_type not in previous_types else 0.0
        source_novelty = 0.5 * len(set(action.source_names) - previous_sources)
        declared_utility = max(-10.0, min(10.0, action.expected_utility or 0.0))
        declared_cost = max(0.0, action.expected_cost or 0.0)
        return (
            3.0 * targeted_gap_count
            + semantic_novelty
            + source_novelty
            + declared_utility
            - declared_cost
        )

    @staticmethod
    def observed_score(outcome: ActionOutcome) -> float:
        gain = outcome.observed_gain
        return (
            8.0 * gain.new_judge_supported_joint_matches
            + 3.0 * gain.new_required_criterion_support
            + gain.cross_source_confirmations
            + 2.0 * gain.restored_review_candidates
            + gain.new_research_clusters
            - 0.25 * gain.duplicate_count
            - 2.0 * gain.failed_calls
            - gain.token_cost / 10_000
            - 0.25 * gain.api_cost
            - gain.latency_cost_ms / 30_000
        )
