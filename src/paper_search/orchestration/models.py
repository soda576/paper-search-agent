import hashlib
import json
from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Self
from uuid import UUID

from pydantic import BaseModel, Field, computed_field, model_validator

from paper_search.agents.crawler import (
    CrawlerAction,
    CrawlerDecision,
    CrawlerQueryType,
    CrawlerTrace,
)
from paper_search.agents.supervisor import SupervisorAction, SupervisorDecision
from paper_search.citations.models import CitationExpansionStats, PaperRelation
from paper_search.models import PaperCandidate
from paper_search.orchestration.enums import PoolType
from paper_search.planning.models import ParsedSearchIntent, QueryPurpose


class AgentRole(StrEnum):
    QUERY_ROUTER = "QUERY_ROUTER"
    EVIDENCE_JUDGE = "EVIDENCE_JUDGE"
    QUERY_EVOLVER = "QUERY_EVOLVER"
    BOUNDARY_CRITIC = "BOUNDARY_CRITIC"
    FINAL_RANKER = "FINAL_RANKER"
    HARNESS = "HARNESS"


class ActionType(StrEnum):
    SEARCH_TOPIC = "SEARCH_TOPIC"
    SEARCH_METHOD = "SEARCH_METHOD"
    SEARCH_DATASET = "SEARCH_DATASET"
    SEARCH_APPLICATION = "SEARCH_APPLICATION"
    SEARCH_EXCLUSION = "SEARCH_EXCLUSION"
    SEARCH_VENUE = "SEARCH_VENUE"
    SEARCH_AUTHOR = "SEARCH_AUTHOR"
    SEARCH_SOURCE = "SEARCH_SOURCE"
    EXPAND_REFERENCES = "EXPAND_REFERENCES"
    EXPAND_CITED_BY = "EXPAND_CITED_BY"
    FIND_BRIDGE_PAPERS = "FIND_BRIDGE_PAPERS"
    HYDRATE_METADATA = "HYDRATE_METADATA"
    VERIFY_FRONTIER = "VERIFY_FRONTIER"
    STOP_PROPOSAL = "STOP_PROPOSAL"


class ProviderCallStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"
    TIMEOUT = "timeout"
    BUDGET_EXHAUSTED = "budget_exhausted"


class StopReason(StrEnum):
    COMPLETE = "complete"
    NO_SUPPLEMENTAL_QUERIES = "no_supplemental_queries"
    MARGINAL_GAIN_LOW = "marginal_gain_low"
    BUDGET_EXHAUSTED = "budget_exhausted"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    MAX_ROUNDS = "max_rounds"
    ALL_PROVIDERS_FAILED = "all_providers_failed"
    CRAWLER_STOP = "crawler_stop"


class SearchBudget(BaseModel):
    max_api_calls: int = Field(default=12, ge=1, le=500)
    max_rounds: int = Field(default=2, ge=1, le=50)
    max_elapsed_ms: int = Field(default=15_000, ge=100, le=3_600_000)
    max_model_tokens: int = Field(default=0, ge=0, le=1_000_000)


class BudgetState(BaseModel):
    max_api_calls: int = Field(ge=1, le=500)
    max_rounds: int = Field(ge=1, le=50)
    max_elapsed_ms: int = Field(ge=100, le=3_600_000)
    max_model_tokens: int = Field(default=0, ge=0, le=1_000_000)
    used_api_calls: int = Field(default=0, ge=0)
    used_rounds: int = Field(default=0, ge=0)
    elapsed_ms: int = Field(default=0, ge=0)
    used_model_tokens: int = Field(default=0, ge=0)

    @property
    def exhausted(self) -> bool:
        return (
            self.used_api_calls >= self.max_api_calls
            or self.used_rounds >= self.max_rounds
            or self.elapsed_ms >= self.max_elapsed_ms
            or (
                self.max_model_tokens > 0
                and self.used_model_tokens >= self.max_model_tokens
            )
        )


class StopEligibility(BaseModel):
    eligible: bool = False
    reasons: tuple[str, ...] = ()
    blocking_reasons: tuple[str, ...] = ()
    protection_reason: StopReason | None = None


class ActionSignature(BaseModel):
    value: str = Field(pattern=r"^[0-9a-f]{64}$")

    @classmethod
    def build(
        cls,
        *,
        action_type: ActionType,
        target_criterion_ids: tuple[str, ...],
        query_text: str | None,
        channel: str | None,
        source_names: tuple[str, ...],
        seed_paper_ids: tuple[UUID, ...],
        candidate_ids: tuple[UUID, ...],
        citation_direction: str | None,
        graph_depth: int,
    ) -> "ActionSignature":
        payload = {
            "action_type": action_type,
            "target_criterion_ids": sorted(set(target_criterion_ids)),
            "query_text": (
                " ".join(query_text.split()).casefold() if query_text else None
            ),
            "channel": channel.casefold() if channel else None,
            "source_names": sorted({name.casefold() for name in source_names}),
            "seed_paper_ids": sorted(str(item) for item in seed_paper_ids),
            "candidate_ids": sorted(str(item) for item in candidate_ids),
            "citation_direction": (
                citation_direction.casefold() if citation_direction else None
            ),
            "graph_depth": graph_depth,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return cls(value=hashlib.sha256(canonical.encode()).hexdigest())


class ActionSpec(BaseModel):
    action_id: str = Field(min_length=1, max_length=160)
    proposed_by: AgentRole
    action_type: ActionType
    target_criterion_ids: tuple[str, ...] = Field(default=(), max_length=32)
    query_text: str | None = Field(default=None, min_length=2, max_length=500)
    channel: str | None = Field(default=None, min_length=1, max_length=80)
    source_names: tuple[str, ...] = Field(default=(), max_length=12)
    seed_paper_ids: tuple[UUID, ...] = Field(default=(), max_length=20)
    candidate_ids: tuple[UUID, ...] = Field(default=(), max_length=250)
    citation_direction: str | None = Field(
        default=None,
        pattern=r"^(references|cited_by)$",
    )
    graph_depth: int = Field(default=0, ge=0, le=2)
    expected_utility: float | None = None
    expected_cost: float | None = Field(default=None, ge=0)
    proposal_reason: str | None = Field(default=None, max_length=300)
    action_signature: ActionSignature | None = None

    @model_validator(mode="after")
    def populate_action_signature(self) -> Self:
        if self.action_signature is None:
            self.action_signature = ActionSignature.build(
                action_type=self.action_type,
                target_criterion_ids=self.target_criterion_ids,
                query_text=self.query_text,
                channel=self.channel,
                source_names=self.source_names,
                seed_paper_ids=self.seed_paper_ids,
                candidate_ids=self.candidate_ids,
                citation_direction=self.citation_direction,
                graph_depth=self.graph_depth,
            )
        return self

    @classmethod
    def from_crawler_decision(
        cls,
        decision: CrawlerDecision,
        *,
        action_id: str,
    ) -> "ActionSpec":
        action_type = {
            CrawlerAction.SEARCH: {
                CrawlerQueryType.TITLE: ActionType.SEARCH_TOPIC,
                CrawlerQueryType.TOPIC: ActionType.SEARCH_TOPIC,
                CrawlerQueryType.METHOD: ActionType.SEARCH_METHOD,
                CrawlerQueryType.APPLICATION: ActionType.SEARCH_APPLICATION,
                CrawlerQueryType.LIMITATION: ActionType.SEARCH_EXCLUSION,
                None: ActionType.SEARCH_TOPIC,
            }[decision.query_type],
            CrawlerAction.EXPAND: ActionType.EXPAND_REFERENCES,
            CrawlerAction.STOP: ActionType.STOP_PROPOSAL,
        }[decision.action]
        return cls(
            action_id=action_id,
            proposed_by=AgentRole.QUERY_EVOLVER,
            action_type=action_type,
            query_text=decision.query,
            seed_paper_ids=decision.seed_ids,
            citation_direction=(
                "references" if decision.action is CrawlerAction.EXPAND else None
            ),
            graph_depth=1 if decision.action is CrawlerAction.EXPAND else 0,
            proposal_reason=decision.reason,
        )

    @classmethod
    def from_supervisor_decision(
        cls,
        decision: SupervisorDecision,
        *,
        action_id: str,
    ) -> "ActionSpec":
        search_types = {
            QueryPurpose.TOPIC: ActionType.SEARCH_TOPIC,
            QueryPurpose.METHOD: ActionType.SEARCH_METHOD,
            QueryPurpose.DATASET: ActionType.SEARCH_DATASET,
            QueryPurpose.APPLICATION: ActionType.SEARCH_APPLICATION,
            QueryPurpose.LIMITATION: ActionType.SEARCH_EXCLUSION,
            QueryPurpose.TITLE: ActionType.SEARCH_TOPIC,
            None: ActionType.SEARCH_TOPIC,
        }
        if decision.action in {SupervisorAction.REPLAN, SupervisorAction.SEARCH}:
            action_type = search_types[decision.query_purpose]
            proposed_by = AgentRole.QUERY_EVOLVER
        elif decision.action is SupervisorAction.EXPAND:
            action_type = ActionType.EXPAND_REFERENCES
            proposed_by = AgentRole.QUERY_EVOLVER
        elif decision.action is SupervisorAction.VERIFY:
            action_type = ActionType.VERIFY_FRONTIER
            proposed_by = AgentRole.EVIDENCE_JUDGE
        else:
            action_type = ActionType.STOP_PROPOSAL
            proposed_by = AgentRole.QUERY_EVOLVER
        return cls(
            action_id=action_id,
            proposed_by=proposed_by,
            action_type=action_type,
            target_criterion_ids=decision.target_criterion_ids,
            query_text=decision.query,
            seed_paper_ids=decision.seed_ids,
            candidate_ids=decision.candidate_ids,
            citation_direction=(
                "references"
                if decision.action is SupervisorAction.EXPAND
                else None
            ),
            graph_depth=1 if decision.action is SupervisorAction.EXPAND else 0,
            proposal_reason=decision.reason,
        )


class ProviderCall(BaseModel):
    round_number: int
    query_id: str
    provider: str
    status: ProviderCallStatus
    query_text: str | None = None
    candidate_count: int = 0
    new_unique_count: int = 0
    elapsed_ms: int = 0
    error_code: str | None = None


class ProviderCallOutcome(BaseModel):
    provider: str
    status: ProviderCallStatus
    query_id: str | None = None
    candidate_count: int = Field(default=0, ge=0)
    new_unique_count: int = Field(default=0, ge=0)
    elapsed_ms: int = Field(default=0, ge=0)
    error_code: str | None = None

    @classmethod
    def from_provider_call(cls, call: ProviderCall) -> "ProviderCallOutcome":
        return cls(
            provider=call.provider,
            status=call.status,
            query_id=call.query_id,
            candidate_count=call.candidate_count,
            new_unique_count=call.new_unique_count,
            elapsed_ms=call.elapsed_ms,
            error_code=call.error_code,
        )


class RuntimeProxyGain(BaseModel):
    new_judge_supported_joint_matches: int = Field(default=0, ge=0)
    new_required_criterion_support: int = Field(default=0, ge=0)
    cross_source_confirmations: int = Field(default=0, ge=0)
    restored_review_candidates: int = Field(default=0, ge=0)
    new_research_clusters: int = Field(default=0, ge=0)
    duplicate_count: int = Field(default=0, ge=0)
    failed_calls: int = Field(default=0, ge=0)
    token_cost: int = Field(default=0, ge=0)
    api_cost: int = Field(default=0, ge=0)
    latency_cost_ms: int = Field(default=0, ge=0)


class ActionOutcome(BaseModel):
    action_id: str = Field(min_length=1, max_length=160)
    execution_status: ProviderCallStatus
    provider_calls: tuple[ProviderCallOutcome, ...] = ()
    retrieved_count: int = Field(default=0, ge=0)
    new_unique_count: int = Field(default=0, ge=0)
    new_joint_matches: int = Field(default=0, ge=0)
    criterion_coverage_delta: dict[str, int] = Field(default_factory=dict)
    pool_delta: dict[PoolType, int] = Field(default_factory=dict)
    graph_delta: dict[str, int] = Field(default_factory=dict)
    observed_gain: RuntimeProxyGain = Field(default_factory=RuntimeProxyGain)
    token_usage: int = Field(default=0, ge=0)
    elapsed_ms: int = Field(default=0, ge=0)
    failures: tuple[str, ...] = ()
    retry_state: str | None = None


class ExecutorResult(BaseModel):
    candidates: tuple[PaperCandidate, ...]
    outcome: ActionOutcome
    relations: tuple[PaperRelation, ...] = ()


class ExecutorContext(BaseModel):
    intent: ParsedSearchIntent
    candidates: tuple[PaperCandidate, ...]
    budget_state: BudgetState


class SearchRound(BaseModel):
    round_number: int
    query_ids: tuple[str, ...]
    providers: tuple[str, ...]
    route_reasons: dict[str, str]
    calls: tuple[ProviderCall, ...]
    unique_candidate_count: int
    query_text: str | None = None
    query_purpose: QueryPurpose | None = None
    stop_reason: StopReason | None = None


class QueryContribution(BaseModel):
    query_id: str
    query_text: str | None
    purposes: tuple[QueryPurpose, ...]
    round_numbers: tuple[int, ...]
    provider_call_count: int
    retrieved_candidate_count: int
    new_unique_count: int
    marginal_yield: float


class SourceContribution(BaseModel):
    provider: str
    call_count: int
    completed_call_count: int
    retrieved_candidate_count: int
    new_unique_count: int
    failure_count: int


class SearchExecution(BaseModel):
    candidates: tuple[PaperCandidate, ...]
    rounds: tuple[SearchRound, ...]
    api_calls: int
    elapsed_ms: int
    stop_reason: StopReason
    crawler_traces: tuple[CrawlerTrace, ...] = ()
    citation_relations: tuple[PaperRelation, ...] = ()
    citation_added_candidate_ids: tuple[UUID, ...] = ()
    citation_failures: tuple[str, ...] = ()
    citation_expansion_stats: tuple[CitationExpansionStats, ...] = ()

    def to_action_records(
        self,
    ) -> tuple[tuple[ActionSpec, ...], tuple[ActionOutcome, ...]]:
        specs: list[ActionSpec] = []
        outcomes: list[ActionOutcome] = []
        for search_round in self.rounds:
            action_id = (
                f"legacy-round-{search_round.round_number}-"
                f"{'-'.join(search_round.query_ids)}"
            )
            action_type = {
                QueryPurpose.METHOD: ActionType.SEARCH_METHOD,
                QueryPurpose.DATASET: ActionType.SEARCH_DATASET,
                QueryPurpose.APPLICATION: ActionType.SEARCH_APPLICATION,
                QueryPurpose.LIMITATION: ActionType.SEARCH_EXCLUSION,
            }.get(search_round.query_purpose, ActionType.SEARCH_TOPIC)
            specs.append(
                ActionSpec(
                    action_id=action_id,
                    proposed_by=AgentRole.QUERY_ROUTER,
                    action_type=action_type,
                    query_text=search_round.query_text,
                    source_names=search_round.providers,
                )
            )
            calls = tuple(
                ProviderCallOutcome.from_provider_call(call)
                for call in search_round.calls
            )
            statuses = {call.status for call in calls}
            if ProviderCallStatus.COMPLETED in statuses:
                execution_status = ProviderCallStatus.COMPLETED
            elif ProviderCallStatus.TIMEOUT in statuses:
                execution_status = ProviderCallStatus.TIMEOUT
            elif ProviderCallStatus.BUDGET_EXHAUSTED in statuses:
                execution_status = ProviderCallStatus.BUDGET_EXHAUSTED
            else:
                execution_status = ProviderCallStatus.FAILED
            failures = tuple(
                call.error_code for call in calls if call.error_code is not None
            )
            outcomes.append(
                ActionOutcome(
                    action_id=action_id,
                    execution_status=execution_status,
                    provider_calls=calls,
                    retrieved_count=sum(call.candidate_count for call in calls),
                    new_unique_count=sum(
                        call.new_unique_count for call in calls
                    ),
                    observed_gain=RuntimeProxyGain(
                        failed_calls=sum(
                            call.status
                            in {
                                ProviderCallStatus.FAILED,
                                ProviderCallStatus.TIMEOUT,
                            }
                            for call in calls
                        ),
                        api_cost=len(calls),
                        latency_cost_ms=sum(call.elapsed_ms for call in calls),
                    ),
                    elapsed_ms=sum(call.elapsed_ms for call in calls),
                    failures=failures,
                )
            )
        return tuple(specs), tuple(outcomes)

    @computed_field
    @property
    def query_contributions(self) -> tuple[QueryContribution, ...]:
        query_ids = tuple(
            dict.fromkeys(
                query_id
                for search_round in self.rounds
                for query_id in search_round.query_ids
            )
        )
        contributions: list[QueryContribution] = []
        for query_id in query_ids:
            matching = [
                search_round
                for search_round in self.rounds
                if query_id in search_round.query_ids
            ]
            calls = [
                call
                for search_round in matching
                for call in search_round.calls
                if call.query_id == query_id
            ]
            retrieved = sum(call.candidate_count for call in calls)
            new_unique = sum(call.new_unique_count for call in calls)
            purposes = tuple(
                dict.fromkeys(
                    search_round.query_purpose
                    for search_round in matching
                    if search_round.query_purpose is not None
                )
            )
            contributions.append(
                QueryContribution(
                    query_id=query_id,
                    query_text=next(
                        (
                            search_round.query_text
                            for search_round in matching
                            if search_round.query_text is not None
                        ),
                        None,
                    ),
                    purposes=purposes,
                    round_numbers=tuple(
                        search_round.round_number for search_round in matching
                    ),
                    provider_call_count=len(calls),
                    retrieved_candidate_count=retrieved,
                    new_unique_count=new_unique,
                    marginal_yield=new_unique / retrieved if retrieved else 0.0,
                )
            )
        return tuple(contributions)

    @computed_field
    @property
    def source_contributions(self) -> tuple[SourceContribution, ...]:
        providers = tuple(
            dict.fromkeys(
                call.provider
                for search_round in self.rounds
                for call in search_round.calls
            )
        )
        contributions = []
        for provider in providers:
            calls = [
                call
                for search_round in self.rounds
                for call in search_round.calls
                if call.provider == provider
            ]
            contributions.append(
                SourceContribution(
                    provider=provider,
                    call_count=len(calls),
                    completed_call_count=sum(
                        call.status is ProviderCallStatus.COMPLETED
                        for call in calls
                    ),
                    retrieved_candidate_count=sum(
                        call.candidate_count for call in calls
                    ),
                    new_unique_count=sum(
                        call.new_unique_count for call in calls
                    ),
                    failure_count=sum(
                        call.status
                        in {
                            ProviderCallStatus.FAILED,
                            ProviderCallStatus.TIMEOUT,
                        }
                        for call in calls
                    ),
                )
            )
        return tuple(contributions)


def _contains_forbidden_runtime_key(value: Any) -> bool:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            normalized = str(key).casefold().replace("-", "_")
            if (
                "gold" in normalized
                or "scorer" in normalized
                or normalized == "offline_oracle_gain"
            ):
                return True
            if _contains_forbidden_runtime_key(nested):
                return True
    elif isinstance(value, list | tuple):
        return any(_contains_forbidden_runtime_key(item) for item in value)
    return False


class SearchState(BaseModel):
    original_query: str = Field(min_length=2, max_length=1_000)
    routing_plan: dict[str, Any] | None = None
    constraint_graph: dict[str, Any] | None = None
    immutable_constraints: tuple[str, ...] = ()
    coverage_matrix: dict[str, Any] = Field(default_factory=dict)
    action_history: tuple[ActionSpec, ...] = ()
    action_outcomes: tuple[ActionOutcome, ...] = ()
    provider_status: dict[str, ProviderCallStatus] = Field(default_factory=dict)
    candidate_pool: tuple[UUID, ...] = ()
    related_pool: tuple[UUID, ...] = ()
    review_pool: tuple[UUID, ...] = ()
    rejected_pool: tuple[UUID, ...] = ()
    pool_assignments: dict[str, PoolType] = Field(default_factory=dict)
    boundary_reviews: tuple[dict[str, Any], ...] = ()
    query_time_graph: dict[str, Any] = Field(default_factory=dict)
    visited_action_signatures: tuple[ActionSignature, ...] = ()
    budget_state: BudgetState | None = None
    stop_eligibility: StopEligibility = Field(default_factory=StopEligibility)
    trace_metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def forbid_evaluation_answers_in_runtime_state(self) -> Self:
        if _contains_forbidden_runtime_key(self.model_dump(mode="python")):
            raise ValueError(
                "gold IDs, scorer data, and OfflineOracleGain are forbidden "
                "in runtime state"
            )
        return self
