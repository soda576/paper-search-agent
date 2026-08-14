import asyncio
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID, uuid4

from paper_search.agents.crawler import CrawlerGoal
from paper_search.agents.evidence_judge import EvidenceJudge
from paper_search.agents.query_router import QueryRouter
from paper_search.agents.supervisor import (
    AgentSearchState,
    BoundedSupervisor,
    SupervisorAction,
)
from paper_search.citations.models import RelationType
from paper_search.graph.frontier import OneHopFrontier
from paper_search.literature.candidate_pool import normalize_title
from paper_search.literature.identity import audit_identities
from paper_search.literature.sources import LiteratureSource
from paper_search.models import (
    AdaptiveTraceSummary,
    CreateSearch,
    PaperCandidate,
    SearchHistoryRead,
    SearchMetrics,
    SearchMode,
    SearchRead,
    SearchResults,
    SearchStatus,
    SystemCapabilities,
)
from paper_search.orchestration.context_compiler import ContextCompiler
from paper_search.orchestration.models import (
    AgentRole,
    BudgetState,
    ProviderCallStatus,
    SearchBudget,
    SearchExecution,
    SearchState,
    StopReason,
)
from paper_search.orchestration.search_controller import SearchController
from paper_search.orchestration.source_router import SourceRouter
from paper_search.planning.models import (
    ParsedSearchIntent,
    QueryPurpose,
    QueryTaskType,
)
from paper_search.planning.planner import QueryPlanner
from paper_search.ranking.cross_encoder import CrossEncoderReranker
from paper_search.ranking.evidence_reranker import EvidenceReranker
from paper_search.ranking.p15_final_ranker import (
    P15FinalRanker,
    apply_p23_runtime_output_strategy,
)
from paper_search.ranking.pre_ranker import PreRanker
from paper_search.ranking.rrf_ranker import ReciprocalRankFusionRanker
from paper_search.repository import SearchRepository
from paper_search.verification.coverage import (
    build_coverage_matrix,
    jointly_supported_candidate_ids,
)
from paper_search.verification.model_selector import BoundedModelSelector
from paper_search.verification.models import RelevanceBand, VerificationResult
from paper_search.verification.verifier import DeterministicVerifier


class SearchCapabilityUnavailable(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass
class _AgentWorkflowOutcome:
    execution: SearchExecution
    verifications: dict[UUID, VerificationResult]
    supervisor_traces: list[dict[str, object]]
    selector_traces: list[dict[str, object]]


@dataclass
class _AdaptiveObservation:
    summary: AdaptiveTraceSummary
    trace: dict[str, object]


class SearchService:
    def __init__(
        self,
        repository: SearchRepository,
        sources: Sequence[LiteratureSource],
        *,
        planner: QueryPlanner,
        controller: SearchController | None = None,
        pre_ranker: PreRanker | None = None,
        p15_final_ranker: P15FinalRanker | None = None,
        fusion_ranker: ReciprocalRankFusionRanker | None = None,
        semantic_reranker: CrossEncoderReranker | None = None,
        reranker: EvidenceReranker | None = None,
        model_selector: BoundedModelSelector | None = None,
        review_selector: BoundedModelSelector | None = None,
        supervisor: BoundedSupervisor | None = None,
        p23_output_strategy_enabled: bool = False,
    ) -> None:
        self.repository = repository
        self.sources = sources
        self.planner = planner
        self.controller = controller or SearchController(
            {source.name: source for source in sources}, SourceRouter()
        )
        self.pre_ranker = pre_ranker or PreRanker()
        self.p15_final_ranker = p15_final_ranker
        self.fusion_ranker = fusion_ranker or ReciprocalRankFusionRanker()
        self.semantic_reranker = semantic_reranker
        self.reranker = reranker or EvidenceReranker(DeterministicVerifier())
        self.model_selector = model_selector
        self.review_selector = review_selector or model_selector
        self.supervisor = supervisor
        self.p23_output_strategy_enabled = p23_output_strategy_enabled

    async def search(
        self,
        command: CreateSearch,
        *,
        apply_evidence_reranking: bool = True,
        apply_model_selector: bool | None = None,
        progress: Callable[[str, str, str, int | None], None] | None = None,
    ) -> SearchRead:
        started = time.monotonic()
        if command.use_crawler and getattr(self.controller, "query_evolver", None) is None:
            raise SearchCapabilityUnavailable("DEEP_SEARCH_UNAVAILABLE")
        if command.competition_mode and (
            getattr(self.controller, "query_evolver", None) is None
            or getattr(self.controller, "citation_expander", None) is None
        ):
            raise SearchCapabilityUnavailable("COMPETITION_SEARCH_UNAVAILABLE")
        if command.use_model_selector and self.model_selector is None:
            raise SearchCapabilityUnavailable("MODEL_SELECTOR_UNAVAILABLE")
        if command.use_supervisor and self.supervisor is None:
            raise SearchCapabilityUnavailable("SUPERVISOR_UNAVAILABLE")
        if command.use_supervisor and self.model_selector is None:
            raise SearchCapabilityUnavailable("MODEL_SELECTOR_UNAVAILABLE")
        if (
            command.use_supervisor
            and getattr(self.controller, "query_evolver", None) is None
        ):
            raise SearchCapabilityUnavailable("DEEP_SEARCH_UNAVAILABLE")
        search_id = uuid4()
        self._report(progress, "query_router", "running", "正在解析查询约束", None)
        stage_started = time.monotonic()
        intent = await self.planner.plan(command)
        self._report(
            progress,
            "query_router",
            "completed",
            f"已解析 {len(intent.verification_criteria)} 项可验证约束",
            int((time.monotonic() - stage_started) * 1000),
        )
        supervisor_traces: list[dict[str, object]] = []
        selector_traces: list[dict[str, object]] = []
        verifications: dict[UUID, VerificationResult] | None = None
        if command.competition_mode:
            execution = await self._run_frozen_competition_workflow(intent, progress=progress)
        elif command.use_supervisor:
            remaining_ms = max(
                100,
                1_800_000 - int((time.monotonic() - started) * 1000),
            )
            budget = SearchBudget(
                max_api_calls=200,
                max_rounds=30,
                max_elapsed_ms=remaining_ms,
                max_model_tokens=1_000_000,
            )
            baseline = await self.controller.run(
                intent,
                budget,
                use_query_evolution=True,
            )
            workflow = await self._run_supervised_workflow(
                intent,
                baseline,
                budget,
            )
            execution = workflow.execution
            verifications = workflow.verifications
            supervisor_traces = workflow.supervisor_traces
            selector_traces = workflow.selector_traces
        elif command.use_crawler:
            baseline = await self.controller.run(intent, SearchBudget())
            execution = await self.controller.continue_with_crawler(
                intent,
                baseline,
                SearchBudget(max_rounds=4, max_model_tokens=4_000),
            )
        else:
            self._report(progress, "academic_search", "running", "正在检索学术来源", None)
            stage_started = time.monotonic()
            execution = await self.controller.run(intent, SearchBudget())
            self._report(
                progress,
                "academic_search",
                "completed",
                f"获得 {len(execution.candidates)} 个去重候选",
                int((time.monotonic() - stage_started) * 1000),
            )
        adaptive_observation = await self._observe_adaptive_contracts(
            intent,
            execution,
        )
        provider_summary, errors = self._provider_summary(execution)
        calls = [call for search_round in execution.rounds for call in search_round.calls]
        status = (
            SearchStatus.FAILED
            if calls and not any(call.status is ProviderCallStatus.COMPLETED for call in calls)
            else SearchStatus.COMPLETED
        )
        if command.competition_mode:
            # E3's order is frozen input to stable-ID deduplication and P15R.
            pre_ranked = []
        else:
            ranker = self.fusion_ranker if command.use_supervisor else self.pre_ranker
            pre_ranked = ranker.rank(
                intent,
                execution.candidates,
                supplemental_queries=tuple(
                    trace.query
                    for trace in execution.crawler_traces
                    if trace.query
                ),
            )
        if command.use_supervisor and self.semantic_reranker is not None:
            pre_ranked = await self.semantic_reranker.rerank(
                intent,
                pre_ranked,
            )
        p15_outcome = None
        if command.competition_mode and self.p15_final_ranker is not None:
            self._report(progress, "flash_ranker", "running", "正在进行集合级排序", None)
            stage_started = time.monotonic()
            p15_outcome = await self.p15_final_ranker.rank(
                intent,
                list(execution.candidates),
                case_id=str(search_id),
            )
            if self.p23_output_strategy_enabled:
                p15_outcome = apply_p23_runtime_output_strategy(p15_outcome)
            candidates = p15_outcome.formal_candidates
            additional_candidates = p15_outcome.additional_candidates
            self._report(
                progress,
                "flash_ranker",
                "completed",
                f"输入 {len(execution.candidates)} 个候选，输出 {len(candidates)} 篇正式结果",
                int((time.monotonic() - stage_started) * 1000),
            )
        else:
            additional_candidates: list[PaperCandidate] = []
        model_trace = None
        if p15_outcome is None and apply_evidence_reranking:
            use_model_selector = (
                command.use_model_selector
                if apply_model_selector is None
                else apply_model_selector
            )
            if (
                not command.use_supervisor
                and use_model_selector
                and self.model_selector is not None
            ):
                outcome = await self.model_selector.select(
                    intent,
                    [item.candidate for item in pre_ranked[:20]],
                )
                verifications = outcome.results
                model_trace = outcome.trace.model_dump(mode="json")
            reranked = self.reranker.rank(intent, pre_ranked, verifications)
            eligible_candidates = [
                candidate
                for candidate in reranked
                if candidate.relevance_band is not RelevanceBand.EXCLUDED
            ]
            selector_fallback_occurred = any(
                int(trace.get("fallback_count", 0)) > 0
                for trace in selector_traces
            )
            if (
                command.use_supervisor
                and verifications
            ):
                joint_ids = set(
                    jointly_supported_candidate_ids(
                        intent,
                        execution.candidates,
                        verifications,
                    )
                )
                joint_candidates = [
                    candidate
                    for candidate in eligible_candidates
                    if candidate.id in joint_ids
                ]
                if joint_candidates:
                    eligible_candidates = [
                        *joint_candidates,
                        *(
                            candidate
                            for candidate in eligible_candidates
                            if candidate.id not in joint_ids
                        ),
                    ]
                selected_ids = {
                    candidate_id
                    for candidate_id, verification in verifications.items()
                    if verification.band is RelevanceBand.HIGH
                }
                protected_ids = self._exact_title_candidate_ids(
                    intent,
                    execution.candidates,
                )
                approved_ids = joint_ids | selected_ids | protected_ids
                selected_candidates = [
                    candidate
                    for candidate in eligible_candidates
                    if candidate.id in approved_ids
                ]
                if selected_candidates:
                    eligible_candidates = (
                        [
                            *selected_candidates,
                            *(
                                candidate
                                for candidate in eligible_candidates
                                if candidate.id not in approved_ids
                            ),
                        ]
                        if selector_fallback_occurred
                        else selected_candidates
                    )
                elif not selector_fallback_occurred:
                    eligible_candidates = []
            candidates = eligible_candidates[: command.top_k]
        elif p15_outcome is None:
            candidates = [scored.candidate for scored in pre_ranked[: command.top_k]]
        execution_trace = execution.model_dump(mode="json", exclude={"candidates"})
        execution_trace["candidate_pool_ids"] = (
            [list(self._candidate_identifier_aliases(item)) for item in execution.candidates]
            if command.competition_mode
            else [
                list(self._candidate_identifier_aliases(item.candidate))
                for item in pre_ranked
            ]
        )
        if command.competition_mode:
            execution_trace["candidate_pool_titles"] = [
                candidate.title for candidate in execution.candidates
            ]
            execution_trace["crawler_candidate_titles"] = [
                candidate.title for candidate in execution.candidates
            ]
        if command.competition_mode:
            execution_trace["competition_pipeline"] = {
                "schema_version": 1,
                "policy": "frozen-e3-p15r",
                "stages": [
                    "query_router",
                    "query_evolver_once",
                    "references_only_one_hop",
                    "stable_id_dedup",
                    "p15r_ranker_top5",
                ],
                "citation_relation_type": "REFERENCES",
                "citation_seed_limit": 3,
                "judge_enabled": False,
            }
        if p15_outcome is not None:
            execution_trace["p15r_final_ranker"] = {
                **p15_outcome.trace,
                "additional_candidates": [
                    candidate.model_dump(mode="json")
                    for candidate in additional_candidates
                ],
            }
        if verifications is not None:
            execution_trace["candidate_verifications"] = [
                {
                    "candidate_id": str(item.candidate.id),
                    "paper_ids": list(
                        self._candidate_identifier_aliases(item.candidate)
                    ),
                    "title": item.candidate.title,
                    "band": verification.band,
                    "score": verification.score,
                    "reasons": verification.reasons,
                    "judgements": [
                        judgement.model_dump(mode="json")
                        for judgement in verification.judgements
                    ],
                }
                for item in pre_ranked
                if (
                    verification := verifications.get(item.candidate.id)
                )
                is not None
            ]
        if model_trace is not None:
            execution_trace["model_verification"] = model_trace
        if supervisor_traces:
            execution_trace["supervisor_traces"] = supervisor_traces
        if selector_traces:
            execution_trace["model_verifications"] = selector_traces
        execution_trace["adaptive_observation"] = adaptive_observation.trace
        model_tokens = sum(trace.total_tokens for trace in execution.crawler_traces)
        if intent.analysis_trace is not None:
            model_tokens += intent.analysis_trace.total_tokens
        if p15_outcome is not None:
            model_tokens += p15_outcome.model_tokens
        if model_trace is not None:
            model_tokens += int(model_trace.get("total_tokens", 0))
        model_tokens += sum(
            int(trace.get("total_tokens", 0))
            for trace in (*supervisor_traces, *selector_traces)
        )
        partial_failure_count = sum(
            1
            for provider in provider_summary.values()
            if provider.get("status") == "failed"
        )
        search = SearchRead(
            id=search_id,
            query=command.query,
            top_k=command.top_k,
            status=status,
            provider_summary=provider_summary,
            intent=intent,
            error=(
                {"code": "ALL_SOURCES_FAILED", "providers": errors}
                if status is SearchStatus.FAILED
                else None
            ),
            execution_trace=execution_trace,
            adaptive_summary=adaptive_observation.summary,
            metrics=SearchMetrics(
                mode=(
                    SearchMode.DEEP
                    if (
                        command.use_crawler
                        or command.use_supervisor
                        or command.competition_mode
                    )
                    else SearchMode.FAST
                ),
                api_calls=execution.api_calls,
                model_tokens=model_tokens,
                retrieval_elapsed_ms=execution.elapsed_ms,
                total_elapsed_ms=int((time.monotonic() - started) * 1000),
                result_count=len(candidates),
                source_count=len(provider_summary),
                partial_failure_count=partial_failure_count,
            ),
            created_at=datetime.now(UTC),
        )
        return self.repository.save(search, candidates)

    async def _run_frozen_competition_workflow(
        self,
        intent: ParsedSearchIntent,
        *,
        progress: Callable[[str, str, str, int | None], None] | None = None,
    ) -> SearchExecution:
        self._report(progress, "academic_search", "running", "正在调用路由选中的学术来源", None)
        academic_started = time.monotonic()
        initial = await self.controller.run(
            intent,
            SearchBudget(
                max_api_calls=60,
                max_rounds=8,
                max_elapsed_ms=180_000,
                max_model_tokens=40_000,
            ),
            use_query_evolution=False,
        )
        self._report(
            progress,
            "academic_search",
            "running",
            f"首轮来源返回 {len(initial.candidates)} 个候选，准备补充检索",
            None,
        )
        evolution_budget = SearchBudget(
            max_api_calls=min(500, initial.api_calls + 12),
            max_rounds=min(50, len(initial.rounds) + 2),
            max_elapsed_ms=min(3_600_000, initial.elapsed_ms + 180_000),
            max_model_tokens=40_000,
        )
        self._report(progress, "query_evolver", "running", "正在生成并执行补充查询", None)
        stage_started = time.monotonic()
        evolved = await self.controller.continue_with_crawler(
            intent,
            initial,
            evolution_budget,
            max_query_evolution_steps=1,
            allow_citation_expansion=False,
        )
        supplemental_count = sum(1 for trace in evolved.crawler_traces if trace.query)
        self._report(
            progress,
            "query_evolver",
            "completed",
            f"执行 {supplemental_count} 条补充查询，候选增至 {len(evolved.candidates)} 个",
            int((time.monotonic() - stage_started) * 1000),
        )
        providers = sorted({call.provider for round_ in evolved.rounds for call in round_.calls})
        failures = sum(
            call.status is not ProviderCallStatus.COMPLETED
            for round_ in evolved.rounds
            for call in round_.calls
        )
        self._report(
            progress,
            "academic_search",
            "completed",
            f"{', '.join(providers) or '学术来源'} 返回 {len(evolved.candidates)} 个候选"
            + (f"，{failures} 个调用失败" if failures else ""),
            int((time.monotonic() - academic_started) * 1000),
        )
        seeds = OneHopFrontier(max_seeds=3).rank(
            SearchState(original_query=intent.original_query),
            evolved.candidates,
        )
        self._report(progress, "citation_explorer", "running", "正在执行一跳引用扩展", None)
        stage_started = time.monotonic()
        expanded = await self.controller.continue_with_expansion(
            intent,
            evolved,
            tuple(seed.candidate.id for seed in seeds),
            SearchBudget(
                max_api_calls=min(500, evolved.api_calls + 12),
                max_rounds=min(50, len(evolved.rounds) + 2),
                max_elapsed_ms=min(3_600_000, evolved.elapsed_ms + 180_000),
                max_model_tokens=40_000,
            ),
            relation_type=RelationType.REFERENCES,
        )
        self._report(
            progress,
            "citation_explorer",
            "completed",
            f"从 {len(seeds)} 个种子扩展 {len(expanded.citation_relations)} 条引用关系",
            int((time.monotonic() - stage_started) * 1000),
        )
        return expanded

    @staticmethod
    def _report(
        progress: Callable[[str, str, str, int | None], None] | None,
        stage: str,
        status: str,
        summary: str,
        elapsed_ms: int | None,
    ) -> None:
        if progress is not None:
            progress(stage, status, summary, elapsed_ms)
    @staticmethod
    async def _observe_adaptive_contracts(
        intent: ParsedSearchIntent,
        execution: SearchExecution,
    ) -> _AdaptiveObservation:
        routing_plan = QueryRouter().route(intent)
        actions, outcomes = execution.to_action_records()
        provider_status = {
            call.provider: call.status
            for round_ in execution.rounds
            for call in round_.calls
        }
        state = SearchState(
            original_query=intent.original_query,
            routing_plan=routing_plan.model_dump(mode="json"),
            constraint_graph=routing_plan.constraint_graph.model_dump(
                mode="json"
            ),
            immutable_constraints=routing_plan.immutable_constraints,
            action_history=actions,
            action_outcomes=outcomes,
            provider_status=provider_status,
            candidate_pool=tuple(
                candidate.id for candidate in execution.candidates
            ),
            visited_action_signatures=tuple(
                action.action_signature for action in actions
            ),
            budget_state=BudgetState(
                max_api_calls=max(1, execution.api_calls),
                max_rounds=max(1, len(execution.rounds)),
                max_elapsed_ms=max(100, execution.elapsed_ms),
                used_api_calls=execution.api_calls,
                used_rounds=len(execution.rounds),
                elapsed_ms=execution.elapsed_ms,
                used_model_tokens=sum(
                    trace.total_tokens for trace in execution.crawler_traces
                ),
                max_model_tokens=max(
                    0,
                    sum(
                        trace.total_tokens
                        for trace in execution.crawler_traces
                    ),
                ),
            ),
        )
        judgement = await EvidenceJudge().judge(
            intent,
            execution.candidates,
        )
        state = EvidenceJudge.apply_to_state(state, judgement)
        compiler = ContextCompiler()
        roles = (
            AgentRole.QUERY_ROUTER,
            AgentRole.EVIDENCE_JUDGE,
            AgentRole.HARNESS,
        )
        context_traces = [
            compiler.compile(
                role,
                intent,
                state,
                execution.candidates,
            ).trace.model_dump(mode="json")
            for role in roles
        ]
        identity = audit_identities(
            execution.candidates,
            published_before=intent.published_before,
        )
        summary = compiler.summarize_state(
            state,
            stage="observation_only",
            enabled_roles=roles,
        )
        return _AdaptiveObservation(
            summary=summary,
            trace={
                "schema_version": 1,
                "behavior_mode": "observation_only",
                "context_traces": context_traces,
                "pool_counts": summary.pool_counts,
                "graph_node_count": summary.graph_node_count,
                "graph_edge_count": summary.graph_edge_count,
                "identity_audit": {
                    "duplicate_alias_count": len(
                        identity.duplicate_aliases
                    ),
                    "version_cluster_count": len(
                        identity.version_clusters
                    ),
                    "published_after_cutoff_count": len(
                        identity.published_after_cutoff_ids
                    ),
                    "date_precision_unknown_count": len(
                        identity.date_precision_unknown_ids
                    ),
                    "untrusted_source_count": len(
                        identity.untrusted_source_ids
                    ),
                },
                "disabled_modules": [
                    "query_evolver",
                    "citation_frontier",
                    "boundary_critic",
                    "set_level_final_ranker",
                ],
            },
        )

    async def _run_supervised_workflow(
        self,
        intent: ParsedSearchIntent,
        execution: SearchExecution,
        budget: SearchBudget,
    ) -> _AgentWorkflowOutcome:
        if self.supervisor is None or self.model_selector is None:
            return _AgentWorkflowOutcome(execution, {}, [], [])
        verifications: dict[UUID, VerificationResult] = {}
        supervisor_traces: list[dict[str, object]] = []
        selector_traces: list[dict[str, object]] = []
        previous_actions: list[SupervisorAction] = []
        workflow_started = time.monotonic()
        timed_out = False
        refchain_expanded = False

        def remaining_seconds() -> float:
            workflow_elapsed_ms = int(
                (time.monotonic() - workflow_started) * 1000
            )
            return max(
                0.0,
                (
                    budget.max_elapsed_ms
                    - execution.elapsed_ms
                    - workflow_elapsed_ms
                )
                / 1000,
            )

        for _ in range(20):
            if remaining_seconds() <= 0:
                timed_out = True
                break
            pre_ranked = self.fusion_ranker.rank(
                intent,
                execution.candidates,
                supplemental_queries=tuple(
                    trace.query
                    for trace in execution.crawler_traces
                    if trace.query
                ),
            )
            if self.semantic_reranker is not None:
                pre_ranked = await self.semantic_reranker.rerank(
                    intent,
                    pre_ranked,
                )
            selector_limits = getattr(self.model_selector, "limits", None)
            visible_limit = getattr(selector_limits, "max_candidates", 8)
            visible = [
                item.candidate
                for item in pre_ranked[:visible_limit]
            ]
            pending = [
                candidate
                for candidate in visible
                if candidate.id not in verifications
            ]
            if pending:
                try:
                    async with asyncio.timeout(remaining_seconds()):
                        selection = await self.model_selector.select(
                            intent,
                            pending,
                        )
                except TimeoutError:
                    timed_out = True
                    break
                verifications.update(selection.results)
                selector_traces.append(
                    selection.trace.model_dump(mode="json")
                )
            coverage = build_coverage_matrix(intent, visible, verifications)
            if (
                not refchain_expanded
                and intent.task_type is not QueryTaskType.KNOWN_PAPER
                and callable(
                    getattr(self.controller, "continue_with_expansion", None)
                )
            ):
                refchain_expanded = True
                refchain_seed_ids = self._refchain_seed_ids(
                    visible,
                    verifications,
                )
                if refchain_seed_ids:
                    previous_candidate_count = len(execution.candidates)
                    for relation_type in (
                        RelationType.REFERENCES,
                        RelationType.CITED_BY,
                    ):
                        try:
                            async with asyncio.timeout(remaining_seconds()):
                                execution = (
                                    await self.controller.continue_with_expansion(
                                        intent,
                                        execution,
                                        refchain_seed_ids,
                                        budget,
                                        relation_type=relation_type,
                                    )
                                )
                        except TimeoutError:
                            timed_out = True
                            break
                    if timed_out:
                        break
                    if len(execution.candidates) > previous_candidate_count:
                        continue
            unverified_ids = tuple(
                candidate.id
                for candidate in visible
                if candidate.id not in verifications
            )
            model_tokens = sum(
                trace.total_tokens for trace in execution.crawler_traces
            )
            if intent.analysis_trace is not None:
                model_tokens += intent.analysis_trace.total_tokens
            model_tokens += sum(
                int(trace.get("total_tokens", 0))
                for trace in (*supervisor_traces, *selector_traces)
            )
            state = AgentSearchState(
                intent=intent,
                candidate_ids=tuple(candidate.id for candidate in visible),
                unverified_candidate_ids=unverified_ids,
                joint_match_candidate_ids=jointly_supported_candidate_ids(
                    intent,
                    visible,
                    verifications,
                ),
                coverage=coverage,
                searched_queries=tuple(
                    search_round.query_text
                    for search_round in execution.rounds
                    if search_round.query_text
                ),
                round_count=len(execution.rounds),
                api_calls=execution.api_calls,
                model_tokens=model_tokens,
                elapsed_ms=execution.elapsed_ms
                + int((time.monotonic() - workflow_started) * 1000),
                max_rounds=budget.max_rounds,
                max_api_calls=budget.max_api_calls,
                max_model_tokens=budget.max_model_tokens,
                max_elapsed_ms=budget.max_elapsed_ms,
                marginal_yield=(
                    execution.query_contributions[-1].marginal_yield
                    if execution.query_contributions
                    else None
                ),
                provider_failures=tuple(
                    call.error_code
                    for search_round in execution.rounds
                    for call in search_round.calls
                    if call.error_code
                ),
                previous_actions=tuple(previous_actions),
            )
            try:
                async with asyncio.timeout(remaining_seconds()):
                    supervision = await self.supervisor.decide(state)
            except TimeoutError:
                timed_out = True
                break
            decision = supervision.decision
            previous_actions.append(decision.action)
            supervisor_traces.append(
                {
                    "provider": self.supervisor.provider.name,
                    "model": self.supervisor.provider.model,
                    "action": decision.action,
                    "target_criterion_ids": decision.target_criterion_ids,
                    "query": decision.query,
                    "seed_ids": [
                        str(seed_id) for seed_id in decision.seed_ids
                    ],
                    "candidate_ids": [
                        str(candidate_id)
                        for candidate_id in decision.candidate_ids
                    ],
                    "reason": decision.reason,
                    "prompt_tokens": supervision.prompt_tokens,
                    "completion_tokens": supervision.completion_tokens,
                    "total_tokens": supervision.total_tokens,
                    "elapsed_ms": supervision.elapsed_ms,
                }
            )
            if decision.action is SupervisorAction.STOP:
                break
            if decision.action is SupervisorAction.VERIFY:
                by_id = {candidate.id: candidate for candidate in visible}
                requested = [
                    by_id[candidate_id]
                    for candidate_id in decision.candidate_ids
                    if candidate_id in by_id
                ]
                if not requested:
                    break
                selector = self.review_selector or self.model_selector
                try:
                    async with asyncio.timeout(remaining_seconds()):
                        selection = await selector.select(intent, requested)
                except TimeoutError:
                    timed_out = True
                    break
                verifications.update(selection.results)
                selector_traces.append(
                    selection.trace.model_dump(mode="json")
                )
                continue
            previous_candidate_count = len(execution.candidates)
            previous_api_calls = execution.api_calls
            if decision.action in {
                SupervisorAction.REPLAN,
                SupervisorAction.SEARCH,
            }:
                try:
                    async with asyncio.timeout(remaining_seconds()):
                        execution = await self.controller.continue_with_crawler(
                            intent,
                            execution,
                            budget,
                            goal=CrawlerGoal(
                                target_criterion_ids=decision.target_criterion_ids,
                                instruction=decision.query,
                            ),
                        )
                except TimeoutError:
                    timed_out = True
                    break
            elif decision.action is SupervisorAction.EXPAND:
                try:
                    async with asyncio.timeout(remaining_seconds()):
                        execution = await self.controller.continue_with_expansion(
                            intent,
                            execution,
                            decision.seed_ids,
                            budget,
                        )
                except TimeoutError:
                    timed_out = True
                    break
            if (
                len(execution.candidates) == previous_candidate_count
                and execution.api_calls == previous_api_calls
            ):
                break
        if timed_out:
            execution = execution.model_copy(
                update={"stop_reason": StopReason.DEADLINE_EXCEEDED},
                deep=True,
            )
        return _AgentWorkflowOutcome(
            execution,
            verifications,
            supervisor_traces,
            selector_traces,
        )

    @staticmethod
    def _refchain_seed_ids(
        candidates: list[PaperCandidate],
        verifications: dict[UUID, VerificationResult],
        *,
        limit: int = 10,
    ) -> tuple[UUID, ...]:
        band_priority = {
            RelevanceBand.HIGH: 2,
            RelevanceBand.PARTIAL: 1,
        }
        ranked = []
        for visible_rank, candidate in enumerate(candidates):
            verification = verifications.get(candidate.id)
            if verification is None or verification.band not in band_priority:
                continue
            ranked.append(
                (
                    band_priority[verification.band],
                    verification.score,
                    -visible_rank,
                    candidate.id,
                )
            )
        ranked.sort(reverse=True)
        return tuple(item[3] for item in ranked[:limit])

    def capabilities(self) -> SystemCapabilities:
        return SystemCapabilities(
            providers=tuple(sorted(source.name for source in self.sources)),
            deep_search_available=getattr(self.controller, "query_evolver", None)
            is not None,
            model_selector_available=self.model_selector is not None,
            supervisor_available=(
                self.supervisor is not None
                and self.model_selector is not None
                and getattr(self.controller, "query_evolver", None) is not None
            ),
        )

    @staticmethod
    def _candidate_identifier_aliases(
        candidate: PaperCandidate,
    ) -> tuple[str, ...]:
        aliases: list[str] = []
        if candidate.arxiv_id:
            aliases.append(candidate.arxiv_id.casefold())
        if candidate.doi:
            doi = candidate.doi.casefold().removeprefix("https://doi.org/")
            aliases.append(doi.removeprefix("10.48550/arxiv."))
            aliases.append(doi)
        if candidate.pmid:
            aliases.append(candidate.pmid.casefold().removeprefix("pmid:"))
        if candidate.openalex_id:
            aliases.append(
                candidate.openalex_id.casefold().removeprefix(
                    "https://openalex.org/"
                )
            )
        aliases.extend(
            provenance.provider_work_id.casefold().removeprefix("corpusid:")
            for provenance in candidate.provenance
            if provenance.provider == "semantic_scholar"
            and provenance.provider_work_id.casefold().startswith("corpusid:")
        )
        if not aliases:
            aliases.append(candidate.source_url.casefold())
        return tuple(dict.fromkeys(aliases))

    @staticmethod
    def _exact_title_candidate_ids(
        intent: ParsedSearchIntent,
        candidates: Sequence[PaperCandidate],
    ) -> set[UUID]:
        exact_titles = {
            normalize_title(query.text)
            for query in intent.generated_queries
            if query.purpose is QueryPurpose.TITLE
        }
        return {
            candidate.id
            for candidate in candidates
            if normalize_title(candidate.title) in exact_titles
        }

    @staticmethod
    def _provider_summary(
        execution: SearchExecution,
    ) -> tuple[dict[str, dict[str, object]], dict[str, dict[str, str]]]:
        calls_by_provider: dict[str, list] = {}
        for search_round in execution.rounds:
            for call in search_round.calls:
                calls_by_provider.setdefault(call.provider, []).append(call)

        summary: dict[str, dict[str, object]] = {}
        errors: dict[str, dict[str, str]] = {}
        for provider, calls in calls_by_provider.items():
            completed = [call for call in calls if call.status is ProviderCallStatus.COMPLETED]
            if completed:
                summary[provider] = {
                    "status": "completed",
                    "count": sum(call.candidate_count for call in completed),
                }
                continue
            error = {
                "code": next(
                    (call.error_code for call in calls if call.error_code), "PROVIDER_UNAVAILABLE"
                ),
                "detail": "Provider call failed",
            }
            errors[provider] = error
            summary[provider] = {"status": "failed", **error}
        return summary, errors

    def get(self, search_id: UUID) -> SearchRead | None:
        return self.repository.get(search_id)

    def recent(self, limit: int = 8) -> list[SearchHistoryRead]:
        return self.repository.recent(limit)

    def results(self, search_id: UUID) -> SearchResults | None:
        search = self.repository.get(search_id)
        if search is None:
            return None
        ranker_trace = (search.execution_trace or {}).get("p15r_final_ranker", {})
        additional_items = (
            [PaperCandidate.model_validate(item) for item in ranker_trace["additional_candidates"]]
            if isinstance(ranker_trace, dict)
            and isinstance(ranker_trace.get("additional_candidates"), list)
            else []
        )
        return SearchResults(
            search_id=search_id,
            items=self.repository.results(search_id),
            additional_items=additional_items,
        )
