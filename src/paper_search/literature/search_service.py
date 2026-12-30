import asyncio
import hashlib
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import unquote
from uuid import UUID, uuid4

from paper_search.agents.crawler import CrawlerGoal
from paper_search.agents.evidence_judge import EvidenceJudge
from paper_search.agents.query_router import QueryRouter
from paper_search.agents.supervisor import (
    AgentSearchState,
    BoundedSupervisor,
    SupervisorAction,
)
from paper_search.citations.desktop import DesktopCitations, citation_request, identifier
from paper_search.citations.models import RelationType
from paper_search.graph.frontier import OneHopFrontier
from paper_search.literature.candidate_pool import (
    CandidatePool,
    normalize_arxiv_id,
    normalize_doi,
    normalize_title,
)
from paper_search.literature.editions import combine_editions
from paper_search.literature.flash_recall import FlashRecall, compact_terms, selected_indices
from paper_search.literature.identity import audit_identities
from paper_search.literature.providers.arxiv import ArxivSource
from paper_search.literature.sources import (
    LiteratureQuery,
    LiteratureSource,
    LiteratureSourceError,
    SourcePaper,
)
from paper_search.models import (
    AdaptiveTraceSummary,
    CreateSearch,
    EvidenceLevel,
    PaperCandidate,
    PaperProvenance,
    SearchHistoryRead,
    SearchMetrics,
    SearchMode,
    SearchRead,
    SearchResults,
    SearchStatus,
    SystemCapabilities,
    requested_paper_count,
)
from paper_search.orchestration.budget import ApiCallLedger
from paper_search.orchestration.context_compiler import ContextCompiler
from paper_search.orchestration.models import (
    ActionSpec,
    ActionType,
    AgentRole,
    BudgetState,
    ProviderCall,
    ProviderCallStatus,
    SearchBudget,
    SearchExecution,
    SearchRound,
    SearchState,
    StopReason,
)
from paper_search.orchestration.search_controller import SearchController
from paper_search.orchestration.source_router import SourceRouter
from paper_search.planning.models import (
    CriterionKind,
    GeneratedQuery,
    ParsedSearchIntent,
    QueryPurpose,
    QueryTaskType,
    VerificationCriterion,
)
from paper_search.planning.planner import QueryPlanner
from paper_search.planning.query_generator import is_probable_title
from paper_search.planning.task_router import described_work, original_description
from paper_search.ranking.cross_encoder import CrossEncoderReranker
from paper_search.ranking.evidence_reranker import EvidenceReranker
from paper_search.ranking.original_work import _contribution, named_invention, rank_originals, verify_original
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
from paper_search.verification.models import CriterionVerdict, RelevanceBand, VerificationResult
from paper_search.verification.verifier import DeterministicVerifier


def _supplement_record(paper: PaperCandidate) -> bool:
    if (paper.venue_type or "").casefold() in {"ebook platform", "book", "book-chapter"}:
        return True
    if re.search(r"\b(?:ebooks|choice reviews online)\b", paper.venue or "", re.I):
        return True
    # Repository deposits can share the paper's title, keywords and DOI metadata.
    return bool(
        re.search(
            r"(?:^|[:–—-]\s*)(?:public\s+)?(?:reproducibility package|replication data|"
            r"supplementary (?:material[s]?|data|files?))(?:\s+(?:for|of)\b|$)",
            paper.title, re.I,
        )
        or re.match(
            r"(?:this|the) (?:record|deposit|archive|repository) (?:provides|contains|includes)\b"
            r".{0,75}\b(?:reproducibility package|replication files|supplementary material)\b",
            paper.abstract or "", re.I,
        )
    )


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
        flash: FlashRecall | None = None,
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
        self.flash = flash
        self.controller = controller or SearchController(
            {source.name: source for source in sources}, SourceRouter()
        )
        self.pre_ranker = pre_ranker or PreRanker()
        self.p15_final_ranker = p15_final_ranker
        self.fusion_ranker = fusion_ranker or ReciprocalRankFusionRanker()
        self.semantic_reranker = semantic_reranker
        self.reranker = reranker or EvidenceReranker(DeterministicVerifier())
        self.desktop_reranker = EvidenceReranker(DeterministicVerifier(expand_modalities=True))
        self.model_selector = model_selector
        self.review_selector = review_selector or model_selector
        self.supervisor = supervisor
        self.p23_output_strategy_enabled = p23_output_strategy_enabled

    def _desktop_cache_key(self, command: CreateSearch) -> str | None:
        if command.desktop_mode != "balanced" or command.competition_mode:
            return None
        payload = command.model_dump_json(exclude={"refresh"})
        sources = ",".join(sorted(source.name for source in self.sources))
        return hashlib.sha256(f"desktop-v13.1:{bool(self.flash)}:{sources}:{payload}".encode()).hexdigest()

    def cached_search_id(self, command: CreateSearch) -> UUID | None:
        key = self._desktop_cache_key(command)
        return self.repository.recent_search_id(key) if key and not command.refresh else None

    async def search(
        self,
        command: CreateSearch,
        *,
        apply_evidence_reranking: bool = True,
        apply_model_selector: bool | None = None,
        progress: Callable[[str, str, str, int | None], None] | None = None,
        on_preview: Callable[[list[PaperCandidate]], None] | None = None,
    ) -> SearchRead:
        started = time.monotonic()
        if command.desktop_mode == "local" and not command.competition_mode:
            return await self._search_local(command, progress)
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
        desktop = command.desktop_mode is not None and not command.competition_mode
        request = citation_request(command.query) if desktop else None
        lookup_command = command
        if request:
            title = request[0]
            lookup_command = command.model_copy(update={
                "query": title if re.match(r"^(?:doi:|10\.\d{4,9}/|arxiv:|\d{4}\.\d{4,5}$)", title, re.I)
                else f'"{title}"', "year_from": None, "year_to": None, "published_before": None,
            })
        direct = await self._desktop_lookup(lookup_command, citation=bool(request)) if desktop else None
        parallel = (
            desktop
            and command.desktop_mode == "balanced"
            and command.flash_assist is not None
            and not direct
            and not request
            and not re.match(r"^(?:https?://|doi:|10\.\d{4,9}/|arxiv:|\d{4}\.\d{4,5})", command.query, re.I)
            and not named_invention(command.query)
            and not re.search(
                r"期刊|发表在|发表于|收录于|作者|追加条件|排除|不含|\b(?:author|published in|excluding)\b",
                command.query,
                re.I,
            )
            and not command.query.startswith(('"', "“"))
        )
        flash = self.flash if parallel and command.flash_assist else None
        assist = {}
        plan_command = command
        if direct:
            plan_command = command.model_copy(update={"desktop_mode": None})
        elif parallel:
            # Keep desktop constraints, replacing only the legacy model expansion.
            plan_command = command.model_copy(update={"flash_assist": False})
        intent = await self.planner.plan(plan_command)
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
        verified_hint = None
        if desktop:
            intent = self._desktop_intent(intent) if direct is None else intent
            lookup = direct
            if (not request and not direct and command.desktop_mode == "balanced" and described_work(intent)
                    and intent.title_hint and (requested_paper_count(command.query) or 1) == 1
                    and not intent.published_before):
                self._report(progress, "academic_search", "running", "正在核对原作题名与来源", None)
                hinted = await self._desktop_lookup(command, hint_intent=intent)
                if hinted:
                    ranked = self.desktop_reranker.rank(
                        intent, self.pre_ranker.rank(intent, hinted.candidates)
                    )
                    verified_hint = await verify_original(intent, ranked)
                    if verified_hint:
                        lookup = hinted
            batch = DesktopCitations(self.sources, request[1] if request else RelationType.REFERENCES)
            if parallel and not lookup:
                execution = await self._parallel_search(intent, flash, assist, progress)
            elif request and not lookup:
                self._report(
                    progress, "citation_explorer", "failed", "未能确认原论文，请提供完整题名或 DOI", 0
                )
                execution = SearchExecution(
                    candidates=(),
                    rounds=(),
                    api_calls=0,
                    elapsed_ms=0,
                    stop_reason=StopReason.COMPLETE,
                    citation_failures=("seed_not_found",),
                )
            else:
                async with asyncio.TaskGroup() as tasks:
                    execution = await self._run_desktop_workflow(
                        command, intent, direct=lookup, progress=progress, on_preview=on_preview,
                        batch=batch, tasks=tasks, explicit=bool(request),
                    )
            execution = execution.model_copy(update={"elapsed_ms": int((time.monotonic()-started)*1000)})
        elif command.competition_mode:
            execution = await self._run_frozen_competition_workflow(
                intent, progress=progress, on_preview=on_preview
            )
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
            if (request and execution.citation_failures) or (
                calls and not any(call.status is ProviderCallStatus.COMPLETED for call in calls)
            )
            else SearchStatus.COMPLETED
        )
        if desktop:
            pre_ranked = self.pre_ranker.rank(intent, execution.candidates)
            if not request and not direct and original_description(intent):
                pre_ranked = rank_originals(intent, pre_ranked)
        elif command.competition_mode:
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
                (
                    f"输入 {len(execution.candidates)} 个候选，输出 {len(candidates)} 篇正式结果"
                    if p15_outcome.trace.get("status") == "completed"
                    else f"模型精排未完成，按候选顺序展示 {len(candidates)} 篇结果"
                ),
                int((time.monotonic() - stage_started) * 1000),
            )
        else:
            additional_candidates: list[PaperCandidate] = []
        model_trace = None
        if desktop:
            checked = self.desktop_reranker.rank(intent, pre_ranked)
            priority = {item.id for item in checked} if direct else self._desktop_matches(intent, checked)
            original = verified_hint
            if (
                not request
                and not direct
                and not original
                and (requested_paper_count(command.query) or 1) == 1
            ):
                original = await verify_original(intent, checked)
                if not original and described_work(intent) and named_invention(intent.original_query):
                    priority = set()
            if original:
                evidence = self.desktop_reranker.verifier.verify(
                    intent, original, judgements=tuple(original.criterion_judgements),
                ).model_copy(update={"reasons": original.match_reasons})
                scored = next(item for item in pre_ranked if item.candidate.id == original.id)
                candidates = self.desktop_reranker.rank(intent, [scored], {original.id: evidence})
            else:
                candidates = [item for item in checked if item.id in priority]
                if parallel and not lookup and checked:
                    candidates = await self._rank_question(
                        intent, checked, priority, flash, assist, progress,
                    )
                if not request:
                    candidates = combine_editions(candidates)
                    # Prefer the earliest edition of an explicitly named work by the same authors.
                    if candidates and intent.semantic_query and not (intent.year_from or intent.year_to):
                        first = candidates[0]
                        if (first.authors and first.year and len(intent.semantic_query.split()) >= 3
                                and normalize_title(first.title) == normalize_title(intent.semantic_query)):
                            same = [p for p in candidates if p.authors == first.authors and p.year
                                    and p.relevance_band == first.relevance_band
                                    and normalize_title(p.title) == normalize_title(first.title)]
                            oldest = min(same, key=lambda p: p.year)
                            candidates.remove(oldest)
                            candidates.insert(0, oldest)
                candidates = candidates[:command.top_k]
            if direct:
                candidates = [item.model_copy(update={"ranking_score": None}) for item in candidates]
            selected = {item.id for item in candidates}
            additional_candidates = self._desktop_suggestions(intent, checked, selected, priority)
            self._report(progress, "flash_ranker", "completed", f"{len(candidates)} 篇重点结果", None)
        elif p15_outcome is None and apply_evidence_reranking:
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
                eligible_candidates = sorted(
                    (
                        candidate
                        for candidate in eligible_candidates
                        if selector_fallback_occurred or candidate.id in approved_ids
                    ),
                    key=lambda candidate: (
                        candidate.id not in approved_ids,
                        candidate.id not in joint_ids,
                    ),
                )
            candidates = eligible_candidates[: command.top_k]
        elif p15_outcome is None:
            candidates = [scored.candidate for scored in pre_ranked[: command.top_k]]
        execution_trace = execution.model_dump(mode="json", exclude={"candidates"})
        if desktop:
            execution_trace["desktop_search"] = {
                "profile": command.desktop_mode,
                "flash": assist,
                "citation_requests": batch.requests,
                "citation_seeds": batch.selected,
                "citation_top10": sum(
                    p.id in execution.citation_added_candidate_ids for p in candidates[:10]
                ),
                "original_work_id": str(original.id) if original else None,
                "identifier_match": bool(direct and direct.rounds[0].query_purpose is QueryPurpose.PRIMARY),
                "title_match": bool(direct and direct.rounds[0].query_purpose is QueryPurpose.TITLE),
                "additional_candidates": [item.model_dump(mode="json") for item in additional_candidates],
            }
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
        model_tokens += sum(step["tokens"] for step in assist.values())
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
            requested_count=requested_paper_count(command.query) if command.desktop_mode else None,
            status=status,
            provider_summary=provider_summary,
            intent=intent,
            error=(
                {"code": "CITATION_UNAVAILABLE" if request else "ALL_SOURCES_FAILED", "providers": errors}
                if status is SearchStatus.FAILED else None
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
                        or command.desktop_mode == "deep"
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
        cache_key = self._desktop_cache_key(command) if (
            status is SearchStatus.COMPLETED and candidates
        ) else None
        return self.repository.save(
            search, candidates, cache_key=cache_key, cache_ttl_seconds=90 if partial_failure_count else 900
        )

    async def _parallel_search(self, intent, flash, assist, progress) -> SearchExecution:
        started = time.monotonic()
        self._report(progress, "academic_search", "running", "正在并行检索学术来源", None)
        question = intent.original_query
        terms = compact_terms(intent.semantic_query or question)
        plan = await flash.complete("rewrite", question, [], assist) if flash else {}
        short = plan.get("terms", " ".join(terms.split()[:6]))
        if len(short) < 2:
            short = question[:300]
        queries = {
            "semantic_scholar": short, "openalex": short, "arxiv": " ".join(short.split()[:4]),
            "crossref": plan.get("web", terms), "serper": plan.get("web", terms),
        }
        if re.search(r"clinical|medical|patient|medicine|depression|临床|医学|抑郁", question, re.I):
            queries["pubmed"] = short
        sources = tuple(s.name for s in self.sources if s.name in queries)

        def enough(items):
            # An isolated provider hit is not a reason to cut off other indexes.
            providers = {s.provider for p in items for s in p.provenance}
            return (len(providers) >= 2 and bool(providers & {"semantic_scholar", "serper"})
                    and any(len({s.provider for s in p.provenance}) >= 2 for p in items))

        round_, papers, calls = await self.controller.execute_retrieval_action(
            ActionSpec(action_id="desktop-parallel", proposed_by=AgentRole.QUERY_ROUTER,
                       action_type=ActionType.SEARCH_TOPIC, query_text=short, source_names=sources),
            intent, (), BudgetState(max_api_calls=10, max_rounds=1, max_elapsed_ms=5300),
            quick_web=True, source_queries=queries, stop_when=enough,
        )
        elapsed = int((time.monotonic() - started) * 1000)
        self._report(progress, "academic_search", "completed", f"获得 {len(papers)} 个去重候选", elapsed)
        return SearchExecution(candidates=papers, rounds=(round_,), api_calls=calls,
                               elapsed_ms=elapsed, stop_reason=StopReason.COMPLETE)

    async def _rank_question(self, intent, checked, priority, flash, assist, progress):
        # Only natural language topic descriptions may relax literal word overlap.
        question = intent.original_query
        topic_only = (not any(c.required and c.kind != CriterionKind.TOPIC
                              for c in intent.verification_criteria)
                      and not (intent.year_from or intent.year_to or intent.venues or intent.authors
                               or intent.exclusions or intent.published_before or intent.publication_types
                               or intent.quality_constraints or intent.citation_count_min)
                      and not named_invention(question)
                      and (len(question.split()) >= 6 or "?" in question or "？" in question
                           or bool(re.search(r"[一-鿿]", question))))
        eligible = [p for p in checked if p.id in priority or (
            topic_only and not _supplement_record(p) and p.relevance_band != RelevanceBand.EXCLUDED
            and all(j.verdict != CriterionVerdict.CONTRADICT for j in p.criterion_judgements))]
        if not eligible:
            return []
        keywords = set(re.findall(r"[a-z0-9]+", compact_terms(question).lower()))

        def overlap(paper):
            title = set(re.findall(r"[a-z0-9]+", paper.title.lower()))
            abstract = set(re.findall(r"[a-z0-9]+", (paper.abstract or "").lower()))
            return len(keywords & title), len(keywords & (title | abstract))

        def score(paper):
            title, total = overlap(paper)
            return title * 2 + total + sum(4 / (1 + s.provider_rank) for s in paper.provenance)

        ranked = sorted(eligible, key=score, reverse=True)
        # Reserve slots for top provider hits even when the question uses different wording.
        pool = sorted(ranked, key=lambda p: not any(s.provider_rank <= 4 for s in p.provenance))[:40]
        selected = []
        result = {}
        if flash:
            self._report(progress, "flash_ranker", "running", "Flash 正在筛选题名和摘要", None)
            result = await flash.complete("rank", question, pool, assist)
            selected = [pool[i] for i in selected_indices(result.get("ids"), len(pool))]
        if not result and topic_only:
            selected = [
                p for p in pool if overlap(p)[0] >= 2 and overlap(p)[1] >= max(3, len(keywords) * 0.5)
            ][:5]
        ordered = {p.id: p for p in selected}
        ordered.update((p.id, p) for p in checked if p.id in priority)
        return [p if p.id in priority else p.model_copy(update={
            "recommendation_note": "主题相关 · 待核验", "ranking_score": None,
        }) for p in ordered.values()]

    async def _desktop_lookup(
        self, command: CreateSearch, *, hint_intent: ParsedSearchIntent | None = None, citation: bool = False,
    ) -> SearchExecution | None:
        title_hint = hint_intent.title_hint if hint_intent else None
        if not title_hint and (command.year_from or command.year_to or command.published_before):
            return None
        query = f'"{title_hint}"' if title_hint else unquote(command.query.strip())
        doi = re.fullmatch(r"(?:(?:https?://(?:dx\.)?doi\.org/|doi:\s*))?(10\.\d{4,9}/[^\s?#]+)", query, re.I)
        arxiv = re.fullmatch(
            r"(?:(?:https?://arxiv\.org/(?:abs|pdf)/|arxiv:\s*))?"
            r"((?:\d{4}\.\d{4,5}|[a-z.-]+/\d{7})(?:v\d+)?)(?:\.pdf)?",
            query,
            re.I,
        )
        if doi:
            providers = {"crossref"}
        elif arxiv:
            providers = {"arxiv"}
        else:
            quoted_title = query.startswith(('"', "“")) and query.endswith(('"', "”"))
            if not quoted_title and ":" not in query:
                query = re.sub(r"\s+论文$", "", query)
            if not quoted_title and not (len(query.split()) >= 3 and is_probable_title(query)):
                return None
            query = query.strip('"“”')
            providers = (
                {"openalex", "semantic_scholar", "arxiv"} if title_hint else {"openalex", "semantic_scholar"}
            )
        descriptor = "identifier match" if doi or arxiv else "exact title match"
        purpose = QueryPurpose.PRIMARY if doi or arxiv else QueryPurpose.TITLE
        ledger = ApiCallLedger(4, stop_retries=asyncio.Event())
        started = time.monotonic()

        async def fetch(source: LiteratureSource) -> tuple[str, list[SourcePaper]]:
            papers: list[SourcePaper] = []
            try:
                async with asyncio.timeout(
                    2.45 if purpose is QueryPurpose.TITLE and not hint_intent and not citation else 3
                ):
                    if doi and (lookup := getattr(source, "lookup_doi", None)):
                        papers = await lookup(doi[1].lower(), ledger=ledger)
                    elif arxiv and (lookup := getattr(source, "lookup_ids", None)):
                        papers = await lookup((arxiv[1].lower(),), ledger=ledger)
                    elif purpose is QueryPurpose.TITLE:
                        title_query = LiteratureQuery(
                            query, limit=15, title_match=True,
                            year_from=hint_intent.year_from if hint_intent else None,
                            year_to=hint_intent.year_to if hint_intent else None,
                        )
                        try:
                            papers = await source.search(title_query, ledger=ledger)
                        except LiteratureSourceError as error:
                            if (source.name != "openalex" or error.code != "SOURCE_RATE_LIMITED"
                                    or "arxiv" in providers):
                                raise
                            backup = next((s for s in self.sources if s.name == "arxiv"), None)
                            if not backup:
                                raise
                            source = backup
                            papers = await source.search(title_query, ledger=ledger)
                        # The title index can be empty for reports indexed by general search.
                        # Keep the original deadline and the exact title check below.
                        if not papers and source.name == "openalex" and not hint_intent and not citation:
                            papers = await source.search(LiteratureQuery(query, limit=15), ledger=ledger)
            except (LiteratureSourceError, TimeoutError, ValueError):
                return source.name, []
            if doi:
                papers = [item for item in papers if normalize_doi(item.doi) == normalize_doi(doi[1])]
            elif arxiv:
                papers = [
                    item
                    for item in papers
                    if normalize_arxiv_id(item.arxiv_id) == normalize_arxiv_id(arxiv[1])
                ]
            else:
                papers = [item for item in papers if normalize_title(item.title) == normalize_title(query)]
            if (not hint_intent and len(papers) == 1 and papers[0].abstract and papers[0].year
                    and (papers[0].arxiv_id or papers[0].doi) and ledger.stop_retries is not None):
                ledger.stop_retries.set()
            return source.name, papers

        tasks = [asyncio.create_task(fetch(source)) for source in self.sources if source.name in providers]
        if hint_intent or citation or purpose is QueryPurpose.TITLE:
            outcomes = []
            try:
                for done in asyncio.as_completed(tasks):
                    provider, records = await done
                    outcomes.append((provider, records))
                    if not citation and not hint_intent:
                        if any(p.arxiv_id and p.abstract and (p.doi or provider == "arxiv") for p in records):
                            break
                        continue
                    if citation:
                        if any(p.openalex_id for p in records) or (
                            records and (arxiv or doi or provider == "arxiv")
                        ):
                            break
                        continue
                    # A full record can enter evidence verification immediately.
                    # Incomplete records still have a chance to merge across sources.
                    if len(records) == 1 and records[0].abstract and records[0].arxiv_id and records[0].year:
                        if ((hint_intent.year_from or 0) <= records[0].year <= (hint_intent.year_to or 9999)):
                            break
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
        else:
            outcomes = await asyncio.gather(*tasks)
        pool = CandidatePool()
        calls = []
        elapsed = int((time.monotonic() - started) * 1000)
        for provider, papers in outcomes:
            if not papers:
                continue
            before = len(pool.items())
            for rank, paper in enumerate(papers, 1):
                pool.add(paper, query_id="q0", rank=rank)
            calls.append(
                ProviderCall(
                    round_number=1,
                    query_id="q0",
                    provider=provider,
                    status=ProviderCallStatus.COMPLETED,
                    query_text=query,
                    elapsed_ms=elapsed,
                    candidate_count=len(papers),
                    new_unique_count=len(pool.items()) - before,
                )
            )
        if not pool.items() or (len(pool.items()) > 1 and (doi or arxiv or hint_intent)):
            return None
        return SearchExecution(
            candidates=tuple(pool.items()),
            api_calls=ledger.used,
            elapsed_ms=elapsed,
            stop_reason=StopReason.COMPLETE,
            rounds=(
                SearchRound(
                    round_number=1,
                    query_ids=("q0",),
                    providers=tuple(call.provider for call in calls),
                    route_reasons={call.provider: descriptor for call in calls},
                    calls=tuple(calls),
                    unique_candidate_count=len(pool.items()),
                    query_text=query,
                    query_purpose=purpose,
                ),
            ),
        )

    @staticmethod
    def _desktop_intent(intent: ParsedSearchIntent) -> ParsedSearchIntent:
        # Keep the original question for verification. A full English instruction
        # as a Boolean search string often eliminates the target abstract.
        if not intent.semantic_query and intent.year_from and intent.year_from == intent.year_to:
            description = re.match(r"find (?:a|the) .{0,48}?\bpaper\b\s+(.+)", intent.original_query, re.I)
            if description:
                terms = re.split(r"\b(?:to produce|that reports|and reports|and achieves|that achieves)\b",
                                 description[1], maxsplit=1, flags=re.I)[0]
                terms = re.sub(
                    r"\b(?:that|which|using|uses|combines|for|through|a|the|and|on|in|with|adapts)\b",
                    " ",
                    terms,
                    flags=re.I,
                )
                # Keep complete method phrases or the named benchmarks at the end of a long request.
                if re.match(r"combines\b", description[1], re.I):
                    terms = re.split(r"\bon\b", terms, maxsplit=1)[0]
                datasets = re.search(r"\bon\s+([A-Z][\w-]+(?:\s+[A-Z][\w-]+)*\s+and\s+[A-Z][\w-]+)[.?!]?$",
                                     description[1])
                if datasets and len(terms.split()) > 5:
                    prefix = description[1][:datasets.start()].split()[-2:]
                    terms = " ".join(prefix + datasets[1].replace(" and ", " ").split())
                words = terms.split()
                if 3 <= len(words) <= 5:
                    intent = intent.model_copy(update={"semantic_query": " ".join(words)})
        if (not intent.semantic_query and not intent.verification_criteria and not intent.title_hint
                and re.match(r"^(?:what|which|is|are|do|does|has|have|how|can|where|find|show|give)\b",
                             intent.original_query, re.I)):
            # Remove conversational scaffolding, preserving the original question and technical words.
            stop = set("what which where when how can could find give show has have been there any "
                       "the are was does did for that this and with from papers paper work studies study "
                       "research about using uses use used evaluates investigates".split())
            words = re.findall(r"[a-zA-Z][\w+-]+", intent.original_query)
            terms = [
                word
                for word in words
                if word.lower() not in stop and (len(word) > 2 or word.isupper() or word.lower() == "no")
            ]
            if len(words) >= 7 and len(terms) >= 3:
                intent = intent.model_copy(update={"semantic_query": " ".join(terms)})
        if intent.title_hint and described_work(intent) and 3 <= len(intent.title_hint.strip()) <= 300:
            primary, *others = intent.generated_queries
            hint = GeneratedQuery(query_id=f"q{len(others) + 1}", text=intent.title_hint.strip(),
                                  language=primary.language, purpose=QueryPurpose.TOPIC)
            intent = intent.model_copy(update={"generated_queries": (primary, hint, *others)})
        if intent.task_type is QueryTaskType.KNOWN_PAPER:
            if intent.semantic_query and not described_work(intent) and not any(
                q.purpose is QueryPurpose.TITLE for q in intent.generated_queries
            ):
                title = GeneratedQuery(
                    query_id=f"q{len(intent.generated_queries)}",
                    text=intent.semantic_query,
                    language=intent.generated_queries[0].language,
                    purpose=QueryPurpose.TITLE,
                )
                intent = intent.model_copy(update={"generated_queries": (*intent.generated_queries, title)})
            if not described_work(intent):
                return intent
        if intent.verification_criteria:
            # Planner paraphrases improve ranking without becoming separate requirements.
            text = normalize_title(re.sub(r"[-–—]", " ", intent.original_query))
            translated = normalize_title(re.sub(r"[-–—]", " ", intent.semantic_query or ""))
            topic_criteria = [
                item for item in intent.verification_criteria if item.kind is CriterionKind.TOPIC
            ]
            required_topics = {
                item.criterion_id for item in topic_criteria if normalize_title(item.value) in text
            }
            if not required_topics and described_work(intent):
                # Prefer a translated topic anchored by a name the user actually supplied.
                named_terms = set(re.findall(r"[a-z][a-z0-9]{2,}", text))
                required_topics = {
                    item.criterion_id for item in topic_criteria
                    if normalize_title(item.value) in translated
                    and named_terms.intersection(normalize_title(item.value).split())
                }
            if not required_topics and topic_criteria:
                facet_words = set(normalize_title(" ".join((*intent.modalities, *intent.methods))).split())
                primary = max(
                    topic_criteria,
                    key=lambda item: len(set(normalize_title(item.value).split()) - facet_words),
                )
                required_topics = {primary.criterion_id}
            modalities = {item.value.casefold() for item in intent.verification_criteria
                          if item.kind is CriterionKind.MODALITY and item.required}
            if modalities.intersection({"speech", "语音"}) and modalities.intersection({"text", "文本"}):
                # Both modalities are already checked individually. A planner paraphrase
                # such as “audio-text multimodal learning” adds no independent topic.
                generic = {"speech", "spoken", "audio", "text", "textual", "and", "with", "multimodal",
                           "multi", "modal", "modality", "modalities", "learning", "using"}
                # A request made up solely of the two modalities has no separate
                # topic constraint. Keep any other user-supplied domain or task.
                remaining = re.sub(
                    r"帮我|我想|请|查找|搜索|检索|找|搜|推荐|返回|一下|[0-9零〇一二两三四五六七八九十百]+篇|"
                    r"同时使用|共同使用|同时|使用|融合|联合|语音|文本|模态|和|与|以及|的|论文|文献|[\s，。、！？,.!?]",
                    "", intent.original_query,
                )
                if not remaining:
                    required_topics.clear()
                for item in topic_criteria:
                    tokens = set(re.findall(r"[a-z]+", item.value.lower()))
                    if (tokens and tokens <= generic and not re.search(r"[\u3400-\u9fff]", item.value)
                            and tokens.intersection({"speech", "audio", "spoken"})
                            and tokens.intersection({"text", "textual"})
                            and not re.search(r"学习|\blearning\b", intent.original_query, re.I)):
                        required_topics.discard(item.criterion_id)
            criteria = []
            for item in intent.verification_criteria:
                value = normalize_title(re.sub(r"[-–—]", " ", item.value))
                paraphrased_method = (
                    intent.task_type is not QueryTaskType.KNOWN_PAPER
                    and item.kind is CriterionKind.METHOD and value not in text and value not in translated
                )
                paraphrased_topic = (
                    item.kind is CriterionKind.TOPIC and item.criterion_id not in required_topics
                    and not (intent.task_type is QueryTaskType.KNOWN_PAPER and value in translated)
                )
                criteria.append(
                    item.model_copy(update={"required": False})
                    if paraphrased_method or paraphrased_topic
                    else item
                )
            return intent.model_copy(update={"verification_criteria": tuple(criteria)})
        return intent.model_copy(
            update={
                "verification_criteria": (
                    VerificationCriterion(
                        criterion_id="c0",
                        kind=CriterionKind.TOPIC,
                        value=intent.semantic_query or intent.original_query,
                    ),
                )
            }
        )

    def _desktop_matches(self, intent: ParsedSearchIntent, papers: Sequence[PaperCandidate]) -> set[UUID]:
        exact = (
            self._exact_title_candidate_ids(intent, papers)
            if intent.task_type is QueryTaskType.KNOWN_PAPER
            else set()
        )
        if intent.task_type is QueryTaskType.KNOWN_PAPER:
            plain_title = normalize_title(intent.original_query)
            exact.update(item.id for item in papers if normalize_title(item.title) == plain_title)
        required = {item.criterion_id for item in intent.verification_criteria if item.required}
        modalities = {item.value.casefold() for item in intent.verification_criteria
                      if item.kind is CriterionKind.MODALITY and item.required}
        joint_speech_text = (
            modalities.intersection({"speech", "audio", "语音"})
            and modalities.intersection({"text", "文本"})
            and re.search(
                r"同时使用|融合|双模态|联合使用|\b(?:jointly|fusion|combine)\b", intent.original_query, re.I
            )
        )
        matches = set()
        seen_titles: set[str] = set()
        explicit_quota = requested_paper_count(intent.original_query) is not None
        for paper in papers:
            if paper.relevance_band is RelevanceBand.EXCLUDED or _supplement_record(paper):
                continue
            judgements = [item for item in paper.criterion_judgements if item.criterion_id in required]
            if joint_speech_text:
                evidence = re.sub(
                    r"\b(?:(?:hate|offensive|free) speech|text[- ]to[- ]speech)\b",
                    "",
                    f"{paper.title}. {paper.abstract or ''}",
                    flags=re.I,
                )
                compares_modalities = re.search(
                    r"\b(?:audio|speech|text)\s+(?:vs\.?|versus)\s+(?:audio|speech|text)\b", paper.title, re.I
                )
                joint_signal = (r"joint|integrat|fusion|fuse|combin|concatenat" if compares_modalities else
                               r"joint|integrat|fusion|fuse|combin|mixing|both|pair|multi.?modal|cross.?modal|融合|联合")
                if not any(
                    re.search(r"\b(?:speech|audio|spoken|acoustic|voice)\b|语音", sentence, re.I)
                    and re.search(r"\b(?:text|textual|transcripts?|transcriptions?)\b|文本", sentence, re.I)
                    and re.search(joint_signal, sentence, re.I)
                    and not ("双模态" in intent.original_query and re.search(
                        r"\b(?:video|facial|face|visual|image|images|eeg)\b|视觉|图像|人脸", sentence, re.I
                    ))
                    and not re.search(r"\b(?:versus|vs|comparison|separately)\b", sentence, re.I)
                    for sentence in re.split(r"[.!?。]", evidence)
                ):
                    continue
            if required - {item.criterion_id for item in judgements}:
                continue
            if paper.id in exact:
                judgements = [item for item in judgements if item.kind is not CriterionKind.TOPIC]
            if (judgements or paper.id in exact) and all(
                item.verdict is CriterionVerdict.SUPPORT or item.kind is CriterionKind.EXCLUSION
                for item in judgements
            ):
                title = normalize_title(paper.title)
                if explicit_quota and title in seen_titles:
                    continue
                matches.add(paper.id)
                seen_titles.add(title)
        return (matches & exact) or matches

    @staticmethod
    def _desktop_suggestions(intent: ParsedSearchIntent, checked: Sequence[PaperCandidate],
                             selected: set[UUID], priority: set[UUID]) -> list[PaperCandidate]:
        required = {c.criterion_id for c in intent.verification_criteria if c.required}
        related = []
        alternatives = []
        seen = {normalize_title(p.title) for p in checked if p.id in selected}
        for paper in checked:
            title = normalize_title(paper.title)
            if title in seen or paper.id in selected or _supplement_record(paper):
                continue
            judgements = [j for j in paper.criterion_judgements if j.criterion_id in required]
            topics = [
                j
                for j in judgements
                if j.kind
                in {CriterionKind.TOPIC, CriterionKind.METHOD, CriterionKind.DATASET, CriterionKind.MODALITY}
            ]
            if topics and paper.id not in priority:
                named = intent.title_hint and normalize_title(intent.title_hint) == title
                if not named and not any(j.verdict is CriterionVerdict.SUPPORT for j in topics):
                    continue
            conflicts = [j for j in judgements if j.verdict is CriterionVerdict.CONTRADICT]
            if any(j.kind is CriterionKind.EXCLUSION and j.verdict is CriterionVerdict.CONTRADICT
                   for j in paper.criterion_judgements):
                continue
            if paper.relevance_band is RelevanceBand.EXCLUDED:
                if not conflicts or any(
                    j.kind not in {CriterionKind.VENUE, CriterionKind.YEAR} for j in conflicts
                ):
                    continue
                if not any(j.kind in {CriterionKind.TOPIC, CriterionKind.METHOD, CriterionKind.DATASET}
                           and j.verdict is CriterionVerdict.SUPPORT for j in judgements):
                    continue
                note = "相近主题 · 不符合 " + "、".join(j.value for j in conflicts)
                alternatives.append(paper.model_copy(update={"recommendation_note": note}))
            else:
                missing = [j.value for j in judgements if j.kind is not CriterionKind.EXCLUSION
                           and j.verdict is not CriterionVerdict.SUPPORT]
                note = ("待核实 " + "、".join(dict.fromkeys(missing))) if missing else "相关论文"
                related.append(
                    paper.model_copy(update={"recommendation_note": None if paper.id in priority else note})
                )
                seen.add(title)
        if not selected and not related:
            for paper in alternatives:
                title = normalize_title(paper.title)
                if title not in seen:
                    related.append(paper)
                    seen.add(title)
                if len(related) == 3:
                    break
        return related[:100]

    @staticmethod
    def _missing_lead(papers: Sequence[PaperCandidate]) -> PaperCandidate | None:
        return next((p for p in papers if p.arxiv_id and not p.abstract
                    and any(v.provider == "openalex" and v.provider_rank == 1 for v in p.provenance)), None)

    async def _check_original_abstract(self, execution: SearchExecution) -> SearchExecution:
        # A top index hit may match words in an abstract that is absent from its payload.
        source = next((s for s in self.sources if isinstance(s, ArxivSource)), None)
        if not source:
            return execution
        hit = self._missing_lead(execution.candidates)
        if not hit:
            return execution
        ledger = ApiCallLedger(1)
        abstract = await source.abstract_by_id(hit.arxiv_id, hit.title, ledger=ledger)
        if abstract:
            ref = PaperProvenance(provider="arxiv", provider_work_id=hit.arxiv_id,
                                  source_url=f"https://arxiv.org/abs/{hit.arxiv_id}",
                                  query_id="abstract", provider_rank=1, retrieved_at=datetime.now(UTC))
            hit.abstract = abstract
            hit.evidence_level = EvidenceLevel.ABSTRACT
            hit.provenance = [*hit.provenance, ref]
        return execution.model_copy(update={"api_calls": execution.api_calls + ledger.used})

    async def _run_desktop_workflow(
        self,
        command: CreateSearch,
        intent: ParsedSearchIntent,
        *,
        direct: SearchExecution | None,
        batch: DesktopCitations,
        tasks: asyncio.TaskGroup,
        explicit: bool,
        progress: Callable[[str, str, str, int | None], None] | None,
        on_preview: Callable[[list[PaperCandidate]], None] | None,
    ) -> SearchExecution:
        deep = command.desktop_mode == "deep"
        quantity = requested_paper_count(command.query)
        target = quantity or (1 if intent.task_type is QueryTaskType.KNOWN_PAPER else min(10, command.top_k))

        def check(candidates: Sequence[PaperCandidate]) -> list[PaperCandidate]:
            return self.desktop_reranker.rank(intent, self.pre_ranker.rank(intent, candidates))

        def enough(papers: list[PaperCandidate]) -> bool:
            return len(self._desktop_matches(intent, check(papers))) >= target

        early = None
        early_ids = set()
        preview_sent = False
        stop_retries = asyncio.Event()

        def preview(papers: list[PaperCandidate], *, provisional: bool = False) -> bool:
            nonlocal preview_sent, early, early_ids
            if preview_sent and (not provisional or stop_retries.is_set()):
                return True
            checked = check(papers)
            matches = self._desktop_matches(intent, checked)
            if (deep and provisional and not early and intent.task_type is not QueryTaskType.KNOWN_PAPER
                    and (batch.oa or batch.s2)):
                ready = [p for p in checked if p.id in matches and (identifier(p) or p.openalex_id)][:3]
                if len(ready) == 3:
                    early_ids = {p.id for p in ready}
                    early = tasks.create_task(batch.fetch(ready))
            if provisional:
                single = original_description(intent)
                if not single and len(matches) >= min(command.top_k, max(10, target)):
                    stop_retries.set()
                elif (not deep and not quantity and intent.venues and len(matches) >= 3
                      and any(p.id in matches and p.abstract for p in checked)):
                    # The gap search still runs below if the first batch falls short.
                    stop_retries.set()
                # Keep waiting for evidence when the leading record lacks an abstract.
                elif single and not deep and not quantity and not self._missing_lead(papers):
                    named = named_invention(intent.original_query)
                    cues = set(re.findall(r"[a-z]{4,}", (intent.semantic_query or command.query).lower()))
                    cues -= {"find", "paper", "that", "uses", "using", "from", "with"}
                    for item in checked if named else checked[:3]:
                        if item.id not in matches or not item.abstract or not (item.arxiv_id or item.doi):
                            continue
                        evidence = set(re.findall(r"[a-z]{4,}", f"{item.title} {item.abstract}".lower()))
                        if (
                            _contribution(intent, item)
                            if named
                            else cues
                            and len(cues & evidence) >= 0.5 * len(cues)
                            and any(v.provider in {"openalex", "semantic_scholar"} for v in item.provenance)
                        ):
                            stop_retries.set()
                            break
            if on_preview is None or preview_sent:
                return stop_retries.is_set()
            if provisional and len(matches) < min(3, target):
                return False
            available = [
                item
                for item in checked
                if item.relevance_band is not RelevanceBand.EXCLUDED
                and not _supplement_record(item)
                and (not provisional or item.id in matches)
            ]
            if available:
                on_preview(sorted(available, key=lambda item: item.id not in matches)[:10])
                preview_sent = True
            return preview_sent and (not provisional or stop_retries.is_set())

        self._report(progress, "academic_search", "running", "正在检索学术来源", None)
        execution = direct or await self.controller.run(
            intent,
            SearchBudget(
                max_api_calls=24, max_rounds=4 if deep else 2, max_elapsed_ms=25_000 if deep else 15_000
            ),
            on_first_candidates=preview if on_preview is not None else None,
            on_provisional=lambda papers: preview(papers, provisional=True),
            stop_retries=stop_retries,
            stop_when=enough,
            provider_timeout_seconds=4.5 if deep else 5.5,
            balanced_limit=max(50, min(100, 2 * command.top_k)) if deep and not intent.venues else (
                100 if intent.modalities or intent.venues else min(100, max(25, command.top_k + 5))
            ),
        )
        self._report(
            progress,
            "academic_search",
            "completed",
            f"获得 {len(execution.candidates)} 个候选",
            execution.elapsed_ms,
        )
        if not direct and original_description(intent):
            execution = await self._check_original_abstract(execution)
        checked = check(execution.candidates) if direct is None else []
        matches = self._desktop_matches(intent, checked)
        required = {item.criterion_id for item in intent.verification_criteria if item.required}
        missing = [
            item
            for item in intent.verification_criteria
            if item.criterion_id in required
            and item.kind
            in {CriterionKind.TOPIC, CriterionKind.METHOD, CriterionKind.MODALITY, CriterionKind.DATASET}
        ]
        if direct is None and len(matches) < target and execution.candidates and missing:
            support = {
                item.criterion_id: sum(
                    any(
                        j.criterion_id == item.criterion_id and j.verdict is CriterionVerdict.SUPPORT
                        for j in candidate.criterion_judgements
                    )
                    for candidate in checked[:30]
                )
                for item in missing
            }
            gap = min(
                missing, key=lambda item: (support[item.criterion_id], item.kind is CriterionKind.TOPIC)
            )
            base = intent.semantic_query or (intent.topics[0] if intent.topics else command.query)
            focused = base if gap.value.casefold() in base.casefold() else f"{base} {gap.value}"
            focused = focused[:500]
            if intent.venues and any(
                c.value.casefold() in {"affective computing", "情感计算"} for c in missing
            ):
                focused = "multimodal sentiment analysis"
            searched = {normalize_title(item.query_text or "") for item in execution.rounds}
            if intent.semantic_query:
                searched.add(normalize_title(intent.semantic_query))
            if normalize_title(focused) not in searched:
                self._report(progress, "query_evolver", "running", f"正在补查：{gap.value}", None)
                started = time.monotonic()
                round_, candidates, calls = await self.controller.execute_retrieval_action(
                    ActionSpec(
                        action_id="desktop-gap",
                        proposed_by=AgentRole.QUERY_ROUTER,
                        action_type=ActionType.SEARCH_METHOD
                        if gap.kind is CriterionKind.METHOD
                        else ActionType.SEARCH_DATASET
                        if gap.kind is CriterionKind.DATASET
                        else ActionType.SEARCH_TOPIC,
                        target_criterion_ids=(gap.criterion_id,),
                        query_text=focused,
                        source_names=tuple(
                            s.name
                            for s in self.sources
                            if intent.venues and s.name in {"crossref", "semantic_scholar"}
                        ),
                    ),
                    intent,
                    execution.candidates,
                    BudgetState(
                        max_api_calls=execution.api_calls + 6,
                        max_rounds=len(execution.rounds) + 1,
                        max_elapsed_ms=6_000,
                        used_rounds=len(execution.rounds),
                        used_api_calls=execution.api_calls,
                    ),
                    stop_when=None if deep else enough,
                )
                elapsed = int((time.monotonic() - started) * 1000)
                execution = execution.model_copy(
                    update={
                        "rounds": (*execution.rounds, round_),
                        "candidates": candidates,
                        "api_calls": execution.api_calls + calls,
                        "elapsed_ms": execution.elapsed_ms + elapsed,
                    }
                )
                checked = check(candidates)
                matches = self._desktop_matches(intent, checked)
                self._report(progress, "query_evolver", "completed", f"已补查：{gap.value}", elapsed)
            else:
                self._report(progress, "query_evolver", "completed", "已查过相关条件", 0)
        else:
            self._report(progress, "query_evolver", "completed", "本次无需补充查询", 0)

        if (
            direct is None and (deep or len(matches) < (target if quantity else min(3, target)))
            and any(source.name == "serper" for source in self.sources)
        ):
            self._report(progress, "web_search", "running", "正在补查学术网页", None)
            started = time.monotonic()
            round_, web_candidates, calls = await self.controller.execute_retrieval_action(
                ActionSpec(
                    action_id="desktop-web",
                    proposed_by=AgentRole.QUERY_ROUTER,
                    action_type=ActionType.SEARCH_TOPIC,
                    query_text=(intent.semantic_query or command.query)[:500],
                    source_names=("serper",),
                ),
                intent,
                execution.candidates,
                BudgetState(
                    max_api_calls=execution.api_calls + 2,
                    max_rounds=len(execution.rounds) + 1,
                    max_elapsed_ms=3_000,
                    used_rounds=len(execution.rounds),
                    used_api_calls=execution.api_calls,
                ),
                quick_web=True,
            )
            elapsed = int((time.monotonic() - started) * 1000)
            successful = any(call.status is ProviderCallStatus.COMPLETED for call in round_.calls)
            added = sum(call.new_unique_count for call in round_.calls)
            execution = execution.model_copy(update={
                "rounds": (*execution.rounds, round_), "candidates": web_candidates,
                "api_calls": execution.api_calls + calls, "elapsed_ms": execution.elapsed_ms + elapsed,
            })
            self._report(
                progress, "web_search", "completed" if successful else "failed",
                f"网页补查新增 {added} 篇" if successful else "网页补查暂不可用",
                elapsed,
            )
            checked = check(web_candidates)
            matches = self._desktop_matches(intent, checked)
            if not preview_sent:
                preview(list(web_candidates))
        elif direct is None:
            self._report(progress, "web_search", "completed", "本次未调用网页补查", 0)
        else:
            self._report(progress, "web_search", "completed", "已精确匹配", 0)

        if direct is None and (intent.year_from or intent.year_to or intent.venues) and intent.topics:
            if not matches and not self._desktop_suggestions(intent, checked, set(), set()):
                # An outage is not evidence that the user's filters are too strict.
                calls_to_retry = tuple(dict.fromkeys(
                    call.provider for turn in execution.rounds for call in turn.calls
                    if call.error_code in {"PROVIDER_TIMEOUT", "SOURCE_UNAVAILABLE"}
                )) if not execution.candidates else ()
                message = "正在按原条件重试" if calls_to_retry else "正在查找相近主题"
                self._report(progress, "academic_search", "running", message, None)
                started = time.monotonic()
                retry_intent = intent if calls_to_retry else intent.model_copy(
                    update={"year_from": None, "year_to": None, "venues": ()}
                )
                round_, papers, calls = await self.controller.execute_retrieval_action(
                    ActionSpec(action_id="desktop-retry" if calls_to_retry else "desktop-related",
                               proposed_by=AgentRole.QUERY_ROUTER, source_names=calls_to_retry,
                               action_type=ActionType.SEARCH_TOPIC, query_text=intent.topics[0]),
                    retry_intent, execution.candidates,
                    BudgetState(max_api_calls=execution.api_calls + 4, used_api_calls=execution.api_calls,
                                max_rounds=len(execution.rounds) + 1, used_rounds=len(execution.rounds),
                                max_elapsed_ms=4000),
                )
                elapsed = int((time.monotonic() - started) * 1000)
                execution = execution.model_copy(
                    update={
                        "rounds": (*execution.rounds, round_),
                        "candidates": papers,
                        "api_calls": execution.api_calls + calls,
                        "elapsed_ms": execution.elapsed_ms + elapsed,
                    }
                )
                message = "已按原条件重试" if calls_to_retry else "已核对相近论文与原条件"
                self._report(progress, "academic_search", "completed", message, elapsed)
                checked = check(execution.candidates)
                matches = self._desktop_matches(intent, checked)
        seeds = [p for p in checked if p.id in matches][:3]
        if explicit:
            seeds = sorted(execution.candidates, key=lambda p: (bool(p.openalex_id), p.citation_count or 0),
                           reverse=True)[:1]
        elif deep and not seeds and not required:
            seeds = [p for p in checked if p.relevance_band is RelevanceBand.PARTIAL][:3]
        expand = explicit or ((deep or (quantity and len(matches) < target))
                              and intent.task_type is not QueryTaskType.KNOWN_PAPER)
        if seeds and expand:
            batch.selected = [{"id": str(p.id), "title": p.title, "doi": p.doi, "openalex": p.openalex_id,
                               "arxiv": p.arxiv_id} for p in seeds]
            self._report(progress, "citation_explorer", "running", "正在核对引用关系", None)
            started = time.monotonic()
            if batch.oa or batch.s2 or explicit:
                if early:
                    await early
                remaining = [s for s in seeds if s.id not in early_ids]
                if remaining:
                    await batch.fetch(remaining, timeout=max(0, 4.5 - (time.monotonic() - started)))
                execution = batch.merge(execution, seeds, intent, explicit=explicit)
            else:
                execution = await self.controller.continue_with_expansion(
                    intent, execution, tuple(p.id for p in seeds),
                    SearchBudget(max_api_calls=execution.api_calls + 12, max_rounds=len(execution.rounds) + 1,
                                 max_elapsed_ms=execution.elapsed_ms + 4500),
                )
            total = len(execution.citation_relations)
            resolved = sum(stat.successful_seed_count for stat in execution.citation_expansion_stats)
            states = {r["status"] for r in batch.requests}
            direction = "施引论文" if batch.direction is RelationType.CITED_BY else "参考文献"
            detail = f"{direction} · {total} 条关系，新增 {len(execution.citation_added_candidate_ids)} 篇"
            if resolved < len(seeds):
                reason = "限流" if "429" in states else "超时" if "timeout" in states else "来源未解析"
                detail = (f"{detail} · 部分完成" if resolved else f"{direction}未完成") + f"（{reason}）"
            elif not total:
                detail = f"{direction} · 未发现符合条件的引用记录"
            self._report(progress, "citation_explorer", "completed" if resolved else "failed",
                         detail, int((time.monotonic() - started) * 1000))
        elif deep and direct is None:
            self._report(progress, "citation_explorer", "failed", "缺少可核验的引用起点", 0)
        else:
            self._report(progress, "citation_explorer", "completed", "本次无需扩展引用", 0)
        self._report(progress, "flash_ranker", "running", "正在核对检索条件", None)
        return execution

    async def _run_frozen_competition_workflow(
        self,
        intent: ParsedSearchIntent,
        *,
        progress: Callable[[str, str, str, int | None], None] | None = None,
        on_preview: Callable[[list[PaperCandidate]], None] | None = None,
    ) -> SearchExecution:
        self._report(progress, "academic_search", "running", "正在调用路由选中的学术来源", None)
        academic_started = time.monotonic()

        def preview(candidates: list[PaperCandidate]) -> None:
            if on_preview is not None:
                ranked = self.fusion_ranker.rank(intent, candidates)
                on_preview([item.candidate for item in ranked[:10]])

        initial = await self.controller.run(
            intent,
            SearchBudget(
                max_api_calls=60,
                max_rounds=8,
                max_elapsed_ms=180_000,
                max_model_tokens=40_000,
            ),
            use_query_evolution=False,
            on_first_candidates=preview if on_preview is not None else None,
        )
        self._report(
            progress,
            "academic_search",
            "completed",
            f"首轮召回 {len(initial.candidates)} 个候选",
            int((time.monotonic() - academic_started) * 1000),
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
            local_search_available=any(source.name == "local_index" for source in self.sources),
            deep_search_available=getattr(self.controller, "query_evolver", None)
            is not None,
            model_selector_available=self.model_selector is not None,
            supervisor_available=(
                self.supervisor is not None
                and self.model_selector is not None
                and getattr(self.controller, "query_evolver", None) is not None
            ),
        )

    async def _search_local(
        self, command: CreateSearch, progress: Callable[[str, str, str, int | None], None] | None,
    ) -> SearchRead:
        source = next((item for item in self.sources if item.name == "local_index"), None)
        if source is None:
            raise SearchCapabilityUnavailable("LOCAL_INDEX_UNAVAILABLE")
        started = time.monotonic()
        self._report(progress, "local_index", "running", "正在检索本地论文索引", None)
        intent = await self.planner.plan(command)
        try:
            papers = await source.search(
                LiteratureQuery(
                    command.query,
                    year_from=intent.year_from,
                    year_to=intent.year_to,
                    published_before=command.published_before,
                    limit=command.top_k,
                )
            )
        except LiteratureSourceError as error:
            raise SearchCapabilityUnavailable(error.code) from error
        pool = CandidatePool()
        for rank, paper in enumerate(papers, 1):
            pool.add(paper, query_id="q0", rank=rank)
        candidates = pool.items()
        elapsed = int((time.monotonic() - started) * 1000)
        self._report(progress, "local_index", "completed", f"本地索引返回 {len(candidates)} 篇", elapsed)
        return self.repository.save(
            SearchRead(
                id=uuid4(),
                query=command.query,
                top_k=command.top_k,
                requested_count=requested_paper_count(command.query),
                status=SearchStatus.COMPLETED,
                intent=intent,
                provider_summary={"local_index": {"status": "completed", "count": len(candidates)}},
                execution_trace={"desktop_search": {"profile": "local"}},
                metrics=SearchMetrics(
                    mode=SearchMode.FAST,
                    api_calls=0,
                    model_tokens=0,
                    retrieval_elapsed_ms=elapsed,
                    total_elapsed_ms=elapsed,
                    result_count=len(candidates),
                    source_count=1,
                    partial_failure_count=0,
                ),
                created_at=datetime.now(UTC),
            ),
            candidates,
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
        return SearchResults(
            search_id=search_id,
            items=self.repository.results(search_id),
            additional_items=self.repository.additional_results(search),
        )
