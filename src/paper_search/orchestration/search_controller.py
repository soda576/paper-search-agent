import asyncio
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from uuid import UUID

from paper_search.agents.crawler import (
    CrawlerAction,
    CrawlerDecision,
    CrawlerGoal,
    CrawlerQueryType,
)
from paper_search.citations.expander import CitationExpander
from paper_search.citations.models import RelationType
from paper_search.literature.candidate_pool import CandidatePool, normalize_title
from paper_search.literature.identity import is_published_after_cutoff
from paper_search.literature.sources import (
    LiteratureQuery,
    LiteratureSource,
    LiteratureSourceError,
    SourcePaper,
)
from paper_search.models import PaperCandidate
from paper_search.orchestration.budget import ApiCallLedger, BudgetExhausted
from paper_search.orchestration.models import (
    ActionSpec,
    ActionType,
    BudgetState,
    ProviderCall,
    ProviderCallStatus,
    SearchBudget,
    SearchExecution,
    SearchRound,
    StopReason,
)
from paper_search.orchestration.source_router import RouteSelection, SourceRouter
from paper_search.planning.models import (
    GeneratedQuery,
    ParsedSearchIntent,
    QueryLanguage,
    QueryPurpose,
    QueryTaskType,
)
from paper_search.planning.query_evolver import QueryEvolver
from paper_search.planning.query_generator import citation_seed_query
from paper_search.planning.source_query_adapter import adapt_query_text
from paper_search.planning.task_router import original_description


@dataclass(frozen=True)
class _ProviderOutcome:
    call: ProviderCall
    papers: list[SourcePaper]


class SearchController:
    def __init__(
        self,
        providers: Mapping[str, LiteratureSource],
        router: SourceRouter,
        *,
        query_evolver: QueryEvolver | None = None,
        citation_expander: CitationExpander | None = None,
        monotonic=time.monotonic,
        provider_timeout_seconds: float = 12.0,
        supplemental_provider_timeout_seconds: float = 30.0,
    ) -> None:
        self.providers = providers
        self.router = router
        self.query_evolver = query_evolver
        self.citation_expander = citation_expander
        self.monotonic = monotonic
        self.provider_timeout_seconds = provider_timeout_seconds
        self.supplemental_provider_timeout_seconds = (
            supplemental_provider_timeout_seconds
        )

    async def run(
        self,
        intent: ParsedSearchIntent,
        budget: SearchBudget,
        *,
        use_query_evolution: bool = False,
        on_first_candidates: Callable[[list[PaperCandidate]], None] | None = None,
        on_provisional: Callable[[list[PaperCandidate]], bool] | None = None,
        stop_when: Callable[[list[PaperCandidate]], bool] | None = None,
        stop_retries: asyncio.Event | None = None,
        provider_timeout_seconds: float | None = None,
        balanced_limit: int | None = None,
    ) -> SearchExecution:
        ledger = ApiCallLedger(budget.max_api_calls, stop_retries=stop_retries)
        started = self.monotonic()
        loop = asyncio.get_running_loop()
        deadline_seconds = budget.max_elapsed_ms / 1000
        deadline = loop.time() + deadline_seconds
        pool = CandidatePool()
        rounds: list[SearchRound] = []
        crawler_traces = []
        crawler_history = []
        citation_relations = []
        citation_added_candidate_ids = []
        citation_failures = []
        citation_expansion_stats = []
        queries = self._initial_queries(intent, budget)
        selection = self.router.select(intent)
        if use_query_evolution:
            selection = self._quality_first_selection(selection)

        try:
            async with asyncio.timeout_at(deadline):
                for round_number, generated_query in enumerate(queries, start=1):
                    search_round = await self._run_round(
                        round_number,
                        generated_query,
                        intent,
                        selection,
                        ledger,
                        pool,
                        loop,
                        deadline,
                        on_provisional=on_provisional if round_number == 1 else None,
                        balanced_limit=balanced_limit,
                        provider_timeout_seconds=provider_timeout_seconds,
                    )
                    ledger.stop_retries = None
                    rounds.append(search_round)
                    if on_first_candidates is not None and search_round.unique_candidate_count:
                        on_first_candidates(pool.items())
                        on_first_candidates = None
                    if stop_when is not None and stop_when(pool.items()):
                        break
                    if self._must_stop(
                        rounds,
                        queries,
                        ledger,
                        loop,
                        deadline,
                        stop_on_low_gain=not use_query_evolution,
                    ):
                        break
                if (
                    use_query_evolution
                    and "serper" in self.providers
                    and self._needs_evolution(intent, pool.items())
                ):
                    for generated_query in self._serper_queries(intent):
                        if (
                            len(rounds) >= budget.max_rounds
                            or ledger.used >= ledger.max_calls
                            or loop.time() >= deadline
                        ):
                            break
                        rounds.append(
                            await self._run_round(
                                len(rounds) + 1,
                                generated_query,
                                intent,
                                RouteSelection(
                                    providers=("serper",),
                                    reasons={
                                        "serper": (
                                            "conditional scholarly web fallback"
                                        )
                                    },
                                ),
                                ledger,
                                pool,
                                loop,
                                deadline,
                                provider_timeout_seconds=(
                                    self.supplemental_provider_timeout_seconds
                                ),
                            )
                        )
                while (
                    use_query_evolution
                    and self.query_evolver is not None
                    and self._needs_evolution(intent, pool.items())
                    and len(rounds) < budget.max_rounds
                    and len(crawler_history) < 6
                    and self._can_evolve(rounds, ledger, loop, deadline)
                    and sum(trace.total_tokens for trace in crawler_traces)
                    < budget.max_model_tokens
                ):
                    evolution = await self.query_evolver.evolve(
                        intent,
                        pool.items()[:20],
                        crawler_history,
                    )
                    crawler_traces.append(evolution.trace)
                    crawler_history.append(evolution.decision)
                    if evolution.decision.action is CrawlerAction.EXPAND:
                        if self.citation_expander is not None:
                            by_id = {
                                candidate.id: candidate
                                for candidate in pool.items()
                            }
                            expansion = await self.citation_expander.expand(
                                [
                                    by_id[seed_id]
                                    for seed_id in evolution.decision.seed_ids
                                    if seed_id in by_id
                                ],
                                pool.items(),
                                ledger=ledger,
                                relation_type=self._citation_relation_type(intent),
                                published_before=intent.published_before,
                            )
                            pool = CandidatePool(list(expansion.candidates))
                            citation_relations.extend(expansion.relations)
                            citation_added_candidate_ids.extend(
                                expansion.added_candidate_ids
                            )
                            citation_failures.extend(expansion.failures)
                            citation_expansion_stats.append(expansion.stats)
                        break
                    if not evolution.queries:
                        break
                    supplemental_rounds = await self._run_supplemental_rounds(
                        len(rounds) + 1,
                        evolution.queries[0],
                        intent,
                        ledger,
                        pool,
                        loop,
                        deadline,
                        max_rounds=budget.max_rounds,
                        provider_timeout_seconds=self.supplemental_provider_timeout_seconds,
                    )
                    rounds.extend(supplemental_rounds)
        except TimeoutError:
            stop_reason = StopReason.DEADLINE_EXCEEDED
        else:
            if crawler_history and not evolution.queries:
                stop_reason = StopReason.CRAWLER_STOP
            else:
                stop_reason = self._stop_reason(
                    rounds,
                    queries,
                    ledger,
                    loop,
                    deadline,
                    limited_by_max_rounds=(
                        len(intent.generated_queries) > len(queries)
                        or (
                            use_query_evolution
                            and self.query_evolver is not None
                            and len(rounds) >= budget.max_rounds
                        )
                    ),
                    allow_marginal_stop=not use_query_evolution,
                )

        if rounds:
            rounds[-1] = rounds[-1].model_copy(update={"stop_reason": stop_reason})

        return SearchExecution(
            candidates=tuple(pool.items()),
            rounds=tuple(rounds),
            api_calls=ledger.used,
            elapsed_ms=int((self.monotonic() - started) * 1000),
            stop_reason=stop_reason,
            crawler_traces=tuple(crawler_traces),
            citation_relations=tuple(citation_relations),
            citation_added_candidate_ids=tuple(citation_added_candidate_ids),
            citation_failures=tuple(citation_failures),
            citation_expansion_stats=tuple(citation_expansion_stats),
        )

    async def execute_retrieval_action(
        self,
        action: ActionSpec,
        intent: ParsedSearchIntent,
        candidates: tuple[PaperCandidate, ...],
        budget_state: BudgetState,
        *,
        quick_web: bool = False,
        source_queries: dict[str, str] | None = None,
        stop_when: Callable[[list[PaperCandidate]], bool] | None = None,
    ) -> tuple[SearchRound, tuple[PaperCandidate, ...], int]:
        purpose = {
            ActionType.SEARCH_METHOD: QueryPurpose.METHOD,
            ActionType.SEARCH_DATASET: QueryPurpose.DATASET,
            ActionType.SEARCH_APPLICATION: QueryPurpose.APPLICATION,
            ActionType.SEARCH_EXCLUSION: QueryPurpose.LIMITATION,
        }.get(action.action_type, QueryPurpose.TOPIC)
        if not action.action_type.name.startswith("SEARCH_") or not action.query_text:
            raise ValueError("retrieval executor requires a SEARCH action with query")
        query = GeneratedQuery(
            query_id=(
                f"q{int(action.action_signature.value[:12], 16)}"
            ),
            text=action.query_text,
            language=(
                intent.generated_queries[0].language
                if intent.generated_queries
                else QueryLanguage.EN
            ),
            purpose=purpose,
        )
        if action.source_names:
            selection = RouteSelection(
                providers=action.source_names,
                reasons={
                    provider: "explicit ActionSpec source"
                    for provider in action.source_names
                },
            )
        else:
            selection = self.router.select_supplemental(intent, query)
        ledger = ApiCallLedger(
            budget_state.max_api_calls,
            used=budget_state.used_api_calls,
        )
        initial_api_calls = ledger.used
        pool = CandidatePool(list(candidates))
        loop = asyncio.get_running_loop()
        remaining_seconds = max(
            0.001,
            (budget_state.max_elapsed_ms - budget_state.elapsed_ms) / 1000,
        )
        round_ = await self._run_round(
            budget_state.used_rounds + 1,
            query,
            intent,
            selection,
            ledger,
            pool,
            loop,
            loop.time() + remaining_seconds,
            quick_web=quick_web,
            source_queries=source_queries,
            on_provisional=stop_when,
        )
        return (
            round_,
            tuple(pool.items()),
            ledger.used - initial_api_calls,
        )

    async def continue_with_crawler(
        self,
        intent: ParsedSearchIntent,
        initial: SearchExecution,
        budget: SearchBudget,
        *,
        goal: CrawlerGoal | None = None,
        max_query_evolution_steps: int = 6,
        allow_citation_expansion: bool = True,
    ) -> SearchExecution:
        if self.query_evolver is None:
            return initial.model_copy(deep=True)
        ledger = ApiCallLedger(budget.max_api_calls, used=initial.api_calls)
        started = self.monotonic()
        loop = asyncio.get_running_loop()
        remaining_elapsed_ms = budget.max_elapsed_ms - initial.elapsed_ms
        if remaining_elapsed_ms <= 0:
            return initial.model_copy(
                update={"stop_reason": StopReason.DEADLINE_EXCEEDED},
                deep=True,
            )
        deadline = loop.time() + remaining_elapsed_ms / 1000
        pool = CandidatePool(list(initial.candidates))
        rounds = list(initial.rounds)
        crawler_traces = list(initial.crawler_traces)
        crawler_history = [
            CrawlerDecision(
                action=trace.action,
                query=trace.query,
                query_type=(
                    CrawlerQueryType.TITLE
                    if trace.query
                    and normalize_title(trace.query)
                    in {
                        normalize_title(query.text)
                        for query in intent.generated_queries
                        if query.purpose is QueryPurpose.TITLE
                    }
                    else (
                        CrawlerQueryType.TOPIC
                        if trace.query
                        else None
                    )
                ),
                seed_ids=trace.seed_ids,
                reason=trace.reason,
            )
            for trace in initial.crawler_traces
        ]
        citation_relations = list(initial.citation_relations)
        citation_added_candidate_ids = list(initial.citation_added_candidate_ids)
        citation_failures = list(initial.citation_failures)
        citation_expansion_stats = list(initial.citation_expansion_stats)
        stop_reason = initial.stop_reason
        crawler_decision_limit = min(
            12,
            len(crawler_history) + max_query_evolution_steps,
        )

        explicit_seed = self._citation_seed_candidate(intent, pool.items())
        if (
            allow_citation_expansion
            and self.citation_expander is not None
            and explicit_seed is not None
        ):
            try:
                async with asyncio.timeout_at(deadline):
                    expansion = await self.citation_expander.expand(
                        [explicit_seed],
                        pool.items(),
                        ledger=ledger,
                        relation_type=RelationType.CITED_BY,
                        published_before=intent.published_before,
                    )
            except TimeoutError:
                stop_reason = StopReason.DEADLINE_EXCEEDED
            else:
                pool = CandidatePool(list(expansion.candidates))
                citation_relations.extend(expansion.relations)
                citation_added_candidate_ids.extend(expansion.added_candidate_ids)
                citation_failures.extend(expansion.failures)
                citation_expansion_stats.append(expansion.stats)
                stop_reason = StopReason.COMPLETE
            if rounds:
                rounds = [
                    round_.model_copy(update={"stop_reason": None})
                    for round_ in rounds
                ]
                rounds[-1] = rounds[-1].model_copy(
                    update={"stop_reason": stop_reason}
                )
            return SearchExecution(
                candidates=tuple(pool.items()),
                rounds=tuple(rounds),
                api_calls=ledger.used,
                elapsed_ms=initial.elapsed_ms
                + int((self.monotonic() - started) * 1000),
                stop_reason=stop_reason,
                crawler_traces=tuple(crawler_traces),
                citation_relations=tuple(citation_relations),
                citation_added_candidate_ids=tuple(
                    citation_added_candidate_ids
                ),
                citation_failures=tuple(citation_failures),
                citation_expansion_stats=tuple(citation_expansion_stats),
            )

        try:
            async with asyncio.timeout_at(deadline):
                while (
                    len(rounds) < budget.max_rounds
                    and self._needs_evolution(intent, pool.items())
                    and len(crawler_history) < crawler_decision_limit
                    and self._can_evolve(rounds, ledger, loop, deadline)
                    and sum(trace.total_tokens for trace in crawler_traces)
                    < budget.max_model_tokens
                ):
                    evolution = await self.query_evolver.evolve(
                        intent,
                        pool.items()[:20],
                        crawler_history,
                        goal=goal,
                    )
                    crawler_traces.append(evolution.trace)
                    crawler_history.append(evolution.decision)
                    if evolution.decision.action is CrawlerAction.EXPAND:
                        if (
                            allow_citation_expansion
                            and self.citation_expander is not None
                        ):
                            by_id = {
                                candidate.id: candidate
                                for candidate in pool.items()
                            }
                            expansion = await self.citation_expander.expand(
                                [
                                    by_id[seed_id]
                                    for seed_id in evolution.decision.seed_ids
                                    if seed_id in by_id
                                ],
                                pool.items(),
                                ledger=ledger,
                                relation_type=self._citation_relation_type(intent),
                                published_before=intent.published_before,
                            )
                            pool = CandidatePool(list(expansion.candidates))
                            citation_relations.extend(expansion.relations)
                            citation_added_candidate_ids.extend(
                                expansion.added_candidate_ids
                            )
                            citation_failures.extend(expansion.failures)
                            citation_expansion_stats.append(expansion.stats)
                        stop_reason = StopReason.COMPLETE
                        break
                    if not evolution.queries:
                        stop_reason = StopReason.CRAWLER_STOP
                        break
                    rounds.extend(
                        await self._run_supplemental_rounds(
                            len(rounds) + 1,
                            evolution.queries[0],
                            intent,
                            ledger,
                            pool,
                            loop,
                            deadline,
                            max_rounds=budget.max_rounds,
                            provider_timeout_seconds=self.supplemental_provider_timeout_seconds,
                        )
                    )
                else:
                    stop_reason = self._stop_reason(
                        rounds,
                        intent.generated_queries[: min(2, budget.max_rounds)],
                        ledger,
                        loop,
                        deadline,
                        limited_by_max_rounds=len(rounds) >= budget.max_rounds,
                    )
        except TimeoutError:
            stop_reason = StopReason.DEADLINE_EXCEEDED

        if rounds:
            rounds = [
                round_.model_copy(update={"stop_reason": None})
                for round_ in rounds
            ]
            rounds[-1] = rounds[-1].model_copy(update={"stop_reason": stop_reason})
        return SearchExecution(
            candidates=tuple(pool.items()),
            rounds=tuple(rounds),
            api_calls=ledger.used,
            elapsed_ms=initial.elapsed_ms
            + int((self.monotonic() - started) * 1000),
            stop_reason=stop_reason,
            crawler_traces=tuple(crawler_traces),
            citation_relations=tuple(citation_relations),
            citation_added_candidate_ids=tuple(citation_added_candidate_ids),
            citation_failures=tuple(citation_failures),
            citation_expansion_stats=tuple(citation_expansion_stats),
        )

    async def continue_with_expansion(
        self,
        intent: ParsedSearchIntent,
        initial: SearchExecution,
        seed_ids: tuple[UUID, ...],
        budget: SearchBudget,
        *,
        relation_type: RelationType | None = None,
    ) -> SearchExecution:
        if self.citation_expander is None:
            return initial.model_copy(deep=True)
        by_id = {candidate.id: candidate for candidate in initial.candidates}
        seeds = [by_id[seed_id] for seed_id in seed_ids if seed_id in by_id]
        if not seeds or initial.api_calls >= budget.max_api_calls:
            return initial.model_copy(deep=True)
        remaining_elapsed_ms = budget.max_elapsed_ms - initial.elapsed_ms
        if remaining_elapsed_ms <= 0:
            return initial.model_copy(deep=True)
        ledger = ApiCallLedger(budget.max_api_calls, used=initial.api_calls)
        started = self.monotonic()
        try:
            async with asyncio.timeout(remaining_elapsed_ms / 1000):
                expansion = await self.citation_expander.expand(
                    seeds,
                    list(initial.candidates),
                    ledger=ledger,
                    relation_type=(
                        relation_type
                        if relation_type is not None
                        else self._citation_relation_type(intent)
                    ),
                    published_before=intent.published_before,
                )
        except TimeoutError:
            return initial.model_copy(
                update={"stop_reason": StopReason.DEADLINE_EXCEEDED},
                deep=True,
            )
        rounds = [
            search_round.model_copy(update={"stop_reason": None})
            for search_round in initial.rounds
        ]
        if rounds:
            rounds[-1] = rounds[-1].model_copy(
                update={"stop_reason": StopReason.COMPLETE}
            )
        return SearchExecution(
            candidates=expansion.candidates,
            rounds=tuple(rounds),
            api_calls=ledger.used,
            elapsed_ms=initial.elapsed_ms
            + int((self.monotonic() - started) * 1000),
            stop_reason=StopReason.COMPLETE,
            crawler_traces=initial.crawler_traces,
            citation_relations=(
                *initial.citation_relations,
                *expansion.relations,
            ),
            citation_added_candidate_ids=(
                *initial.citation_added_candidate_ids,
                *expansion.added_candidate_ids,
            ),
            citation_failures=(
                *initial.citation_failures,
                *expansion.failures,
            ),
            citation_expansion_stats=(
                *initial.citation_expansion_stats,
                expansion.stats,
            ),
        )

    @staticmethod
    def _initial_queries(
        intent: ParsedSearchIntent,
        budget: SearchBudget,
    ) -> tuple[GeneratedQuery, ...]:
        limit = min(12, budget.max_rounds)
        primary, *supplemental = intent.generated_queries
        if limit == 1:
            return (primary,)
        if intent.task_type is QueryTaskType.KNOWN_PAPER:
            preferred = [
                query
                for query in supplemental
                if (
                    intent.semantic_query
                    and query.text == intent.semantic_query
                )
                or query.purpose is QueryPurpose.TITLE
                or query.text == intent.title_hint
            ]
            fallback = [query for query in supplemental if query not in preferred]
            return tuple((*preferred, primary, *fallback)[:limit])
        else:
            preferred = [
                query for query in supplemental if query.purpose is not QueryPurpose.TITLE
            ]
        fallback = [query for query in supplemental if query not in preferred]
        return tuple((primary, *preferred, *fallback)[:limit])

    @staticmethod
    def _serper_queries(
        intent: ParsedSearchIntent,
    ) -> tuple[GeneratedQuery, ...]:
        purpose_priority = {
            QueryPurpose.TRANSLATION: 0,
            QueryPurpose.TOPIC: 1,
            QueryPurpose.METHOD: 2,
            QueryPurpose.DATASET: 3,
            QueryPurpose.APPLICATION: 4,
            QueryPurpose.LIMITATION: 5,
            QueryPurpose.TITLE: 6,
            QueryPurpose.PRIMARY: 7,
            QueryPurpose.CITATION_SEED: 8,
        }
        ranked = sorted(
            enumerate(intent.generated_queries),
            key=lambda item: (
                item[1].language is not QueryLanguage.EN,
                purpose_priority[item[1].purpose],
                item[0],
            ),
        )
        selected: list[GeneratedQuery] = []
        seen: set[str] = set()
        for _, query in ranked:
            normalized = " ".join(query.text.casefold().split())
            if normalized in seen:
                continue
            seen.add(normalized)
            selected.append(query)
            if len(selected) == 8:
                break
        return tuple(selected)

    def _quality_first_selection(
        self,
        fallback: RouteSelection,
    ) -> RouteSelection:
        ordered_names = (
            "local_bm25",
            "openalex",
            "semantic_scholar",
            "crossref",
            "arxiv",
            "pubmed",
        )
        providers = tuple(
            name for name in ordered_names if name in self.providers
        )
        if not providers:
            return fallback
        return RouteSelection(
            providers=providers,
            reasons={
                provider: "quality-first full scholarly coverage"
                for provider in providers
            },
        )

    @staticmethod
    def _needs_evolution(
        intent: ParsedSearchIntent,
        candidates: list[PaperCandidate],
    ) -> bool:
        title_queries = {
            normalize_title(query.text)
            for query in intent.generated_queries
            if query.purpose is QueryPurpose.TITLE
        }
        if not title_queries:
            return True
        candidate_titles = {
            normalize_title(candidate.title)
            for candidate in candidates[:20]
        }
        return title_queries.isdisjoint(candidate_titles)

    @staticmethod
    def _can_evolve(
        rounds: list[SearchRound],
        ledger: ApiCallLedger,
        loop: asyncio.AbstractEventLoop,
        deadline: float,
    ) -> bool:
        if not rounds or ledger.used >= ledger.max_calls or loop.time() >= deadline:
            return False
        if all(
            call.status in {ProviderCallStatus.FAILED, ProviderCallStatus.TIMEOUT}
            for search_round in rounds
            for call in search_round.calls
        ):
            return False
        return True

    async def _run_round(
        self,
        round_number: int,
        generated_query: GeneratedQuery,
        intent: ParsedSearchIntent,
        selection: RouteSelection,
        ledger: ApiCallLedger,
        pool: CandidatePool,
        loop: asyncio.AbstractEventLoop,
        deadline: float,
        *,
        provider_timeout_seconds: float | None = None,
        on_provisional: Callable[[list[PaperCandidate]], bool] | None = None,
        quick_web: bool = False,
        source_queries: dict[str, str] | None = None,
        balanced_limit: int | None = None,
    ) -> SearchRound:
        is_citation_seed = (
            generated_query.purpose is QueryPurpose.CITATION_SEED
        )
        single_year = bool(
            balanced_limit and intent.year_from and intent.year_from == intent.year_to
            and not is_citation_seed and original_description(intent)
        )
        query = LiteratureQuery(
            query=generated_query.text,
            year_from=None if is_citation_seed else intent.year_from,
            year_to=None if is_citation_seed else intent.year_to,
            published_before=(
                None if is_citation_seed else intent.published_before
            ),
            publication_types=(
                () if is_citation_seed else intent.publication_types
            ),
            authors=() if is_citation_seed else intent.authors,
            venues=() if is_citation_seed else intent.venues,
            limit=8 if quick_web else (balanced_limit or 100),
            original_work=bool(single_year and intent.semantic_query),
            include_preprints=bool(single_year and not intent.venues and not intent.publication_types
                                    and not intent.published_before and not re.search(
                                        r"发表|出版|刊登|期刊|收录|published|journal|proceedings",
                                        intent.original_query, re.I)),
            quick_web=quick_web,
            title_match=generated_query.purpose
            in {QueryPurpose.TITLE, QueryPurpose.CITATION_SEED},
        )
        preview_pool = CandidatePool(list(pool.items())) if on_provisional is not None else None
        # Only shorten outstanding calls after verified results are available.
        pending: set[asyncio.Timeout] = set()
        soft_deadline = loop.time() + 2.35
        finish_at: float | None = None

        async def call_provider(provider_name: str, provider_query: LiteratureQuery) -> _ProviderOutcome:
            nonlocal on_provisional, finish_at
            started = self.monotonic()
            timer = asyncio.timeout_at(finish_at)
            pending.add(timer)
            try:
                async with timer:
                    outcome = await self._call_provider(
                        round_number, generated_query.query_id, provider_name, provider_query,
                        ledger, loop, deadline, provider_timeout_seconds=provider_timeout_seconds,
                    )
            except TimeoutError:
                return self._outcome(round_number, generated_query.query_id, provider_name,
                                     ProviderCallStatus.TIMEOUT, started, query_text=provider_query.query,
                                     error_code="PROVIDER_TIMEOUT")
            finally:
                pending.discard(timer)
            if on_provisional is not None and preview_pool is not None and outcome.papers:
                for rank, item in enumerate(outcome.papers, start=1):
                    if not is_published_after_cutoff(item.year, provider_query.published_before):
                        preview_pool.add(item, query_id=generated_query.query_id, rank=rank)
                ready = on_provisional(preview_pool.items())
                if ready:
                    on_provisional = None
                if (ready and not balanced_limit) or (
                    balanced_limit and ledger.stop_retries and ledger.stop_retries.is_set()
                ):
                    finish_at = (soft_deadline if original_description(intent) and provider_name != "openalex"
                                 else min(soft_deadline, loop.time() + 0.2))
                    for other in pending:
                        if not other.expired():
                            other.reschedule(finish_at)
            return outcome

        tasks = []
        for provider_name in selection.providers:
            provider_query = replace(
                query,
                limit=24 if source_queries and provider_name != "serper" else query.limit,
                query=(source_queries or {}).get(provider_name) or adapt_query_text(
                    provider_name,
                    generated_query,
                    intent,
                ),
            )
            tasks.append(
                asyncio.create_task(
                    call_provider(provider_name, provider_query)
                )
            )
        try:
            outcomes = await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            if loop.time() < deadline:
                raise
            outcomes = await asyncio.gather(*tasks)
        calls: list[ProviderCall] = []

        for outcome in outcomes:
            count_before_provider = len(pool.items())
            for paper_rank, source_paper in enumerate(outcome.papers, start=1):
                if is_published_after_cutoff(
                    source_paper.year,
                    query.published_before,
                ):
                    continue
                pool.add(source_paper, query_id=generated_query.query_id, rank=paper_rank)
            calls.append(
                outcome.call.model_copy(
                    update={"new_unique_count": len(pool.items()) - count_before_provider}
                )
            )

        return SearchRound(
            round_number=round_number,
            query_ids=(generated_query.query_id,),
            providers=selection.providers,
            route_reasons=dict(selection.reasons),
            calls=tuple(calls),
            unique_candidate_count=len(pool.items()),
            query_text=generated_query.text,
            query_purpose=generated_query.purpose,
        )

    async def _run_supplemental_rounds(
        self,
        round_number: int,
        generated_query: GeneratedQuery,
        intent: ParsedSearchIntent,
        ledger: ApiCallLedger,
        pool: CandidatePool,
        loop: asyncio.AbstractEventLoop,
        deadline: float,
        *,
        max_rounds: int,
        provider_timeout_seconds: float,
    ) -> list[SearchRound]:
        primary = await self._run_round(
            round_number,
            generated_query,
            intent,
            self.router.select_supplemental(intent, generated_query),
            ledger,
            pool,
            loop,
            deadline,
            provider_timeout_seconds=provider_timeout_seconds,
        )
        rounds = [primary]
        fallback_selector = getattr(self.router, "select_title_fallback", None)
        if (
            generated_query.purpose
            not in {QueryPurpose.TITLE, QueryPurpose.CITATION_SEED}
            or any(call.new_unique_count > 0 for call in primary.calls)
            or round_number >= max_rounds
            or ledger.used >= ledger.max_calls
            or loop.time() >= deadline
            or fallback_selector is None
        ):
            return rounds
        rounds.append(
            await self._run_round(
                round_number + 1,
                generated_query.model_copy(
                    update={"purpose": QueryPurpose.TOPIC}
                ),
                intent,
                fallback_selector(),
                ledger,
                pool,
                loop,
                deadline,
                provider_timeout_seconds=provider_timeout_seconds,
            )
        )
        return rounds

    async def _call_provider(
        self,
        round_number: int,
        query_id: str,
        provider_name: str,
        query: LiteratureQuery,
        ledger: ApiCallLedger,
        loop: asyncio.AbstractEventLoop,
        deadline: float,
        *,
        provider_timeout_seconds: float | None = None,
    ) -> _ProviderOutcome:
        started = self.monotonic()
        source = self.providers.get(provider_name)
        if source is None:
            return self._outcome(
                round_number,
                query_id,
                provider_name,
                ProviderCallStatus.FAILED,
                started,
                query_text=query.query,
                error_code="PROVIDER_NOT_CONFIGURED",
            )
        try:
            provider_deadline = min(
                deadline,
                loop.time()
                + (
                    provider_timeout_seconds
                    if provider_timeout_seconds is not None
                    else self.provider_timeout_seconds
                ),
            )
            async with asyncio.timeout_at(provider_deadline):
                papers = await source.search(query, ledger=ledger)
        except BudgetExhausted:
            return self._outcome(
                round_number,
                query_id,
                provider_name,
                ProviderCallStatus.BUDGET_EXHAUSTED,
                started,
                query_text=query.query,
                error_code="API_BUDGET_EXHAUSTED",
            )
        except LiteratureSourceError as error:
            status = (
                ProviderCallStatus.BUDGET_EXHAUSTED
                if error.code == "API_BUDGET_EXHAUSTED"
                else ProviderCallStatus.FAILED
            )
            return self._outcome(
                round_number,
                query_id,
                provider_name,
                status,
                started,
                query_text=query.query,
                error_code=error.code,
            )
        except TimeoutError:
            return self._outcome(
                round_number,
                query_id,
                provider_name,
                ProviderCallStatus.TIMEOUT,
                started,
                query_text=query.query,
                error_code="PROVIDER_TIMEOUT",
            )
        except asyncio.CancelledError:
            if loop.time() < deadline:
                raise
            return self._outcome(
                round_number,
                query_id,
                provider_name,
                ProviderCallStatus.TIMEOUT,
                started,
                query_text=query.query,
                error_code="PROVIDER_TIMEOUT",
            )
        except Exception:
            return self._outcome(
                round_number,
                query_id,
                provider_name,
                ProviderCallStatus.FAILED,
                started,
                query_text=query.query,
                error_code="PROVIDER_UNAVAILABLE",
            )
        return self._outcome(
            round_number,
            query_id,
            provider_name,
            ProviderCallStatus.COMPLETED,
            started,
            query_text=query.query,
            papers=papers,
        )

    def _outcome(
        self,
        round_number: int,
        query_id: str,
        provider_name: str,
        status: ProviderCallStatus,
        started: float,
        *,
        query_text: str | None = None,
        papers: list[SourcePaper] | None = None,
        error_code: str | None = None,
    ) -> _ProviderOutcome:
        source_papers = papers or []
        return _ProviderOutcome(
            call=ProviderCall(
                round_number=round_number,
                query_id=query_id,
                provider=provider_name,
                status=status,
                query_text=query_text,
                candidate_count=len(source_papers),
                elapsed_ms=int((self.monotonic() - started) * 1000),
                error_code=error_code,
            ),
            papers=source_papers,
        )

    @staticmethod
    def _citation_relation_type(intent: ParsedSearchIntent) -> RelationType:
        if re.search(
            r"\b(?:papers?|articles?|studies)\s+(?:that\s+)?cit(?:e|ing)\b|"
            r"(?:引用了|引用过).{0,40}(?:论文|研究)",
            intent.original_query,
            flags=re.IGNORECASE,
        ):
            return RelationType.CITED_BY
        return RelationType.REFERENCES

    @staticmethod
    def _citation_seed_candidate(
        intent: ParsedSearchIntent,
        candidates: list[PaperCandidate],
    ) -> PaperCandidate | None:
        seed_query = citation_seed_query(intent.original_query)
        if seed_query is None:
            return None
        expected_tokens = set(normalize_title(seed_query).split())
        if not expected_tokens:
            return None
        scored = [
            (
                len(
                    expected_tokens
                    & set(normalize_title(candidate.title).split())
                )
                / len(expected_tokens),
                candidate,
            )
            for candidate in candidates
        ]
        if not scored:
            return None
        score, selected = max(
            scored,
            key=lambda item: (item[0], -len(item[1].title)),
        )
        return selected if score >= 0.6 else None

    @staticmethod
    def _must_stop(
        rounds: list[SearchRound],
        queries: tuple[GeneratedQuery, ...],
        ledger: ApiCallLedger,
        loop: asyncio.AbstractEventLoop,
        deadline: float,
        *,
        stop_on_low_gain: bool = True,
    ) -> bool:
        latest_round = rounds[-1]
        latest_gain = sum(call.new_unique_count for call in latest_round.calls)
        return (
            (latest_round.query_ids == ("q0",) and len(queries) == 1)
            or ledger.used >= ledger.max_calls
            or loop.time() >= deadline
            or (
                stop_on_low_gain
                and latest_round.unique_candidate_count >= 30
                and latest_gain < 3
            )
        )

    @staticmethod
    def _stop_reason(
        rounds: list[SearchRound],
        queries: tuple[GeneratedQuery, ...],
        ledger: ApiCallLedger,
        loop: asyncio.AbstractEventLoop,
        deadline: float,
        *,
        limited_by_max_rounds: bool,
        allow_marginal_stop: bool = True,
    ) -> StopReason:
        if loop.time() >= deadline:
            return StopReason.DEADLINE_EXCEEDED
        if ledger.used >= ledger.max_calls:
            return StopReason.BUDGET_EXHAUSTED
        if rounds and all(
            call.status in {ProviderCallStatus.FAILED, ProviderCallStatus.TIMEOUT}
            for search_round in rounds
            for call in search_round.calls
        ):
            return StopReason.ALL_PROVIDERS_FAILED
        if rounds:
            latest_round = rounds[-1]
            latest_gain = sum(call.new_unique_count for call in latest_round.calls)
            if (
                allow_marginal_stop
                and latest_round.unique_candidate_count >= 30
                and latest_gain < 3
            ):
                return StopReason.MARGINAL_GAIN_LOW
        if limited_by_max_rounds and len(rounds) == len(queries):
            return StopReason.MAX_ROUNDS
        if len(queries) == 1:
            return StopReason.NO_SUPPLEMENTAL_QUERIES
        return StopReason.COMPLETE
