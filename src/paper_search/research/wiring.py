"""Assemble the research services and register job handlers.

Keeps construction in one place so `bootstrap.py` and the tests build the same
object graph. Nothing here reaches outside the project package.
"""

from pathlib import Path
from uuid import UUID

from paper_search.config import Settings
from paper_search.research.catalog import ResearchCatalog
from paper_search.research.chunking import PARSER_VERSION
from paper_search.research.comparison import ComparisonService
from paper_search.research.controller import ResearchController, build_initial_state
from paper_search.research.dialog import DialogAgent
from paper_search.research.documents import DocumentService
from paper_search.research.index import PersistentIndex
from paper_search.research.jobs import JobService
from paper_search.research.models import (
    ComparisonField,
    DocumentScope,
    JobKind,
    MessageRead,
    ResearchBudget,
    ResearchCapabilities,
)
from paper_search.research.open_papers import OpenPapers
from paper_search.research.planner import ResearchPlanner
from paper_search.research.providers import (
    ProviderUnavailable,
    build_embedding_provider,
    build_research_model,
    embedding_dimension_for,
)
from paper_search.research.qa import QAService
from paper_search.research.reports import ReportService
from paper_search.research.repository import ResearchRepository
from paper_search.research.tools import ResearchTools

DEFAULT_RESEARCH_BUDGET = ResearchBudget()


def build_research_services(
    settings: Settings,
    repository: ResearchRepository,
    *,
    storage_dir: Path | None = None,
    searches=None,
    library=None,
    transport=None,
    model_transport=None,
    embedding_provider=None,
    research_model=None,
) -> dict:
    """Build every research service, plus a capabilities reporter.

    When a provider cannot be built the service is still created with `None`, and
    capabilities report the reason. FTS5 provides lexical retrieval when no
    embedding configuration is available.
    """
    storage_dir = storage_dir or (settings.data_dir / "research-documents")
    repository.migrate()

    if embedding_provider is None:
        try:
            embedding_provider = build_embedding_provider(
                settings.research_embedding_base_url,
                settings.research_embedding_model,
                settings.research_embedding_api_key,
                embedding_dimension_for(
                    settings.research_embedding_base_url,
                    settings.research_embedding_model,
                    settings.research_embedding_dimension,
                ),
                transport=transport,
            )
        except ProviderUnavailable:
            embedding_provider = None
    if research_model is None:
        try:
            research_model = build_research_model(
                settings.selector_base_url,
                settings.selector_model,
                settings.selector_api_key,
                transport=model_transport,
            )
        except ProviderUnavailable:
            research_model = None

    index = PersistentIndex(
        repository,
        embedding_provider,
        parser_version=PARSER_VERSION,
    )
    documents = DocumentService(repository, storage_dir)
    catalog = ResearchCatalog(repository, searches, library)
    qa = QAService(repository, index, research_model)
    comparison = ComparisonService(repository, index, research_model)
    planner = ResearchPlanner(index, research_model, repository)
    reports = ReportService(repository, research_model)
    jobs = JobService(repository, default_budget=DEFAULT_RESEARCH_BUDGET)

    tools = ResearchTools(
        repository,
        documents,
        index,
        qa,
        comparison,
        reports,
        search_adapter=_make_search_adapter(settings, searches, repository),
        citation_adapter=_make_citation_adapter(settings, searches, repository),
    )
    controller = ResearchController(repository, tools, research_model)
    books = OpenPapers(documents, transport=transport)
    dialog = DialogAgent(books, research_model)

    async def read_open_pdf(ctx, job):
        paper = repository.paper(UUID(repository.job_input(job.id)["paper_id"]))
        if paper is None:
            raise ValueError("PAPER_NOT_FOUND")
        return await books.read(paper, ctx), None

    jobs.register(JobKind.DIALOG, dialog.run)
    jobs.register(JobKind.IMPORT, read_open_pdf)

    fts5 = ResearchRepository.fts5_available()

    def capabilities() -> ResearchCapabilities:
        # Report what is actually usable, which includes an explicitly injected
        # provider (tests and demos) and not only the stored configuration.
        embedding_ready = embedding_provider is not None or bool(
            settings.research_embedding_base_url and settings.research_embedding_model
        )
        chat_ready = research_model is not None or bool(
            settings.selector_base_url and settings.selector_model
        )
        reasons = []
        if not embedding_ready:
            reasons.append("未配置向量模型，全文语义检索不可用")
        if not chat_ready:
            reasons.append("未配置问答模型，无法生成带引用的回答")
        if not fts5:
            reasons.append("当前 SQLite 不支持 FTS5，关键词检索不可用")
        return ResearchCapabilities(
            text_rag_available=chat_ready and fts5,
            embedding_configured=embedding_ready,
            chat_configured=chat_ready,
            fts5_available=fts5,
            vision_available=False,
            unavailable_reasons=reasons,
        )

    _register_handlers(
        jobs=jobs,
        repository=repository,
        documents=documents,
        index=index,
        qa=qa,
        comparison=comparison,
        planner=planner,
        controller=controller,
    )

    return {
        "repository": repository,
        "catalog": catalog,
        "documents": documents,
        "index": index,
        "jobs": jobs,
        "qa": qa,
        "comparison": comparison,
        "planner": planner,
        "reports": reports,
        "tools": tools,
        "controller": controller,
        "dialog": dialog,
        "capabilities": capabilities,
        "storage_dir": storage_dir,
        "research_model": research_model,
        "embedding_provider": embedding_provider,
    }


def _register_handlers(
    *,
    jobs: JobService,
    repository: ResearchRepository,
    documents: DocumentService,
    index: PersistentIndex,
    qa: QAService,
    comparison: ComparisonService,
    planner: ResearchPlanner,
    controller: ResearchController,
) -> None:
    """Bind each job kind to the code that performs it."""

    async def run_ingest(ctx, job):
        payload = repository.job_input(job.id) or {}
        from uuid import UUID

        document_id = UUID(payload["document_id"])
        document = await documents.ingest(document_id, ctx, index)
        return document, None

    async def run_qa(ctx, job):
        from uuid import UUID

        payload = repository.job_input(job.id) or {}
        scope = [DocumentScope.model_validate(item) for item in payload.get("scope", [])]
        answer = await qa.answer_with_correction(
            payload["question"], scope, ctx, correct_partial=True,
        )
        # Only validated answers are stored; nothing unverified is persisted.
        repository.save_answer(job.id, answer)
        conversation_id = payload.get("conversation_id")
        if conversation_id:
            # The user message was already written when the question was accepted;
            # the handler only appends the validated assistant reply.
            repository.append_message(
                MessageRead(
                    conversation_id=UUID(conversation_id),
                    role="assistant",
                    answer=answer,
                )
            )
        return answer, None if answer.status == "ANSWERED" else "PARTIAL_EVIDENCE"

    async def run_compare(ctx, job):
        from uuid import UUID

        payload = repository.job_input(job.id) or {}
        scope = [DocumentScope.model_validate(item) for item in payload.get("scope", [])]
        fields = [ComparisonField(value) for value in payload.get("fields", [])]
        topic_id = UUID(payload["topic_id"]) if payload.get("topic_id") else None
        result = await comparison.compare(scope, fields, ctx, topic_id=topic_id)
        repository.save_comparison(result)
        return result, None if result.cells else "NO_COMPARISON_CELLS"

    async def run_plan(ctx, job):
        from uuid import UUID

        payload = repository.job_input(job.id) or {}
        topic = repository.topic(UUID(payload["topic_id"]))
        if topic is None:
            raise LookupError("topic not found")
        scope = repository.active_scope(
            [document.id for document in _ready_documents(repository, topic)]
        )
        plan = await planner.plan(
            payload.get("goal", topic.goal),
            scope,
            ctx,
            topic_id=topic.id,
            paper_ids=list(topic.paper_ids),
        )
        current = repository.topic(topic.id)
        if current.plan_revision != payload.get("revision", topic.plan_revision):
            from paper_search.research.planner import PlanConflict
            raise PlanConflict(current.plan_revision)
        current.goal = payload.get("goal", current.goal)
        plan.revision = current.plan_revision + 1
        planner.save(current, plan)
        return plan, None

    async def run_research(ctx, job):
        from uuid import UUID

        payload = repository.job_input(job.id) or {}
        topic = repository.topic(UUID(payload["topic_id"]))
        if topic is None:
            raise LookupError("topic not found")
        document_ids = []
        for paper_id in topic.paper_ids:
            for document in repository.documents_for_paper(paper_id):
                document_ids.append(document.id)
        scope = repository.active_scope(document_ids)
        state = build_initial_state(topic, job.id, scope, document_ids)
        budget_override = payload.get("budget")
        if budget_override:
            state.budget = ResearchBudget.model_validate(budget_override)
        repository.save_state(state)
        run, stop_reason = await controller.run(job.id, ctx, state)
        return run, stop_reason

    jobs.register(JobKind.INGEST, run_ingest)
    jobs.register(JobKind.QA, run_qa)
    jobs.register(JobKind.COMPARE, run_compare)
    jobs.register(JobKind.PLAN, run_plan)
    jobs.register(JobKind.RESEARCH, run_research)


def _ready_documents(repository: ResearchRepository, topic):
    for paper_id in topic.paper_ids:
        for document in repository.documents_for_paper(paper_id):
            if document.active_index_id is not None:
                yield document


def _make_search_adapter(settings: Settings, searches, repository):
    """Wrap the project's existing SearchController as a research tool.

    Reuses the existing controller rather than adding a second set of academic
    source clients.
    """
    if searches is None:
        return None

    from datetime import date

    from pydantic import ValidationError

    from paper_search.models import CreateSearch
    from paper_search.orchestration.models import SearchBudget
    from paper_search.planning.planner import QueryPlanner
    from paper_search.ranking.evidence_reranker import EvidenceReranker
    from paper_search.ranking.pre_ranker import PreRanker
    from paper_search.research.budget import BudgetExhausted
    from paper_search.research.providers import ProviderFailed, charge_sources_to_ledger
    from paper_search.verification.models import RelevanceBand
    from paper_search.verification.verifier import DeterministicVerifier

    # Research planning already spent its model budget. Parse tool arguments locally.
    planner = QueryPlanner(reference_year=date.today().year)
    ranker = EvidenceReranker(DeterministicVerifier(expand_modalities=True))

    async def search(query: str, *, limit: int, ctx):
        ctx.require_time()
        try:
            command = CreateSearch(query=query, desktop_mode="balanced", top_k=limit)
        except ValidationError as error:
            raise ProviderFailed("INVALID_SEARCH_QUERY") from error
        intent = await planner.plan(command)
        # The controller reports a provider failure rather than propagating the
        # budget error, so the remaining HTTP capacity is checked here too. A
        # request that cannot be paid for is refused before it is attempted.
        if ctx.ledger.remaining_http() <= 0:
            raise BudgetExhausted("HTTP")
        budget = SearchBudget(
            max_api_calls=max(1, min(8, ctx.ledger.remaining_http())),
            max_rounds=1,
            max_elapsed_ms=max(1000, ctx.ledger.remaining_ms()),
            max_model_tokens=0,
        )
        # The sources own their transport and retry internally, so the counter
        # has to sit at the send site for every attempt to be charged.
        providers = getattr(searches.controller, "providers", {}) or {}
        with charge_sources_to_ledger(providers.values(), ctx):
            execution = await searches.controller.run(
                intent, budget, use_query_evolution=False
            )
        # Business-level source calls; raw HTTP is counted by the transport.
        ctx.ledger.usage.api_calls += execution.api_calls
        ranked = ranker.rank(intent, PreRanker().rank(intent, execution.candidates))
        return [p for p in ranked if p.relevance_band is not RelevanceBand.EXCLUDED][
            : min(limit, command.top_k)
        ]

    return search


def _make_citation_adapter(settings: Settings, searches, repository):
    """Wrap the project's existing CitationExpander as a research tool.

    The expander lives on `SearchService.controller.citation_expander` (see
    `literature/search_service.py`), and its real signature is
    `expand(seeds, candidates, *, ledger=..., relation_type=..., published_before=...)`.
    Both facts matter: reading the attribute off the service returns None, and the
    module `citations.expansion` does not exist.
    """
    if searches is None:
        return None
    controller = getattr(searches, "controller", None)
    expander = getattr(controller, "citation_expander", None)
    if expander is None:
        return None

    async def expand(candidate, *, ctx):
        from paper_search.citations.models import RelationType
        from paper_search.research.budget import BudgetExhausted
        from paper_search.research.providers import charge_sources_to_ledger

        ctx.require_time()
        # No coarse reservation here: it counted a single unit while the
        # provider retried up to three times. Charging at the send site counts
        # each attempt and refuses an over-budget one before it leaves.
        sources = _citation_sources(expander)
        try:
            with charge_sources_to_ledger(sources, ctx):
                try:
                    result = await expander.expand(
                        [candidate],
                        [],
                        relation_type=RelationType.REFERENCES,
                    )
                except TypeError:
                    # Tolerate a narrower expander that only accepts the seeds.
                    result = await expander.expand([candidate])
        except BudgetExhausted as error:
            # Out of HTTP budget: the retry that would have exceeded it was
            # refused before being sent. Reported as an empty expansion with the
            # real reason attached, so "stopped on budget" is distinguishable
            # from "the source had nothing to offer".
            _note_expansion_blocked(ctx, error)
            return []
        api_calls = int(getattr(result, "api_calls", 0) or 0)
        if api_calls:
            # Business-level source calls stay separate from raw HTTP requests.
            ctx.ledger.usage.api_calls += api_calls
        return list(getattr(result, "candidates", []) or ())

    return expand


def _note_expansion_blocked(ctx, error) -> None:
    """Record that citation expansion stopped on budget, not on empty results."""
    note = getattr(ctx, "note_blocked", None)
    if callable(note):
        note(f"引用扩展因预算耗尽中止（{error.kind}）：已发生的请求按实际次数计入账本。")


def _citation_sources(expander):
    """The underlying source objects a citation expander sends through."""
    providers = getattr(expander, "providers", {}) or {}
    found = []
    for provider in providers.values():
        source = getattr(provider, "source", None)
        if source is not None:
            found.append(source)
        elif hasattr(provider, "transport"):
            found.append(provider)
    return found


__all__ = [
    "DEFAULT_RESEARCH_BUDGET",
    "build_research_services",
]
