"""Scope-constrained research tools.

Each tool is a thin adapter over existing project capability or over a research
service. The project already owns academic search, query planning, identity
resolution and citation expansion, so those tools call the existing controllers
instead of re-implementing sources.

Every tool shares the job's `JobContext`, so budget, deadline and cancellation
apply uniformly.
"""

import asyncio
from typing import Any
from uuid import UUID

from paper_search.research.budget import BudgetExhausted, JobCancelled, JobContext, ReservationKind
from paper_search.research.comparison import ComparisonService
from paper_search.research.completion import requires_completion_review, review_completion
from paper_search.research.documents import DocumentService
from paper_search.research.evidence import validate_citation
from paper_search.research.index import PersistentIndex
from paper_search.research.models import (
    MAX_TOPIC_PAPERS,
    DocumentScope,
    EventKind,
    ResearchAction,
    ResearchDecision,
    ResearchState,
    RetrievalResult,
    RetrievalStatus,
    RetrievedPassage,
    ToolOutcome,
)
from paper_search.research.providers import ProviderFailed
from paper_search.research.qa import QAService
from paper_search.research.repository import ResearchRepository

MAX_TASK_PASSAGES = 16


# A comparison observation is shown to the model on the next turn, so it is
# bounded: enough cells to decide with, and nothing unbounded.
MAX_COMPARISON_CELLS_IN_OBSERVATION = 12
MAX_CLAIM_TEXT = 160


def build_comparison_observation(comparison, state: ResearchState) -> dict:
    """Summarise a saved comparison so the next decision can use it.

    Only content that already passed citation validation appears here: the
    comparison is saved before this runs, so what the model reads is what was
    verified. Each entry carries the paper it belongs to, the field, the status,
    the claim text and the citation identity, plus a per-paper coverage map so
    the controller can tell "this question is answered" from "this paper had
    nothing to say".
    """
    titles = dict(getattr(state, "paper_titles", {}) or {})
    cells: list[dict] = []
    for cell in comparison.cells:
        paper_id = str(cell.paper_id)
        cells.append(
            {
                "field": cell.field.value,
                "paper_id": paper_id,
                "paper_title": titles.get(paper_id, paper_id[:8]),
                "status": cell.status.value,
                "value": cell.value,
                "claims": [claim.text for claim in cell.claims],
                "citations": [
                    citation.model_dump(mode="json", exclude={"id"})
                    for citation in cell.citations
                ],
            }
        )

    # Per-paper coverage: which fields produced a supported value.
    coverage: dict[str, dict] = {}
    for cell in comparison.cells:
        paper_id = str(cell.paper_id)
        entry = coverage.setdefault(
            paper_id,
            {
                "paper_id": paper_id,
                "paper_title": titles.get(paper_id, paper_id[:8]),
                "supported_fields": [],
                "unresolved_fields": [],
            },
        )
        if cell.status.value == "SUPPORTED":
            entry["supported_fields"].append(cell.field.value)
        else:
            entry["unresolved_fields"].append(
                f"{cell.field.value}:{cell.status.value}"
            )

    supported_lines = [
        f"{item['paper_title']} / {item['field']}: {item['value'] or ''}".strip()
        for item in cells
        if item["status"] == "SUPPORTED" and (item["value"] or item["claims"])
    ]
    settings = {
        str(paper_id): setting.model_dump(mode="json")
        for paper_id, setting in (comparison.experiment_settings or {}).items()
    }
    return {
        "comparison_id": str(comparison.id),
        "cell_count": len(comparison.cells),
        "supported_count": sum(
            1 for cell in comparison.cells if cell.status.value == "SUPPORTED"
        ),
        "cells": cells,
        "coverage": list(coverage.values()),
        "supported_summary": supported_lines[:MAX_COMPARISON_CELLS_IN_OBSERVATION],
        "comparability_notes": list(comparison.comparability_notes)[:4],
        "experiment_settings": settings,
        "completion": comparison.completion,
    }


def refresh_paper_state(repository: ResearchRepository, state: ResearchState) -> None:
    searchable = set()
    for item in state.scope:
        document = repository.document(item.document_id)
        index = repository.index(item.index_id)
        if (document and document.status == "READY" and index
                and index.status == "READY" and index.document_id == document.id):
            searchable.add(document.paper_id)
    for paper_id in set(state.selected_paper_ids + state.candidate_paper_ids):
        paper = repository.paper(paper_id)
        state.paper_titles[str(paper_id)] = paper.candidate.title if paper else "(unknown paper)"
        state.paper_fulltext[str(paper_id)] = paper_id in searchable


def action_signature(action: ResearchAction, args: dict) -> str:
    """Stable identity of an action, used to detect repeated no-progress steps."""
    parts = [str(action)]
    for key in sorted(args):
        parts.append(f"{key}={args[key]}")
    return "|".join(parts)


class ToolArgumentError(ValueError):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ResearchTools:
    """Dispatches one typed decision to one bounded tool call."""

    def __init__(
        self,
        repository: ResearchRepository,
        documents: DocumentService,
        index: PersistentIndex,
        qa: QAService,
        comparison: ComparisonService,
        reports,
        *,
        search_adapter=None,
        citation_adapter=None,
    ) -> None:
        self.repository = repository
        self.documents = documents
        self.index = index
        self.qa = qa
        self.comparison = comparison
        self.reports = reports
        # Adapters onto the project's existing SearchController / CitationExpander.
        self.search_adapter = search_adapter
        self.citation_adapter = citation_adapter

    async def execute(
        self, decision: ResearchDecision, state: ResearchState, ctx: JobContext
    ) -> ToolOutcome:
        handler = {
            ResearchAction.SEARCH_PAPERS: self._search_papers,
            ResearchAction.EXPAND_REFERENCES: self._expand_references,
            ResearchAction.IMPORT_DOCUMENT: self._import_document,
            ResearchAction.RETRIEVE_PASSAGES: self._retrieve_passages,
            ResearchAction.ANSWER_QUESTION: self._answer_question,
            ResearchAction.COMPARE_PAPERS: self._compare_papers,
            ResearchAction.SAVE_NOTE: self._save_note,
            ResearchAction.WRITE_REPORT: self._write_report,
        }.get(decision.action)
        if handler is None:
            return ToolOutcome(
                status="FAILED",
                message=f"不支持的动作：{decision.action}",
                usage=ctx.ledger.snapshot(),
            )
        ctx.check_cancelled()
        if (
            decision.action
            in {
                ResearchAction.SEARCH_PAPERS,
                ResearchAction.EXPAND_REFERENCES,
                ResearchAction.IMPORT_DOCUMENT,
            }
            and any(task.selected and task.report_section for task in state.plan.tasks)
            and (
                decision.action is not ResearchAction.IMPORT_DOCUMENT
                or decision.args.get("paper_id")
                not in {str(paper_id) for paper_id in state.selected_paper_ids}
            )
        ):
            return ToolOutcome(
                status="SKIPPED", message="本次研究仅使用已选论文", usage=ctx.ledger.snapshot()
            )
        # Refresh the per-paper title / full-text map so the decision prompt can
        # name candidates and judge availability per paper rather than globally.
        self._refresh_paper_state(state)
        if decision.action is ResearchAction.WRITE_REPORT:
            # The report draws on the allowance held at the start of the run, so
            # it is still possible after the action budget is spent.
            self._require_report_allowance(ctx)
            outcome = await handler(decision, state, ctx)
            # Charge only what actually happened. A report rendered purely from
            # stored claims makes no model call and no HTTP request, so it must
            # not add model_calls or http_requests. Any model call the report did
            # make is billed by the provider itself.
            ctx.ledger.spend_held(
                input_tokens=0,
                output_tokens=0,
                estimated=False,
                actions=1,
                model_calls=0,
                http_requests=0,
            )
            outcome.usage = ctx.ledger.usage.model_copy(deep=True)
            signature = action_signature(decision.action, decision.args)
            if signature not in state.previous_action_signatures:
                state.previous_action_signatures.append(signature)
            return outcome
        # Every other tool call costs one action. The reservation is released again
        # when the handler refuses to start, so a rejected action is not billed twice.
        reservation = ctx.ledger.reserve(ReservationKind.ACTION)
        try:
            ctx.require_time()
        except BudgetExhausted:
            ctx.ledger.release(reservation)
            raise
        try:
            outcome = await handler(decision, state, ctx)
        finally:
            ctx.ledger.settle(reservation)
        signature = action_signature(decision.action, decision.args)
        if signature not in state.previous_action_signatures:
            state.previous_action_signatures.append(signature)
        return outcome

    # ------------------------------------------------------------------
    # tools
    def _task(self, decision: ResearchDecision, state: ResearchState):
        task_id = decision.task_id or decision.args.get("task_id")
        if task_id is None:
            return None
        task = next((t for t in state.plan.tasks if str(t.id) == str(task_id) and t.selected), None)
        if task is None:
            raise ToolArgumentError("task_id 不属于本次选择的研究问题")
        return task

    def _remember_passages(self, state: ResearchState, task, chunk_ids: list[str]) -> None:
        if task:
            previous = state.task_passage_ids.get(str(task.id), [])
            groups = list(state.task_requirement_passage_ids.get(str(task.id), {}).values())
            protected = [g[i] for i in range(2) for g in groups if len(g) > i]
            saved = list(dict.fromkeys([*protected, *chunk_ids, *previous]))[:MAX_TASK_PASSAGES]
            state.task_passage_ids[str(task.id)] = saved

    def _cached_retrieval(self, state: ResearchState, task) -> RetrievalResult | None:
        if task is None:
            return None
        allowed = {(s.document_id, s.index_id) for s in state.scope}
        active = set(self.repository.ready_index_ids(state.scope))
        passages = []
        for chunk_id in state.task_passage_ids.get(str(task.id), []):
            chunk = self.repository.chunk(chunk_id)
            owner = self.repository.index_owner(chunk.index_id) if chunk else None
            if chunk and owner and (owner[0], chunk.index_id) in allowed and chunk.index_id in active:
                passages.append(RetrievedPassage(
                    chunk=chunk, paper_id=owner[1], document_id=owner[0], fusion_score=0,
                    requirement_ids=[r for r,ids in
                                     state.task_requirement_passage_ids.get(str(task.id), {}).items()
                                     if chunk_id in ids],
                ))
        return RetrievalResult(query=task.question, scope=state.scope, passages=passages,
                               status=RetrievalStatus.EVIDENCE_FOUND) if passages else None

    def _missing_requirements(self, state, task, scope):
        allowed = {(item.document_id, item.index_id) for item in scope}
        active = set(self.repository.ready_index_ids(scope))
        groups = state.task_requirement_passage_ids.get(str(task.id), {})
        missing = []
        for requirement in task.answer_requirements:
            valid = False
            for chunk_id in groups.get(requirement.id, []):
                chunk = self.repository.chunk(chunk_id)
                owner = self.repository.index_owner(chunk.index_id) if chunk else None
                if (chunk and owner and (owner[0], chunk.index_id) in allowed
                        and chunk.index_id in active
                        and (not requirement.paper_ids or owner[1] in requirement.paper_ids)):
                    valid = True
                    break
            if not valid:
                missing.append(requirement)
        return missing

    async def _requirement_retrieval(
        self, state, task, query, scope, ctx, requested=None, *, missing_only=False,
    ):
        requirements = {r.id: r for r in task.answer_requirements} if task else {}
        if requested is not None and (not isinstance(requested, list) or len(requested) > 3
                                     or any(r not in requirements for r in requested)):
            raise ToolArgumentError("requirement_ids 必须选择本题最多三个要求")
        if missing_only:
            chosen = self._missing_requirements(state, task, scope)[:3]
        elif requested:
            chosen = [requirements[r] for r in dict.fromkeys(requested)]
        else:
            chosen = list(requirements.values())[:3]
        collected = []
        # Explicit Agent intent wins. Automatic fill has no new query and uses
        # each missing requirement's initial retrieval hint instead.
        queries = [(r.id, query or r.search_query or r.description, r.paper_ids) for r in chosen]
        if not requirements and not missing_only:
            queries = [(None, query, [])]
        retrieved = {}
        for requirement_id, subquery, paper_ids in queries:
            own_scope = [s for s in scope if not paper_ids or
                         ((owner := self.repository.index_owner(s.index_id)) and owner[1] in paper_ids)]
            key = (subquery, frozenset((item.document_id, item.index_id) for item in own_scope))
            reused = key in retrieved
            if not reused:
                retrieved[key] = await self.index.retrieve(subquery, own_scope, ctx)
            result = retrieved[key]
            collected.extend(p.model_copy(update={"requirement_ids": [requirement_id]})
                             if requirement_id else p for p in result.passages)
            if task and requirement_id:
                state.task_requirement_passage_ids.setdefault(str(task.id), {})[requirement_id] = [
                    p.chunk.id for p in result.passages]
            self._remember_passages(state, task, [p.chunk.id for p in result.passages])
            self.repository.append_event(state.job_id, EventKind.TOOL_COMPLETED, {
                "action":"RETRIEVAL_TRACE", "task_id":str(task.id) if task else None,
                "requirement_id":requirement_id, "query":subquery, "reused_result":reused,
                "scope":[s.model_dump(mode="json") for s in own_scope],
                "status":result.status.value, "error_code":result.error_code,
                "candidates":result.candidates, "selected_chunk_ids":[p.chunk.id for p in result.passages],
                "cached_chunk_ids":state.task_passage_ids.get(str(task.id), []) if task else [],
            })
            self.repository.save_state(state)
            if result.status is RetrievalStatus.PROVIDER_FAILED:
                raise ProviderFailed(result.error_code or "RETRIEVAL_FAILED")
        cached = self._cached_retrieval(state, task)
        if cached:
            allowed = {(s.document_id, s.index_id) for s in scope}
            cached = cached.model_copy(update={"scope":scope, "passages":[p for p in cached.passages
                if (p.document_id, p.chunk.index_id) in allowed]})
        return cached or RetrievalResult(query=query or task.question,scope=scope,passages=collected,
                         status=RetrievalStatus.EVIDENCE_FOUND if collected else RetrievalStatus.NO_HITS)

    # ------------------------------------------------------------------
    async def _search_papers(
        self, decision: ResearchDecision, state: ResearchState, ctx: JobContext
    ) -> ToolOutcome:
        query = _require_str(decision.args, "query")
        limit = _optional_int(decision.args, "limit", default=8, low=1, high=20)
        if self.search_adapter is None:
            return ToolOutcome(
                status="FAILED", message="检索服务不可用", usage=ctx.ledger.snapshot()
            )
        try:
            candidates = await self.search_adapter(query, limit=limit, ctx=ctx)
        except ProviderFailed as error:
            return ToolOutcome(
                status="FAILED", message=error.code, usage=ctx.ledger.snapshot()
            )
        registered = []
        for candidate in candidates:
            paper = self.repository.paper_by_candidate(candidate.id)
            if paper is None:
                from paper_search.research.catalog import trusted_aliases

                paper = self.repository.register_paper(candidate, trusted_aliases(candidate))
            if paper.id not in state.candidate_paper_ids:
                state.candidate_paper_ids.append(paper.id)
            registered.append(
                {
                    "paper_id": str(paper.id),
                    "title": paper.candidate.title,
                    "year": paper.candidate.year,
                }
            )
        if not registered:
            return ToolOutcome(
                status="NO_EVIDENCE",
                message="检索没有返回新论文",
                missing_evidence=[f"「{query}」没有检索到候选论文"],
                usage=ctx.ledger.snapshot(),
            )
        return ToolOutcome(
            status="OK", data={"papers": registered}, usage=ctx.ledger.snapshot()
        )

    async def _expand_references(
        self, decision: ResearchDecision, state: ResearchState, ctx: JobContext
    ) -> ToolOutcome:
        paper_id = _require_uuid(decision.args, "paper_id")
        if self.citation_adapter is None:
            # Capability is absent, which is different from "looked and found none".
            return ToolOutcome(
                status="FAILED",
                message="引用扩展不可用",
                error_code="CITATION_EXPANSION_UNAVAILABLE",
                usage=ctx.ledger.snapshot(),
            )
        paper = self.repository.paper(paper_id)
        if paper is None:
            return ToolOutcome(
                status="FAILED",
                message="论文未注册",
                error_code="PAPER_NOT_FOUND",
                usage=ctx.ledger.snapshot(),
            )
        try:
            candidates = await self.citation_adapter(paper.candidate, ctx=ctx)
        except ProviderFailed as error:
            return ToolOutcome(
                status="FAILED",
                message=error.code,
                error_code=error.code,
                usage=ctx.ledger.snapshot(),
            )
        added = []
        for candidate in candidates:
            from paper_search.research.catalog import trusted_aliases

            linked = self.repository.register_paper(candidate, trusted_aliases(candidate))
            if linked.id not in state.candidate_paper_ids:
                state.candidate_paper_ids.append(linked.id)
                added.append({"paper_id": str(linked.id), "title": linked.candidate.title})
        return ToolOutcome(
            status="OK" if added else "NO_EVIDENCE",
            data={"added": added},
            missing_evidence=[] if added else [f"「{paper.candidate.title}」没有新增参考文献"],
            usage=ctx.ledger.snapshot(),
        )

    async def _import_document(
        self, decision: ResearchDecision, state: ResearchState, ctx: JobContext
    ) -> ToolOutcome:
        """Import a document for a paper that is already selected or a candidate."""
        paper_id = _require_uuid(decision.args, "paper_id")
        allowed = set(state.selected_paper_ids) | set(state.candidate_paper_ids)
        if paper_id not in allowed:
            # Scope limit enforced in code, not by the model.
            return ToolOutcome(
                status="FAILED",
                message="只能为本专题已选择或本次检索到的论文导入全文",
                usage=ctx.ledger.snapshot(),
            )
        paper = self.repository.paper(paper_id)
        if paper is None:
            return ToolOutcome(
                status="FAILED", message="论文未注册", usage=ctx.ledger.snapshot()
            )
        source_url = decision.args.get("source_url")
        if not source_url:
            return ToolOutcome(
                status="WAITING_DOCUMENT",
                message="需要人工上传该论文的 PDF",
                missing_evidence=[f"「{paper.candidate.title}」缺少全文 PDF"],
                usage=ctx.ledger.snapshot(),
            )
        if paper_id not in state.selected_paper_ids:
            if len(state.selected_paper_ids) >= MAX_TOPIC_PAPERS:
                return ToolOutcome(
                    status="SKIPPED",
                    message=f"研究范围最多 {MAX_TOPIC_PAPERS} 篇论文",
                    usage=ctx.ledger.snapshot(),
                )
            state.selected_paper_ids.append(paper_id)
        return ToolOutcome(
            status="WAITING_DOCUMENT",
            message="本版本不支持自动下载 PDF，请手动上传",
            missing_evidence=[f"「{paper.candidate.title}」缺少全文 PDF"],
            usage=ctx.ledger.snapshot(),
        )

    async def _retrieve_passages(
        self, decision: ResearchDecision, state: ResearchState, ctx: JobContext
    ) -> ToolOutcome:
        query = _require_str(decision.args, "query")
        scope = state.scope
        if "paper_id" in decision.args:
            paper_id = _require_uuid(decision.args, "paper_id")
            scope = [item for item in state.scope
                     if (owner := self.repository.index_owner(item.index_id)) and owner[1] == paper_id]
            if not scope:
                raise ToolArgumentError("paper_id 不在本次锁定的可检索全文范围内")
        task = self._task(decision, state)
        result = await self._requirement_retrieval(state, task, query, scope, ctx,
                                                   decision.args.get("requirement_ids"))
        passages = [
            {
                "paper_id": str(item.paper_id),
                "paper_title": state.paper_titles.get(str(item.paper_id), ""),
                "chunk_id": str(item.chunk.id),
                "requirement_ids": item.requirement_ids,
                "document_id": str(item.document_id),
                "page": item.chunk.page,
                "text": item.chunk.text[:1200],
            }
            for item in result.passages
        ]
        if not passages:
            return ToolOutcome(
                status="NO_EVIDENCE",
                message="没有检索到相关段落",
                missing_evidence=[f"「{query}」在当前全文范围内没有命中"],
                usage=ctx.ledger.snapshot(),
            )
        return ToolOutcome(
            status="OK", data={"passages": passages}, usage=ctx.ledger.snapshot()
        )

    async def _answer_question(
        self, decision: ResearchDecision, state: ResearchState, ctx: JobContext
    ) -> ToolOutcome:
        task = self._task(decision, state)
        question = task.question if task else _require_str(decision.args, "question")
        prior = next((a for a in reversed(self.repository.answers_for_job(state.job_id))
                      if task and a.question_id == task.id), None)
        if prior and state.task_answer_attempts.get(str(task.id), 0) >= 2:
            return ToolOutcome(status="SKIPPED", error_code="TASK_ANSWER_LIMIT",
                               message="该题的一次补答额度已用尽")
        gaps = state.task_missing_evidence.get(str(task.id), []) if task else []
        retrieval = self._cached_retrieval(state, task)
        if task and task.answer_requirements and self._missing_requirements(state, task, state.scope):
            retrieval = await self._requirement_retrieval(
                state, task, None, state.scope, ctx, missing_only=True,
            )
        elif retrieval is None and task and task.report_section and task.retrieval_hint:
            retrieval = await self.index.retrieve(task.retrieval_hint, state.scope, ctx)
        answer = await self.qa.answer_with_correction(
            question, state.scope, ctx, retrieval=retrieval,
            question_id=task.id if task else None, phase="correction" if prior else "initial",
            missing_evidence=gaps, requirements=task.answer_requirements if task else (),
            constraints=task.answer_constraints if task else (),
        )
        if task:
            state.task_answer_attempts[str(task.id)] = state.task_answer_attempts.get(str(task.id), 0) + 1
            audit = self.repository.qa_audit(answer.attempt_id) if answer.attempt_id else None
            if audit and audit.get("retrieval"):
                self._remember_passages(state, task, audit["retrieval"]["chunk_ids"])
        citation_pending = bool(answer.failure and answer.failure.code == "CITATION_VALIDATION_FAILED")
        if answer.failure and answer.failure.category != "NO_EVIDENCE" and not citation_pending:
            if answer.failure.category == "CANCELLED":
                raise JobCancelled()
            if answer.failure.category == "BUDGET":
                raise BudgetExhausted(answer.failure.code.split(":", 1)[-1])
            return ToolOutcome(
                status="FAILED", error_code=answer.failure.code, message=answer.failure.code,
                data={"answer": answer.model_dump(mode="json")},
                missing_evidence=answer.missing_evidence, usage=ctx.ledger.snapshot(),
            )
        if citation_pending and task:
            state.task_completion_reviews[str(task.id)] = answer.completion
        if answer.status == "INSUFFICIENT_EVIDENCE":
            return ToolOutcome(
                status="NO_EVIDENCE",
                data={"answer": answer.model_dump(mode="json")},
                missing_evidence=answer.missing_evidence
                or [f"全文证据不足以回答「{question}」"],
                usage=ctx.ledger.snapshot(),
            )
        if prior:
            citations = {str(c.id): c for c in [*prior.citations, *answer.citations]}
            claims = {}
            for claim in [*prior.claims, *answer.claims]:
                sources = tuple(sorted((str(citations[str(ref)].index_id), citations[str(ref)].page,
                                        citations[str(ref)].quoted_span) for ref in claim.citation_ids))
                claims.setdefault((claim.text, sources), claim)
            answer.claims = list(claims.values())
            used = {str(ref) for claim in answer.claims for ref in claim.citation_ids}
            answer.citations = [c for key, c in citations.items() if key in used]
        completion_question = task.question if task else question
        if not citation_pending and (requires_completion_review(completion_question)
                or (task and (len(task.required_fields) > 1 or task.answer_requirements))):
            try:
                review = await self._review_completion(
                    completion_question, answer.claims, answer.citations, self.qa.model, ctx, task, state,
                )
            except (JobCancelled, asyncio.CancelledError):
                answer.status = "PARTIAL"
                answer.missing_evidence.append("完整性核查已取消，保留已验证的证据")
                self.repository.save_answer(state.job_id, answer)
                state.answer_ids.append(answer.id)
                raise
            self.repository.append_event(state.job_id, EventKind.TOOL_COMPLETED, {
                "action": "CHECK_COMPLETION", "task_id": str(task.id) if task else None,
                **review.model_dump(),
            })
            answer.completion = review.model_dump()
            if task:
                state.task_completion_reviews[str(task.id)] = review.model_dump()
            if review.complete:
                answer.status = "ANSWERED"
                answer.missing_evidence = []
            else:
                answer.status = "PARTIAL"
                answer.missing_evidence = list(dict.fromkeys([
                    *([] if task and task.answer_requirements else answer.missing_evidence),
                    *review.missing_evidence,
                ]))
        # Persist the validated answer against this research job so the report can
        # collect it. Recording only the id left the report empty.
        self.repository.save_answer(state.job_id, answer)
        if answer.id not in state.answer_ids:
            state.answer_ids.append(answer.id)
        return ToolOutcome(
            status="OK" if answer.status == "ANSWERED" else "PARTIAL",
            message="完整性核验待完成（不是事实缺口）" if (answer.completion or {}).get(
                "verification_errors") else "",
            data={
                "answer": answer.model_dump(mode="json"),
                "answer_id": str(answer.id),
                "citation_ids": [str(item.id) for item in answer.citations],
            },
            evidence_ids=[str(item.id) for item in answer.citations],
            missing_evidence=answer.missing_evidence,
            usage=ctx.ledger.snapshot(),
        )

    async def _compare_papers(
        self, decision: ResearchDecision, state: ResearchState, ctx: JobContext
    ) -> ToolOutcome:
        from paper_search.research.models import COMPARISON_FIELDS

        if len(state.scope) < 2:
            return ToolOutcome(
                status="NO_EVIDENCE",
                message="比较至少需要两篇已导入全文的论文",
                missing_evidence=["可比较的全文不足两篇"],
                usage=ctx.ledger.snapshot(),
            )
        task = self._task(decision, state)
        retrieval = self._cached_retrieval(state, task)
        if task and task.answer_requirements and self._missing_requirements(state, task, state.scope):
            retrieval = await self._requirement_retrieval(
                state, task, None, state.scope, ctx, missing_only=True,
            )
        comparison = await self.comparison.compare(
            state.scope, task.required_fields if task and task.required_fields else list(COMPARISON_FIELDS),
            ctx, topic_id=state.topic_id, question=task.question if task else "",
            retrieval=retrieval,
            requirements=task.answer_requirements if task else (),
            constraints=task.answer_constraints if task else (),
        )
        comparison.task_id = task.id if task else None
        if comparison.id not in state.comparison_ids:
            state.comparison_ids.append(comparison.id)
        supported = [cell for cell in comparison.cells if cell.status.value == "SUPPORTED"]
        # The next decision can only reason about what it can see. Returning the
        # id alone left it blind: it could not tell a supported cell from an
        # empty table, so it kept re-running the same comparison or stopped
        # without recording why.
        observation = build_comparison_observation(comparison, state)
        if task and comparison.completion.get("verification_errors"):
            state.task_completion_reviews[str(task.id)] = comparison.completion
        if task and not comparison.completion.get("verification_errors") and (
                requires_completion_review(task.question)
                or len(task.required_fields) > 1 or task.answer_requirements):
            review = await self._review_completion(
                task.question,
                [claim for cell in supported for claim in cell.claims] + comparison.relationship_claims,
                [citation for cell in supported for citation in cell.citations]
                + comparison.relationship_citations,
                self.comparison.model, ctx, task, state,
            )
            observation["relationship_claims"] = [
                c.model_dump(mode="json") for c in comparison.relationship_claims]
            observation["relationship_citations"] = [
                c.model_dump(mode="json") for c in comparison.relationship_citations]
            observation["completion"] = review.model_dump()
            comparison.completion = review.model_dump()
            comparison.missing_evidence = list(dict.fromkeys([
                *comparison.missing_evidence, *review.missing_evidence]))
            state.task_completion_reviews[str(task.id)] = review.model_dump()
            self.repository.append_event(state.job_id, EventKind.TOOL_COMPLETED, {
                "action": "CHECK_COMPLETION", "task_id": str(task.id), **review.model_dump(),
            })
        self.repository.save_comparison(comparison)
        return ToolOutcome(
            status=("PARTIAL" if observation.get("completion", {}).get("complete") is False else "OK")
            if supported else "NO_EVIDENCE",
            message="完整性核验待完成（不是事实缺口）" if observation.get("completion", {}).get(
                "verification_errors") else "",
            # Nested under "comparison" so the controller can tell comparison
            # content apart from an answer, a passage list or a candidate set.
            data={"comparison": observation},
            evidence_ids=[claim.id for cell in supported for claim in cell.claims],
            missing_evidence=list(dict.fromkeys([
                *comparison.missing_evidence,
                *observation.get("completion", {}).get("missing_evidence", []),
            ])),
            usage=ctx.ledger.snapshot(),
        )

    async def _save_note(
        self, decision: ResearchDecision, state: ResearchState, ctx: JobContext
    ) -> ToolOutcome:
        text = _require_str(decision.args, "text")
        citation_ids = decision.args.get("citation_ids") or []
        citations = self._resolve_citations(citation_ids, state.scope)
        note = self.reports.save_note(state.topic_id, text, citations, "AGENT")
        state.notes.append(note)
        return ToolOutcome(
            status="OK",
            data={"note_id": str(note.id)},
            evidence_ids=[item.id for item in citations],
            usage=ctx.ledger.snapshot(),
        )

    async def _review_completion(self, question, claims, citations, model, ctx, task, state):
        def observe(payload):
            self.repository.append_event(ctx.job_id, EventKind.MODEL_ATTEMPT, {
                **{key: value for key, value in payload.items() if key != "output"},
                "purpose": "COMPLETION", "question": question,
                "source_context": source_context,
                "task_id": str(task.id) if task else None,
            })

        titles = {}
        for citation in citations:
            paper = self.repository.paper(citation.paper_id)
            if paper:
                titles[str(paper.id)] = paper.candidate.title
        retrieval = self._cached_retrieval(state, task)
        if retrieval is None:
            passages = []
            for citation in citations:
                chunk = self.repository.chunk(citation.chunk_id) if citation.chunk_id else None
                if chunk:
                    passages.append(RetrievedPassage(chunk=chunk, paper_id=citation.paper_id,
                                                    document_id=citation.document_id, fusion_score=0))
            retrieval = RetrievalResult(query=question, scope=state.scope, passages=passages,
                                        status=RetrievalStatus.EVIDENCE_FOUND)
        context = self.index.expand_context(retrieval, 8,
                                            requirements=task.answer_requirements if task else ())
        source_context = [{"chunk_id": p.chunk.id, "paper_id": str(p.paper_id),
                           "document_id": str(p.document_id), "index_id": str(p.chunk.index_id),
                           "page": p.chunk.page, "section": p.chunk.section,
                           "span_start": p.chunk.span_start, "span_end": p.chunk.span_end,
                           "text": p.chunk.text} for p in context.passages]
        return await review_completion(question, claims, citations, model, ctx,
                                       requirements=task.answer_requirements if task else (),
                                       constraints=task.answer_constraints if task else (),
                                       paper_titles=titles, observer=observe, source_context=source_context,
                                       validated_citations=[c for c in citations if validate_citation(
                                           c, state.scope, self.repository)[0] is not None])

    async def _write_report(
        self, decision: ResearchDecision, state: ResearchState, ctx: JobContext
    ) -> ToolOutcome:
        report = await self.reports.write_report(state, ctx)
        state.report_id = report.id
        return ToolOutcome(
            status="OK",
            data={"report_id": str(report.id)},
            missing_evidence=report.missing_evidence,
            usage=ctx.ledger.snapshot(),
        )

    def _refresh_paper_state(self, state: ResearchState) -> None:
        refresh_paper_state(self.repository, state)

    @staticmethod
    def _require_report_allowance(ctx: JobContext) -> None:
        """Report generation is only refused when no allowance was ever held."""
        held = ctx.ledger.usage
        if held.held_actions <= 0 and held.actions <= 0:
            raise BudgetExhausted("REPORT_ALLOWANCE")

    def _resolve_citations(self, raw: Any, scope: list[DocumentScope]) -> list:
        """Only citations that already validated in this run may be attached."""
        from paper_search.research.models import Citation

        resolved = []
        allowed = {(str(item.document_id), str(item.index_id)) for item in scope}
        for value in raw if isinstance(raw, list) else []:
            try:
                citation = Citation.model_validate(value)
            except Exception:  # noqa: BLE001 - an unparsable citation is simply dropped
                continue
            if (str(citation.document_id), str(citation.index_id)) in allowed:
                resolved.append(citation)
        return resolved


def _require_str(args: dict, key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ToolArgumentError(f"{key} 必须是非空字符串")
    return value.strip()


def _require_uuid(args: dict, key: str) -> UUID:
    value = args.get(key)
    try:
        return UUID(str(value))
    except (TypeError, ValueError) as error:
        raise ToolArgumentError(f"{key} 必须是合法的 UUID") from error


def _optional_int(args: dict, key: str, *, default: int, low: int, high: int) -> int:
    value = args.get(key, default)
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


__all__ = [
    "MAX_TOPIC_PAPERS",
    "ResearchTools",
    "ToolArgumentError",
    "action_signature",
]
