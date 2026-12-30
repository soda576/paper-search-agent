"""Notes, research reports and Markdown export.

The report is rendered by code from a typed structure, not by asking the model to
write prose. That keeps author facts, author-stated limitations, system
inferences and unresolved questions in separate sections, and keeps every
citation attached to the claim it supports.
"""

import re
from dataclasses import replace
from uuid import UUID

from pydantic import BaseModel, Field

from paper_search.research.budget import BudgetExhausted, JobContext
from paper_search.research.models import (
    Citation,
    Claim,
    ClaimKind,
    NoteRead,
    ReportPaperCoverage,
    ReportRead,
    ReportSection,
    ResearchState,
    utcnow,
)

REPORT_MAX_OUTPUT_TOKENS = 3000
REPORT_INPUT_ESTIMATE = 2000
REPORT_ATTEMPTS = 1


class ClaimDraft(BaseModel):
    text: str
    kind: ClaimKind = ClaimKind.PAPER_FACT
    citation_ids: list[UUID] = Field(default_factory=list)


class ReportDraft(BaseModel):
    """Model-proposed claims. Each one is validated before it reaches the report."""

    claims: list[ClaimDraft] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)


class ReportService:
    def __init__(self, repository, model=None) -> None:
        self.repository = repository
        self.model = model

    # ------------------------------------------------------------------
    # notes
    # ------------------------------------------------------------------
    def save_note(
        self,
        topic_id: UUID,
        text: str,
        citations: list,
        origin: str,
    ) -> NoteRead:
        """Store a note. User notes never overwrite paper evidence."""
        cleaned = [
            item if isinstance(item, Citation) else Citation.model_validate(item)
            for item in citations or []
        ]
        return self.repository.save_note(
            NoteRead(
                topic_id=topic_id,
                text=text,
                citations=cleaned,
                origin="AGENT" if origin == "AGENT" else "USER",
                created_at=utcnow(),
                updated_at=utcnow(),
            )
        )

    # ------------------------------------------------------------------
    # report
    # ------------------------------------------------------------------
    async def write_report(self, state: ResearchState, ctx: JobContext, *, review: bool = True) -> ReportRead:
        """Compose a report from already-validated claims.

        The report budget is held back at run start; here it is converted into
        real consumption only when a model call actually happens.
        """
        from paper_search.research.tools import refresh_paper_state

        refresh_paper_state(self.repository, state)
        task_claims: dict[UUID, list[UUID]] = {}
        claims, citations, missing = self._collect_evidence(state, task_claims=task_claims)
        sections = [
            ReportSection(title=task.report_section, claim_ids=task_claims.get(task.id, []))
            for task in state.plan.tasks if task.selected and task.report_section
        ]
        used_citations = {ref for claim in claims for ref in claim.citation_ids}
        coverage = [
            ReportPaperCoverage(
                paper_id=paper_id,
                title=state.paper_titles.get(str(paper_id), str(paper_id)),
                full_text_ready=state.paper_fulltext.get(str(paper_id), False),
                citation_count=sum(
                    item.paper_id == paper_id and item.id in used_citations for item in citations
                ),
            )
            for paper_id in state.selected_paper_ids
        ]
        if sections:
            missing.extend(
                f"报告暂无引自《{item.title}》的已核验证据" for item in coverage if not item.citation_count
            )
        if not claims:
            # Still persisted, so the report page and Markdown export work and the
            # run records *why* it is empty instead of leaving a dangling id.
            empty = ReportRead(
                topic_id=state.topic_id,
                job_id=state.job_id,
                scope=state.scope,
                claims=[],
                citations=citations,
                sections=sections,
                paper_coverage=coverage,
                missing_evidence=list(dict.fromkeys([
                    *missing, "本次研究没有取得已核验的报告声明" if citations
                    else "本次研究没有取得可引用的证据，无法生成报告",
                ])),
                created_at=utcnow(),
            )
            empty.markdown = render_markdown(empty, state)
            return self.repository.save_report(empty)

        extra_missing: list[str] = []
        if self.model is not None and review:
            drafted = await self._draft(
                claims, ctx, [f"{task.question}\nRequirements: "
                             f"{[r.model_dump(mode='json') for r in task.answer_requirements]}\n"
                             f"Constraints: {task.answer_constraints}\n"
                             f"Latest coverage review: {state.task_completion_reviews.get(str(task.id), {})}"
                             for task in state.plan.tasks if task.selected],
            )
            if drafted is not None:
                extra_missing = drafted.missing_evidence
                if any(task.selected and task.answer_requirements for task in state.plan.tasks):
                    # Structured reviews own the scope; free-text report gaps remain audit data.
                    from paper_search.research.models import EventKind
                    if self.repository.job(ctx.job_id):
                        self.repository.append_event(ctx.job_id, EventKind.TOOL_COMPLETED, {
                            "action": "REPORT_GAP_AUDIT", "proposed_gaps": extra_missing,
                            "accepted_gaps": [g for g in extra_missing if g in missing],
                        })
                    extra_missing = [g for g in extra_missing if g in missing]
                missing.extend(extra_missing)

        report = ReportRead(
            topic_id=state.topic_id,
            job_id=state.job_id,
            scope=state.scope,
            claims=claims,
            citations=citations,
            sections=sections,
            paper_coverage=coverage,
            missing_evidence=sorted(set(missing)),
            created_at=utcnow(),
        )
        report = report.model_copy(update={"markdown": render_markdown(report, state)})
        return self.repository.save_report(report)

    def _collect_evidence(
        self, state: ResearchState, *, task_claims: dict[UUID, list[UUID]] | None = None
    ) -> tuple[list[Claim], list[Citation], list[str]]:
        """Gather validated claims from stored answers, comparisons and notes."""
        claims: list[Claim] = []
        citations: dict[str, Citation] = {}
        missing: list[str] = list(state.missing_evidence)
        origins: dict[UUID, UUID] = {}

        # Answers produced earlier in this run are persisted so the report can be
        # rebuilt after a restart without re-running the model.
        answers = self.repository.answers_for_job(state.job_id)
        task_ids = {task.id for task in state.plan.tasks}
        latest = {answer.question_id: answer.id for answer in answers if answer.question_id in task_ids}
        for answer in answers:
            if answer.question_id in latest and answer.id != latest[answer.question_id]:
                continue
            for claim in answer.claims:
                claims.append(claim)
                if answer.question_id is not None:
                    origins[claim.id] = answer.question_id
            for citation in answer.citations:
                citations[str(citation.id)] = citation
            missing.extend(answer.missing_evidence)

        for comparison_id in state.comparison_ids:
            comparison = self.repository.comparison(comparison_id)
            if comparison is None:
                continue
            for cell in comparison.cells:
                for claim in cell.claims:
                    claims.append(claim)
                    if comparison.task_id is not None:
                        origins[claim.id] = comparison.task_id
                for citation in cell.citations:
                    citations[str(citation.id)] = citation
            claims.extend(comparison.relationship_claims)
            if comparison.task_id is not None:
                origins.update({claim.id: comparison.task_id for claim in comparison.relationship_claims})
            for citation in comparison.relationship_citations:
                citations[str(citation.id)] = citation
            missing.extend(f"核验待完成（非事实缺口）：{error}" for error in
                           comparison.completion.get("verification_errors", []))
            completed = any(task.id == comparison.task_id and task.state == "ANSWERED"
                            for task in state.plan.tasks)
            if not completed and str(comparison.task_id) not in state.task_completion_reviews:
                missing.extend(comparison.missing_evidence)
        for review in state.task_completion_reviews.values():
            missing.extend(review.get("missing_evidence", []))
            missing.extend(f"核验待完成（非事实缺口）：{error}" for error in
                           review.get("verification_errors", []))

        rejected = {cid for review in state.task_completion_reviews.values()
                    for cid in review.get("rejected_claim_ids", [])}
        pending = {cid for review in state.task_completion_reviews.values()
                   for cid in review.get("unverified_claim_ids", [])} - rejected
        missing.extend(f"核验待完成声明（非事实缺口）：{claim.text}" for claim in claims
                       if str(claim.id) in pending)
        used = {str(ref) for claim in claims if str(claim.id) not in rejected
                for ref in claim.citation_ids}
        claims = [claim for claim in claims if str(claim.id) not in rejected | pending]
        # Only new reports are deduplicated; stored answers and historical reports
        # remain audit records. Whitespace-only duplicates must have the same kind
        # and source documents. Different numbers, negation and wording survive.
        merged: dict[tuple, Claim] = {}
        section_tasks = {task.id for task in state.plan.tasks if task.selected and task.report_section}
        assigned: set[UUID] = set()
        for claim in claims:
            sources = frozenset(
                (citations[str(ref)].paper_id, citations[str(ref)].document_id)
                for ref in claim.citation_ids if str(ref) in citations
            )
            key = (claim.kind, " ".join(claim.text.split()), sources)
            if not sources:
                key = (*key, claim.id)
            previous = merged.get(key)
            if previous is None:
                merged[key] = claim.model_copy(deep=True)
            else:
                previous.citation_ids = list(dict.fromkeys([
                    *previous.citation_ids, *claim.citation_ids,
                ]))
            task_id = origins.get(claim.id)
            final_id = merged[key].id
            if (task_claims is not None and task_id in section_tasks
                    and claim.kind is ClaimKind.PAPER_FACT and final_id not in assigned):
                task_claims.setdefault(task_id, []).append(final_id)
                assigned.add(final_id)
        claims = list(merged.values())
        # Rejected original claims/reasons remain in answer and review audit data.
        return claims, [c for cid, c in citations.items() if cid in used], missing

    async def _draft(self, claims: list[Claim], ctx: JobContext, questions: list[str]) -> ReportDraft | None:
        """Optional second pass: the model may only add gaps, not new facts.

        This pass is paid out of the report allowance held at run start, so a
        long run can still produce a report. The provider is asked to reserve
        against that allowance (`use_held=True`): reserving through the regular
        path made the call unaffordable once regular tokens were spent, and the
        report was refused while its own reserve sat unused.

        The provider settles the real usage for this request, so nothing is
        added here — counting it again would bill the same tokens twice.
        """
        from paper_search.research.providers import ProviderFailed

        ledger = ctx.ledger
        if not ledger.can_afford_held(model_calls=1, input_tokens=REPORT_INPUT_ESTIMATE):
            # No allowance left for the second pass; the report still renders from
            # already-validated claims.
            return None
        try:
            summary = "\n".join(f"- {claim.text}" for claim in claims[:40])
            # Everything this call sends — including the transport's HTTP
            # charge — is paid from the report's own reserve.
            with ledger.spending_held():
                result = await self.model.generate(
                    [
                        {
                            "role": "user",
                            "content": (
                                "Below are source-supported claims collected from "
                                "the source documents. List only unanswered parts of the selected "
                                "questions below. Do not introduce additional research requirements "
                                "or request unrelated experimental details. "
                                "Do not restate the claims and do not add new facts.\n"
                                f"Selected questions: {questions}\n\n"
                                f"{summary}"
                            ),
                        }
                    ],
                    ReportDraft,
                    replace(ctx, structured_generation=True, allow_output_recovery=False),
                    use_held=True,
                )
        except BudgetExhausted as error:
            if error.kind == "TIME":
                raise
            return None
        except ProviderFailed:
            return None
        output = result.output
        return output if isinstance(output, ReportDraft) else None


# ----------------------------------------------------------------------
# Markdown rendering
# ----------------------------------------------------------------------
_PAPER_ID_IN_TEXT = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)


def _name_papers(text: str, titles: dict[str, str] | None) -> str:
    """Replace paper ids in generated prose with the paper's title.

    The model is asked to talk about the papers, and it often reaches for the
    id it was given. A report that says "论文 badb2b64-… 选择 CMDC" is technically
    correct and practically unreadable, so the id is swapped for the title that
    the run already resolved. Text without a known id is left untouched.
    """
    if not titles:
        return text

    def _swap(match: re.Match) -> str:
        return titles.get(match.group(0), match.group(0))

    return _PAPER_ID_IN_TEXT.sub(_swap, text)


def render_markdown(report: ReportRead, state: ResearchState) -> str:
    """Render the report in code so section boundaries stay fixed."""
    lines: list[str] = ["# 研究报告", ""]

    lines.append("## 研究范围")
    lines.append("")
    if state.selected_paper_ids:
        selected = set(state.selected_paper_ids)
        searchable = sum(bool(state.paper_fulltext.get(str(p))) for p in selected)
        lines.append(f"选定论文：{len(selected)} 篇；可检索全文：{searchable} 篇；"
                     f"缺少可检索全文：{len(selected) - searchable} 篇。")
    else:
        lines.append("本报告没有选定论文。")
    lines.append("")
    if report.paper_coverage:
        lines.extend(["### 论文覆盖", ""])
        for item in report.paper_coverage:
            note = f"{item.citation_count} 处引用" if item.full_text_ready else "缺少可检索全文"
            lines.append(f"- {item.title} · {note}")
        lines.append("")
    if not report.claims or not report.citations:
        lines.append(
            "本次研究没有取得已核验的报告声明；待核验内容与来源保留在下方。" if report.citations
            else "本次研究没有取得可引用的证据；以下仅记录研究范围与未解决问题。"
        )
        lines.append("")

    grouped = {
        ClaimKind.PAPER_FACT: ("主要发现", "论文陈述的事实"),
        ClaimKind.AUTHOR_LIMITATION: ("作者局限", "作者自己陈述的局限"),
        ClaimKind.SYSTEM_INFERENCE: ("系统推断", "系统推断，不是论文原文结论"),
    }
    citation_index = {
        str(citation.id): position
        for position, citation in enumerate(report.citations, start=1)
    }
    section_ids = {claim_id for section in report.sections for claim_id in section.claim_ids}
    claims_by_id = {claim.id: claim for claim in report.claims}

    def append_claims(claims: list[Claim]) -> None:
        if not claims:
            lines.extend(["- 暂无可核对的内容。", ""])
            return
        for position, claim in enumerate(claims, start=1):
            marks = "".join(f"[{citation_index[str(value)]}]" for value in claim.citation_ids
                            if str(value) in citation_index)
            lines.append(
                f"{position}. {_name_papers(claim.text, state.paper_titles)} {marks or '（无有效引用）'}"
            )
        lines.append("")

    for section in report.sections:
        lines.extend([f"## {section.title}", ""])
        append_claims([claims_by_id[claim_id] for claim_id in section.claim_ids if claim_id in claims_by_id])

    for kind, (title, note) in grouped.items():
        selected = [claim for claim in report.claims if claim.kind is kind and claim.id not in section_ids]
        if report.sections and kind is ClaimKind.PAPER_FACT and not selected:
            continue
        lines.append(f"## {title}")
        lines.append("")
        lines.append(f"*{note}。*")
        lines.append("")
        append_claims(selected)

    lines.append("## 未解决问题")
    lines.append("")
    if report.missing_evidence:
        lines.extend(
            f"- {_name_papers(str(item), state.paper_titles)}"
            for item in report.missing_evidence
        )
    else:
        lines.append("- 本次研究范围内没有记录未解决问题。")
    lines.append("")

    lines.append("## 来源")
    lines.append("")
    for position, citation in enumerate(report.citations, start=1):
        page = f"第 {citation.page} 页"
        quote = f"：{citation.quoted_span}" if citation.quoted_span else ""
        lines.append(f"{position}. 文档 `{citation.document_id}` · {page}{quote}")
    lines.append("")

    usage = state.usage
    lines.append("## 使用统计")
    lines.append("")
    lines.append(f"- 动作：{usage.actions}")
    lines.append(f"- 模型调用：{usage.model_calls}")
    lines.append(f"- 外部 HTTP 请求：{usage.http_requests}")
    lines.append(f"- 模型 Token：{usage.input_tokens + usage.output_tokens}")
    lines.append(f"- 检索来源调用：{usage.api_calls}")
    lines.append(f"- 用时：{usage.elapsed_ms} ms")
    return "\n".join(lines) + "\n"
