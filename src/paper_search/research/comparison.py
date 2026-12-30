"""Evidence-backed multi-paper comparison across six fixed dimensions."""

from dataclasses import replace
from uuid import UUID

from pydantic import BaseModel, Field

from paper_search.research.budget import JobContext
from paper_search.research.evidence import (
    audit_draft,
    citations_from_passage,
    validate_answer,
)
from paper_search.research.index import PersistentIndex
from paper_search.research.models import (
    CellStatus,
    Claim,
    ClaimKind,
    ComparisonCell,
    ComparisonField,
    ComparisonRead,
    DocumentScope,
    EventKind,
    EvidenceAnswer,
    ExperimentSetting,
    RetrievalResult,
    RetrievalStatus,
)
from paper_search.research.providers import ProviderFailed, ResearchModel
from paper_search.research.qa import AnswerDraft, CitationDraft, ClaimDraft
from paper_search.research.repository import ResearchRepository

MIN_COMPARISON_PAPERS = 2
MAX_COMPARISON_PAPERS = 5

FIELD_PROMPTS = {
    ComparisonField.RESEARCH_QUESTION: "the research question or problem the paper states",
    ComparisonField.METHOD: "the method or approach, including its components",
    ComparisonField.DATASET: "the datasets or corpora used",
    ComparisonField.EXPERIMENT_SETUP: (
        "the experimental setup: split, metric, baseline, hardware, training budget"
    ),
    ComparisonField.RESULT: "the reported result values, with the metric they belong to",
    ComparisonField.AUTHOR_LIMITATION: "limitations the authors themselves state",
}


class CellDraft(BaseModel):
    field: ComparisonField
    paper_id: UUID
    value: str | None = None
    passage: int = Field(default=-1, ge=-1)
    quote: str = ""
    reported: bool = True
    references: list[CitationDraft] = Field(default_factory=list)


class SettingDraft(BaseModel):
    paper_id: UUID
    dataset: str | None = None
    split: str | None = None
    metric: str | None = None
    unit: str | None = None
    baseline: str | None = None
    model: str | None = None
    hardware: str | None = None
    training_budget: str | None = None


class RelationshipDraft(ClaimDraft):
    paper_ids: list[UUID] = Field(min_length=2, max_length=5)


class ComparisonDraft(BaseModel):
    relationships: list[RelationshipDraft] = Field(default_factory=list)
    cells: list[CellDraft] = Field(default_factory=list)
    settings: list[SettingDraft] = Field(default_factory=list)


COMPARISON_INSTRUCTIONS = """
You fill one cell per paper and per field using only the supplied passages.
Emit multiple records for that cell when different passages support different
requested facts. Include each requested dataset/scale pairing and naming relationship.

Rules:
1. Write the complete requested relationship in value, not just a dataset or field name.
   A supported synthesis from multiple passages of the same paper is allowed; value need
   not be a substring of one passage. Explicitly state each item and corresponding role
   or scale, including genuinely equivalent wording. Cite every supporting passage and
   quote each source verbatim, preserving its original line breaks. Quotes do not answer
   missing parts of value. If a requested relation is not supported, leave a gap.
2. If a passage does not state the field, set reported=false and leave value null.
   Do not guess and do not write "not reported" as if the paper said so.
3. Never compare or rank numbers taken from different datasets, splits or metrics.
4. Author limitations must be limitations the authors state, not your own opinion.
5. For a relation within one paper use references [{passage, quote}, ...] on the
   same cell, including all passages needed to support the full relation.
   For cross-paper naming relationships use relationships with text, paper_ids and
   citations [{passage, quote}, ...]. These are SYSTEM_INFERENCE, not author facts;
   preserve both names and quote both papers. Never fill a paper's cell from another paper.
6. If the passages do not support a cell at all, leave value null and passage -1
   rather than filling it from background knowledge.
""".strip()


class ComparisonService:
    def __init__(
        self,
        repository: ResearchRepository,
        index: PersistentIndex,
        model: ResearchModel | None,
    ) -> None:
        self.repository = repository
        self.index = index
        self.model = model

    async def compare(
        self,
        scope: list[DocumentScope],
        fields: list[ComparisonField],
        ctx: JobContext,
        *,
        topic_id: UUID | None = None,
        question: str = "",
        retrieval: RetrievalResult | None = None,
        requirements=(), constraints=(),
    ) -> ComparisonRead:
        paper_ids = []
        for item in scope:
            owner = self.repository.index_owner(item.index_id)
            if owner and owner[1] not in paper_ids:
                paper_ids.append(owner[1])
        if not MIN_COMPARISON_PAPERS <= len(paper_ids) <= MAX_COMPARISON_PAPERS:
            raise ValueError("COMPARISON_SCOPE_INVALID")

        if self.model is None:
            return ComparisonRead(
                topic_id=topic_id,
                scope=scope,
                cells=[],
                missing_evidence=["未配置问答模型，无法生成带引用的比较"],
            )

        query = " ".join([question, *(FIELD_PROMPTS[field] for field in fields)]).strip()
        if retrieval is None:
            retrieval = await self.index.retrieve(query, scope, ctx, top_k=16)
        # Fill papers absent from the mixed results using their actual pinned scope.
        present = {p.paper_id for p in retrieval.passages}
        for paper_id in paper_ids:
            if paper_id not in present:
                own_scope = [s for s in scope
                             if (owner := self.repository.index_owner(s.index_id)) and owner[1] == paper_id]
                extra = await self.index.retrieve(query, own_scope, ctx, top_k=8)
                retrieval = retrieval.model_copy(update={"passages": [*retrieval.passages, *extra.passages]})
        retrieval = self.index.expand_context(RetrievalResult(
            query=query, scope=scope, passages=retrieval.passages, status=RetrievalStatus.EVIDENCE_FOUND,
        ), 16, requirements=requirements)
        if not retrieval.passages:
            return ComparisonRead(
                topic_id=topic_id,
                scope=scope,
                cells=[],
                missing_evidence=["所选全文没有检索到可用于比较的段落"],
            )

        blocks = [
            f"[{position}] paper={passage.paper_id} page={passage.chunk.page}\n{passage.chunk.text}"
            for position, passage in enumerate(retrieval.passages)
        ]
        wanted = "\n".join(f"- {field.value}: {FIELD_PROMPTS[field]}" for field in fields)
        # `blocks` is a list of strings, so it is joined once. Joining the
        # already-joined string a second time iterated over its *characters*
        # and put a newline between each one, which destroyed every phrase the
        # model was supposed to quote.
        passages_text = "\n\n".join(blocks)
        messages = [
            {
                "role": "user",
                "content": (
                    f"{COMPARISON_INSTRUCTIONS}\n\n"
                    f"Current question (cover all requested facts): {question}\n\n"
                    f"Answer requirements: {[r.model_dump(mode='json') for r in requirements]}\n"
                    f"Answer constraints (not goals): {list(constraints)}\n"
                    f"Fields:\n{wanted}\n\n"
                    f"Passages:\n{passages_text}\n\n"
                    f"Paper ids: {[str(value) for value in paper_ids]}"
                ),
            }
        ]
        calls_before = ctx.ledger.usage.model_calls
        draft = await self._generate(messages, ctx)
        if draft is None:
            return ComparisonRead(
                topic_id=topic_id,
                scope=scope,
                cells=[],
                missing_evidence=["模型没有返回可解析的比较结果"],
            )

        original = draft.model_copy(deep=True)
        raw_claims = [ClaimDraft(text=item.value or "", citations=self._references(item))
                      for item in original.cells] + list(original.relationships)
        audit = audit_draft(
            AnswerDraft(claims=raw_claims), retrieval.passages, scope, self.repository,
            complete_references=True,
        )
        pending, safe = self._format_cells(original, retrieval.passages, scope, fields, paper_ids)
        correction = None
        correction_error = ""
        if pending and safe and ctx.ledger.usage.model_calls - calls_before < 2:
            if self.repository.job(ctx.job_id):
                self.repository.append_event(ctx.job_id, EventKind.TOOL_COMPLETED, {
                    "action": "COMPARISON_DRAFT", "comparison_draft": original.model_dump(mode="json"),
                })
            ctx.require_time()
            try:
                result = await self.model.generate(
                    [*messages, {"role": "user", "content": (
                        "Correct only quote strings in this ComparisonDraft to verbatim text "
                        "from the SAME supplied passage. Preserve every other field, value, "
                        "paper_id, passage, record order and reference count exactly. Do not "
                        "add facts, sources or delete required references. Return the full draft.\n"
                        + original.model_dump_json()
                    )}], ComparisonDraft,
                    replace(ctx, structured_generation=True, allow_output_recovery=False),
                )
                correction = result.output
                if (isinstance(correction, ComparisonDraft)
                        and self._quote_only(original, correction)):
                    draft = correction
                else:
                    correction_error = "COMPARISON_CORRECTION_CHANGED_STRUCTURE"
            except ProviderFailed as error:
                correction_error = error.code
        remaining, _ = self._format_cells(draft, retrieval.passages, scope, fields, paper_ids)
        verification_errors = [f"{paper_id} 的 {field.value} 引文格式待核验"
                               for field, paper_id in sorted(remaining, key=str)]
        if correction_error:
            verification_errors.append(correction_error)

        cells: list[ComparisonCell] = []
        missing: list[str] = []
        for field in fields:
            for paper_id in paper_ids:
                matching = [
                    item
                    for item in draft.cells
                    if item.paper_id == paper_id and item.field is field
                ]
                cell = self._build_cell(field, paper_id, matching, retrieval.passages, scope=scope)
                cells.append(cell)
                if (cell.status is not CellStatus.SUPPORTED
                        and (field, paper_id) not in remaining):
                    missing.append(f"{paper_id} 的 {field.value} 缺少可核对的原文证据")

        relationship_claims = []
        relationship_citations = []
        for relation in draft.relationships:
            refs = relation.citations
            if (len(set(relation.paper_ids)) < 2 or set(relation.paper_ids) - set(paper_ids)
                    or not refs or any(ref.passage >= len(retrieval.passages) for ref in refs)):
                continue
            sources = [retrieval.passages[ref.passage] for ref in refs]
            if {p.paper_id for p in sources} != set(relation.paper_ids):
                continue
            groups = [citations_from_passage(
                p, quoted_span=ref.quote, scope=scope, repository=self.repository,
            ) for p, ref in zip(sources, refs, strict=True)]
            if not all(groups):
                continue
            citations = [citation for group in groups for citation in group]
            answer = validate_answer(EvidenceAnswer(status="ANSWERED", claims=[Claim(
                text=relation.text, kind=ClaimKind.SYSTEM_INFERENCE,
                citation_ids=[c.id for c in citations])], citations=citations), scope, self.repository)
            if len(answer.citations) == len(citations) and answer.claims:
                relationship_claims.extend(answer.claims)
                relationship_citations.extend(answer.citations)
        if self.repository.job(ctx.job_id):
            self.repository.append_event(ctx.job_id, EventKind.TOOL_COMPLETED, {
                "action": "COMPARISON_AUDIT", "question": question,
                "generator_chunk_ids": [p.chunk.id for p in retrieval.passages],
                **audit,
                "comparison_draft": original.model_dump(mode="json"),
                "correction_draft": correction.model_dump(mode="json")
                if isinstance(correction, ComparisonDraft) else None,
                "correction_error": correction_error,
                "retained_claims": sum(len(c.claims) for c in cells) + len(relationship_claims),
                "retained_citations": sum(len(c.citations) for c in cells) + len(relationship_citations),
            })
        settings = {
            item.paper_id: ExperimentSetting(
                dataset=item.dataset,
                split=item.split,
                metric=item.metric,
                unit=item.unit,
                baseline=item.baseline,
                model=item.model,
                hardware=item.hardware,
                training_budget=item.training_budget,
            )
            for item in draft.settings
        }
        notes = self._comparability_notes(settings)
        return ComparisonRead(
            topic_id=topic_id,
            scope=scope,
            cells=cells,
            relationship_claims=relationship_claims, relationship_citations=relationship_citations,
            comparability_notes=notes,
            missing_evidence=sorted(set(missing)),
            experiment_settings=settings,
            completion={"complete": False, "verification_errors": verification_errors,
                        "missing_evidence": sorted(set(missing))} if verification_errors else {},
        )

    def _format_cells(self, draft, passages, scope, fields, paper_ids):
        pending = set()
        safe = True
        for cell in draft.cells:
            if not cell.reported or not cell.value:
                continue
            refs = self._references(cell)
            if (cell.field not in fields or cell.paper_id not in paper_ids
                    or not cell.reported or not cell.value or not cell.value.strip() or not refs
                    or any(not 0 <= ref.passage < len(passages) for ref in refs)
                    or any(passages[ref.passage].paper_id != cell.paper_id for ref in refs)):
                safe = False
                continue
            if any(self.repository.chunk(passages[ref.passage].chunk.id) != passages[ref.passage].chunk
                   for ref in refs):
                safe = False
                continue
            audit = audit_draft(AnswerDraft(claims=[ClaimDraft(text=cell.value, citations=refs)]),
                                passages, scope, self.repository, complete_references=True)
            reasons = {r["reason"] for r in audit["raw_citations"] if not r["valid"]}
            if reasons and reasons <= {"QUOTE_NOT_IN_SPAN", "QUOTE_TOO_SHORT", "QUOTE_TOO_LONG"}:
                pending.add((cell.field, cell.paper_id))
            elif reasons:
                safe = False
        return pending, safe

    @staticmethod
    def _quote_only(original: ComparisonDraft, corrected: ComparisonDraft) -> bool:
        # Exact draft structure; only quote leaves may change. No general diff/parser.
        left, right = original.model_dump(), corrected.model_dump()
        for data in (left, right):
            for cell in data["cells"]:
                cell["quote"] = ""
                for ref in cell["references"]:
                    ref["quote"] = ""
        return left == right

    async def _generate(self, messages: list[dict], ctx: JobContext) -> ComparisonDraft | None:
        try:
            result = await self.model.generate(
                messages, ComparisonDraft, replace(ctx, structured_generation=True),
            )
        except ProviderFailed:
            return None
        output = result.output
        return output if isinstance(output, ComparisonDraft) else None

    def _build_cell(
        self,
        field: ComparisonField,
        paper_id: UUID,
        drafts: list[CellDraft],
        passages,
        *,
        scope: list[DocumentScope] | None = None,
    ) -> ComparisonCell:
        claims = []
        citations = []
        seen = set()
        for draft in drafts:
            refs = self._references(draft)
            if (not draft.reported or not draft.value or not refs
                    or any(not 0 <= ref.passage < len(passages) for ref in refs)):
                continue
            sources = [passages[ref.passage] for ref in refs]
            if any(p.paper_id != paper_id for p in sources):
                continue
            pinned = scope if scope is not None else [s for p in sources for s in self._scope_of(p)]
            groups = [citations_from_passage(
                p, quoted_span=ref.quote, scope=pinned, repository=self.repository,
            ) for p, ref in zip(sources, refs, strict=True)]
            if not all(groups):
                continue
            references = [citation for group in groups for citation in group]
            answer = EvidenceAnswer(
                status="ANSWERED",
                claims=[
                    Claim(
                        text=draft.value,
                        citation_ids=[c.id for c in references],
                    )
                ],
                citations=references,
            )
            validated = validate_answer(
                answer, pinned, self.repository,
            )
            if (validated.status == "ANSWERED" and validated.claims
                    and len(validated.citations) == len(references)):
                key = (validated.claims[0].text, tuple((c.chunk_id,c.quoted_span) for c in references))
                if key not in seen:
                    seen.add(key)
                    claims.extend(validated.claims)
                    citations.extend(validated.citations)
        if claims:
            return ComparisonCell(
                field=field, paper_id=paper_id, value="; ".join(dict.fromkeys(c.text for c in claims)),
                status=CellStatus.SUPPORTED, claims=claims, citations=citations,
            )
        return ComparisonCell(
            field=field,
            paper_id=paper_id,
            value=None,
            status=CellStatus.INSUFFICIENT_EVIDENCE,
        )

    @staticmethod
    def _references(draft):
        return draft.references or ([CitationDraft(passage=draft.passage, quote=draft.quote)]
                                   if draft.passage >= 0 else [])

    def _scope_of(self, passage) -> list[DocumentScope]:
        return [
            DocumentScope(
                document_id=passage.document_id, index_id=passage.chunk.index_id
            )
        ]

    @staticmethod
    def _comparability_notes(settings: dict[UUID, ExperimentSetting]) -> list[str]:
        """Only warn about genuinely different experimental conditions."""
        notes: list[str] = []
        datasets = {value.dataset for value in settings.values() if value.dataset}
        metrics = {value.metric for value in settings.values() if value.metric}
        if len(datasets) > 1:
            notes.append("各论文使用的数据集不同，结果数值不能直接排名")
        if len(metrics) > 1:
            notes.append("各论文报告的评价指标不同，数值不可直接比较")
        return notes
