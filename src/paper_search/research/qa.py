"""Grounded question answering over a pinned document scope.

Adapted from `rag_tutorials/agentic_typed_rag_pydanticai/agent.py`: retrieve
first, then answer, and refuse when retrieval found nothing. The model never
supplies free text that is rendered directly — every answer is a list of claims,
and each claim must survive `evidence.validate_answer` before it is returned.

Sequencing follows the corrective-RAG idea in
`rag_tutorials/corrective_rag/corrective_rag.py`: when the retrieved passages do
not support the question, one corrective re-query is allowed (counted against
the job budget) instead of answering from model knowledge.
"""

import asyncio
import json
import re
from dataclasses import replace
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from paper_search.research.budget import BudgetExhausted, JobCancelled, JobContext
from paper_search.research.evidence import (
    audit_draft,
    citations_from_passage,
    locate_span,
    validate_answer,
)
from paper_search.research.index import PersistentIndex
from paper_search.research.models import (
    AnswerBasis,
    AnswerFailure,
    Claim,
    ClaimKind,
    DocumentScope,
    EvidenceAnswer,
    RetrievalResult,
    RetrievalStatus,
    SourceKind,
)
from paper_search.research.providers import (
    OpenAICompatibleResearchModel,
    ProviderFailed,
    ProviderUnavailable,
    ResearchModel,
)
from paper_search.research.repository import ResearchRepository

MAX_PASSAGES_IN_PROMPT = 8


class CitationDraft(BaseModel):
    passage: int = Field(ge=0)
    quote: str


class ClaimDraft(BaseModel):
    text: str
    kind: ClaimKind = ClaimKind.PAPER_FACT
    # Each citation names a passage ordinal from the prompt plus a verbatim quote.
    citations: list[CitationDraft] = Field(default_factory=list)


class AnswerDraft(BaseModel):
    """The model's structured proposal. Nothing here is trusted yet."""

    claims: list[ClaimDraft] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)


class _QuoteChoices(BaseModel):
    model_config = ConfigDict(extra="forbid")

    choices: list[str]


ANSWER_INSTRUCTIONS = """
Express each requested relationship explicitly in claim.text, including each item's
corresponding role or scale. Supported synthesis across passages is allowed; only the
source quotations must be verbatim. A list of names or grouped roles without a clear
correspondence is not a complete answer. Quotes cannot substitute for unstated answers.
You answer questions only from the numbered passages provided.

Rules:
1. Every claim must cite at least one passage by its number and quote a verbatim
   substring of that passage. Do not paraphrase inside the quote.
2. Use kind PAPER_FACT only for what the paper states, AUTHOR_LIMITATION only for
   limitations the authors themselves state, and SYSTEM_INFERENCE only for a
   conclusion you draw that is labelled as your own inference.
3. If the passages do not answer the question, return no claims and list what is
   missing in missing_evidence. Never use background knowledge about the topic.
4. Do not merge numbers from different experimental settings into one comparison.
""".strip()


def corrective_query(question: str) -> str:
    """A second retrieval phrasing used once when the first pass misses.

    Adapted from `transform_query` in the corrective RAG reference: rewrite the
    question for retrieval instead of answering it.
    """
    terms = [word for word in question.replace("？", " ").split() if word]
    focus = " ".join(terms[:12]) if terms else question
    return f"{question} {focus} method experiment result limitation"


class QAService:
    def __init__(
        self,
        repository: ResearchRepository,
        index: PersistentIndex,
        model: ResearchModel | None,
    ) -> None:
        self.repository = repository
        self.index = index
        self.model = model

    async def answer(
        self,
        question: str,
        scope: list[DocumentScope],
        ctx: JobContext,
        conversation_id: UUID | None = None,
        *,
        history: list[str] | None = None,
        retrieval: RetrievalResult | None = None,
        question_id: UUID | None = None,
        phase: str = "initial",
        missing_evidence: list[str] | None = None,
        requirements=(), constraints=(),
        correction_query: str | None = None,
    ) -> EvidenceAnswer:
        """Answer from `retrieval`, or retrieve first when it is not supplied.

        Passing `retrieval` lets a corrective round answer from the passages the
        rewritten query actually found, instead of silently re-running the
        original query and discarding them.
        """
        question = (question or "").strip()
        question_id = question_id or uuid4()
        generation_id = str(uuid4())
        records: list[dict] = []
        parent_generation_id = None
        quote_repair = False
        retained_attempt_id = None

        def capture(payload: dict) -> None:
            output = payload.get("output")
            record = {
                "attempt_id": payload.get("attempt_id", str(uuid4())),
                "job_id": str(ctx.job_id), "question_id": str(question_id),
                "question": question, "phase": phase, "generation_id": generation_id,
                "parent_attempt_id": records[-1]["attempt_id"] if records else None,
                "kind": "quote_repair" if quote_repair else ("provider_retry" if records else "generation"),
                "parent_generation_id": parent_generation_id,
                "model_called": True, "raw_claims": None, "raw_citation_count": None,
                "raw_claim_records": None, "raw_citations": None,
                "kept_claims": 0, "kept_citations": 0, "failure": None,
                **{k: v for k, v in payload.items() if k != "output"},
                "retrieval": {"query": retrieval.query, "chunk_ids": [
                    p.chunk.id for p in retrieval.passages
                ], "requirement_context": {r.id:[p.chunk.id for p in retrieval.passages
                    if r.id in p.requirement_ids] for r in requirements}} if retrieval else None,
            }
            if isinstance(output, AnswerDraft):
                record.update(audit_draft(
                    output, retrieval.passages[:MAX_PASSAGES_IN_PROMPT], scope, self.repository,
                    complete_references=True,
                ))
            if isinstance(output, _QuoteChoices):
                record["raw_response"] = output.model_dump(mode="json")
            self.repository.save_qa_audit(record)
            records.append(record)

        def finish(answer: EvidenceAnswer, failure: AnswerFailure | None = None) -> EvidenceAnswer:
            if not records:
                capture({"kind": "not_called", "generation_id": None, "model_called": False})
            record = records[-1]
            record["failure"] = failure.model_dump() if failure else None
            record.update(retained_claims=len(answer.claims), retained_citations=len(answer.citations),
                          retained_attempt_id=retained_attempt_id or record["attempt_id"])
            self.repository.save_qa_audit(record)
            all_records = self.repository.qa_audits(job_id=ctx.job_id, question_id=question_id)
            return answer.model_copy(update={
                "job_id": ctx.job_id, "question_id": question_id,
                "attempt_id": record["attempt_id"],
                "attempt_ids": [r["attempt_id"] for r in all_records], "failure": failure,
            })

        def refuse(category: str, code: str, detail: str) -> EvidenceAnswer:
            return finish(EvidenceAnswer(missing_evidence=[detail or code]),
                          AnswerFailure(category=category, code=code, detail=detail))

        stage = "RETRIEVAL"
        try:
            ctx.require_time()
            if not question:
                return refuse("NO_EVIDENCE", "EMPTY_QUESTION", "问题为空")
            if not scope:
                return refuse("NO_EVIDENCE", "NO_SCOPE", "所选论文还没有可用的全文索引，请先导入 PDF")
            if self.model is None:
                return refuse("MODEL", "CHAT_MODEL_NOT_CONFIGURED", "未配置问答模型，无法生成带引用的回答")
            if phase == "correction":
                reservation = ctx.ledger.reserve_correction()
                ctx.ledger.settle(reservation)
            if retrieval is None:
                query = ((correction_query or corrective_query(question))
                         if phase == "correction" else question)
                retrieval = await self.index.retrieve(query, scope, ctx)
            if retrieval.status is RetrievalStatus.INDEX_NOT_READY:
                return refuse("RETRIEVAL", "INDEX_NOT_READY", "全文索引尚未就绪")
            if retrieval.status is RetrievalStatus.PROVIDER_FAILED:
                return refuse("RETRIEVAL", retrieval.error_code or "RETRIEVAL_FAILED",
                              f"检索服务不可用：{retrieval.error_code}")
            if not retrieval.passages:
                return refuse("NO_EVIDENCE", "NO_PASSAGES", "所选全文中没有检索到与该问题相关的段落")
            retrieval = self.index.expand_context(
                retrieval, MAX_PASSAGES_IN_PROMPT, requirements=requirements,
            )
            if not retrieval.passages:
                return refuse("NO_EVIDENCE", "NO_PASSAGES", "锁定范围内没有可用于回答的段落")
            stage = "MODEL"
            prior_calls = sum(r.get("model_called", False) for r in self.repository.qa_audits(
                job_id=ctx.job_id, question_id=question_id,
            ))
            observed_ctx = replace(
                ctx, model_attempt_observer=capture, structured_generation=True,
                allow_output_recovery=ctx.allow_output_recovery and prior_calls == 0,
            )
            selections = self._quote_options(retrieval, {"raw_citations": [
                {"valid": False, "passage": pi, "claim_ordinal": 0,
                 "citation_ordinal": pi, "reason": ""}
                for pi in range(min(len(retrieval.passages), MAX_PASSAGES_IN_PROMPT))
            ]}, generation_id)
            calls_before = ctx.ledger.usage.model_calls
            draft = await self._generate(
                question, retrieval, observed_ctx, history or [], missing_evidence or [],
                quote_selections=selections,
                **({"requirements": requirements, "constraints": constraints}
                   if requirements or constraints else {}),
            )
            if not records:
                capture({"output": draft})
            # Bind the provider's source choices to the actual returned reference positions.
            selections["references"] = [
                {"claim_ordinal": ci, "citation_ordinal": ri,
                 "prefix": f"@quote:{generation_id}:",
                 "sources": [sid for sid, source in selections["sources"].items()
                             if source["passage"] == ref.passage]}
                for ci, claim in enumerate(draft.claims)
                for ri, ref in enumerate(claim.citations) if ref.quote.startswith('@quote:')
            ]
            if selections["references"]:
                ctx.require_time()
            resolved, mappings = self._resolve_quotes(draft, retrieval, selections)
            if mappings:
                records[-1]["quote_selection"] = {
                    "options": selections, "resolved": mappings,
                    "reconstructed_draft": resolved.model_dump(mode="json"),
                    "strict_audit_input": "program_resolved_draft_not_provider_output",
                    "strict_audit": audit_draft(
                        resolved, retrieval.passages[:MAX_PASSAGES_IN_PROMPT], scope,
                        self.repository, complete_references=True,
                    ),
                    "semantic_support_verified": False,
                }
                self.repository.save_qa_audit(records[-1])
            draft = resolved
            audit = audit_draft(draft, retrieval.passages[:MAX_PASSAGES_IN_PROMPT], scope,
                                self.repository, complete_references=True)
            invalid = any(not ref["valid"] for ref in audit["raw_citations"])
            repair_failure = None
            retained_attempt_id = records[-1]["attempt_id"]
            if (invalid and self._quote_repair_safe(draft, retrieval, scope, audit)
                    and ctx.ledger.usage.model_calls - calls_before < 2
                    and sum(r.get("model_called", False) for r in self.repository.qa_audits(
                        job_id=ctx.job_id, question_id=question_id,
                    )) < 2):
                records[-1]["failure"] = AnswerFailure(
                    category="MODEL", code="CITATION_VALIDATION_FAILED",
                ).model_dump()
                self.repository.save_qa_audit(records[-1])
                parent_generation_id, generation_id = generation_id, str(uuid4())
                selections = self._quote_options(retrieval, audit, generation_id)
                quote_repair = True
                before_records = len(records)
                try:
                    ctx.require_time()
                    if any(not ref["sources"] for ref in selections["references"]):
                        raise ProviderFailed("CITATION_VALIDATION_FAILED", "NO_LEGAL_QUOTE_OPTIONS")
                    corrected = await self._generate(
                        question, retrieval,
                        replace(observed_ctx, allow_output_recovery=False),
                        history or [], missing_evidence or [],
                        requirements=requirements, constraints=constraints, quote_repair=draft,
                        quote_selections=selections,
                    )
                    if len(records) == before_records:
                        capture({"output": corrected})
                    selected = draft.model_copy(deep=True)
                    complete = len(corrected.choices) == len(selections["references"])
                    if complete:
                        for binding, marker in zip(selections["references"], corrected.choices, strict=True):
                            selected.claims[binding["claim_ordinal"]].citations[
                                binding["citation_ordinal"]
                            ].quote = marker
                    resolved, mappings = self._resolve_quotes(selected, retrieval, selections)
                    corrected_audit = audit_draft(
                        resolved, retrieval.passages[:MAX_PASSAGES_IN_PROMPT], scope,
                        self.repository, complete_references=True,
                    )
                    accepted = (complete and len(mappings) == len(selections["references"])
                            and self._quote_only(draft, selected, audit)
                            and self._quote_repair_safe(draft, retrieval, scope, audit)
                            and all(m["valid"] for m in mappings)
                            and self._quote_only(draft, resolved, audit)
                            and all(r["valid"] for r in corrected_audit["raw_citations"]))
                    records[-1]["quote_selection"] = {
                        "accepted": accepted, "options": selections, "resolved": mappings,
                        "strict_audit": corrected_audit,
                        "reconstructed_draft": resolved.model_dump(mode="json"),
                        "strict_audit_input": "program_resolved_draft_not_provider_output",
                        "semantic_support_verified": False,
                    }
                    self.repository.save_qa_audit(records[-1])
                    if accepted:
                        draft, invalid = resolved, False
                        retained_attempt_id = records[-1]["attempt_id"]
                    else:
                        repair_failure = AnswerFailure(
                            category="MODEL", code="CITATION_VALIDATION_FAILED",
                            detail="QUOTE_REPAIR_REJECTED",
                        )
                except (ProviderFailed, ProviderUnavailable, BudgetExhausted,
                        JobCancelled, asyncio.CancelledError) as error:
                    category, code = "MODEL", getattr(error, "code", "MODEL_FAILED")
                    if isinstance(error, BudgetExhausted):
                        category, code = "BUDGET", f"BUDGET_EXHAUSTED:{error.kind}"
                    elif isinstance(error, (JobCancelled, asyncio.CancelledError)):
                        category, code = "CANCELLED", "CANCELLED"
                    provider_failure = AnswerFailure(
                        category=category, code=code, detail=getattr(error, "detail", ""),
                    )
                    if len(records) == before_records:
                        capture({"model_called": False})
                    records[-1]["provider_failure"] = provider_failure.model_dump()
                    if isinstance(error, ProviderFailed) and code in {
                        "MODEL_OUTPUT_INVALID", "MODEL_OUTPUT_NOT_JSON",
                        "MODEL_OUTPUT_EMPTY", "MODEL_OUTPUT_TRUNCATED",
                    }:
                        code = "CITATION_VALIDATION_FAILED"
                    repair_failure = provider_failure.model_copy(update={"code": code})
            answer = validate_answer(self._to_answer(draft, retrieval, scope), scope, self.repository)
            failure = (AnswerFailure(category="NO_EVIDENCE", code="NO_SUPPORTED_CLAIMS")
                       if not answer.claims else None)
            if invalid:
                failure = repair_failure or AnswerFailure(
                    category="MODEL", code="CITATION_VALIDATION_FAILED",
                    detail="模型引用未能完整核对，相关主张已移除；这不是资料缺口，请重新提问",
                )
                answer.status = "PARTIAL"
                answer.missing_evidence = list(draft.missing_evidence)
                answer.completion = {
                    "complete": False, "missing_evidence": list(answer.missing_evidence),
                    "verification_errors": [failure.detail or failure.code],
                }
            return finish(answer, failure)
        except asyncio.CancelledError:
            refuse("CANCELLED", "CANCELLED", "任务已取消")
            raise
        except (ProviderFailed, ProviderUnavailable, BudgetExhausted, JobCancelled) as error:
            category = stage
            code = getattr(error, "code", "MODEL_FAILED")
            if isinstance(error, BudgetExhausted):
                category, code = "BUDGET", f"BUDGET_EXHAUSTED:{error.kind}"
            elif isinstance(error, JobCancelled):
                category, code = "CANCELLED", "CANCELLED"
            if (stage == "MODEL" and not records and isinstance(error, ProviderFailed)
                    and not isinstance(self.model, OpenAICompatibleResearchModel)):
                capture({})
            detail = getattr(error, "detail", "")
            return refuse(category, code, f"{code}：{detail}" if detail else code)

    async def _generate(
        self,
        question: str,
        retrieval: RetrievalResult,
        ctx: JobContext,
        history: list[str],
        missing_evidence: list[str] | None = None,
        requirements=(), constraints=(),
        quote_repair: AnswerDraft | None = None,
        quote_selections: dict | None = None,
    ) -> AnswerDraft | _QuoteChoices:
        """生成原始 draft；失败保持结构化异常，由调用方记录归属。"""
        passages = retrieval.passages[:MAX_PASSAGES_IN_PROMPT]
        blocks = []
        for pi, passage in enumerate(passages if quote_repair is None else ()):
            header = f"[{pi}] paper={passage.paper_id} page={passage.chunk.page}\n"
            if quote_selections and quote_selections.get("sources") and quote_repair is None:
                # Keep a readable excerpt before the escaped, byte-exact
                # selection map, including any unselectable source text.
                sources = {sid: source for sid, source in quote_selections["sources"].items()
                           if source["passage"] == pi}
                lead = passage.chunk.text
                blocks.append(header + lead + f"\nsection={passage.chunk.section}\n"
                              + f"quote prefix={quote_selections['prefix']}\n"
                              + json.dumps(sources, ensure_ascii=False))
            else:
                blocks.append(header + passage.chunk.text)
        context_text = "\n\n".join(blocks)
        if quote_repair is not None:
            context_text = "(Use source selections below.)"
        messages: list[dict] = [
            {
                "role": "system",
                # `ANSWER_INSTRUCTIONS` was defined but never sent, so the model
                # was only told to "quote verbatim" and never told to refuse.
                # It duly answered out-of-scope questions by paraphrasing
                # loosely related passages. The rules have to actually reach it.
                "content": ANSWER_INSTRUCTIONS + (
                    "\nFor quote-only recovery, rule 1 permits a supplied source-selection marker "
                    "as a choices entry instead of transcribing the verbatim fragment. "
                    "The program resolves that marker to exact source text before validation. "
                    "This exception applies only to the listed invalid references."
                    if quote_repair is not None else
                    "\nSelect citations using quote=the passage's quote prefix + a listed source ID "
                    "(e.g. @quote:<generation>:p0s0), and passage=that source's passage number. "
                    "The program resolves IDs to exact source text. Choose only fragments supporting "
                    "the claim; source location alone does not prove support. "
                    "Literal quotes remain subject to the same strict validation."
                ),
            }
        ]
        if history:
            recent = "\n".join(f"- {item}" for item in history[-4:])
            messages.append({"role": "user", "content": f"Earlier questions in this session:\n{recent}"})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"Answer requirements: {json.dumps([r.model_dump(mode='json') for r in requirements])}"
                    "\n"
                    f"Answer constraints (never add research goals): {list(constraints)}\n"
                    f"Unanswered parts to address: {missing_evidence or []}\n\n"
                    f"Passages:\n{context_text}\n\n"
                    "Answer with claims that quote these passages verbatim, or "
                    "return no claims if the passages do not answer the question."
                ),
            }
        )
        if quote_repair is not None:
            messages.append({"role": "user", "content": (
                "Correct only invalid quote strings by selecting a source fragment that supports "
                "the claim. Each choice is the reference's prefix followed by a listed source ID. "
                "Use only that reference's allowed sources; do not transcribe PDF text. "
                "A source location alone does not prove semantic support. "
                "Return only {\"choices\": [\"<marker>\", ...]}, with exactly one marker for every "
                "listed invalid reference in the given order. Never return an AnswerDraft.\n"
                "Quote selection options:\n" + json.dumps(quote_selections, ensure_ascii=False)
                + "\nOriginal AnswerDraft:\n"
                + quote_repair.model_dump_json()
            )})
        schema = _QuoteChoices if quote_repair is not None else AnswerDraft
        result = await self.model.generate(messages, schema, ctx)
        if not isinstance(result.output, schema):
            raise ProviderFailed("MODEL_OUTPUT_INVALID", f"非预期结构：{type(result.output).__name__}")
        return result.output

    @staticmethod
    def _quote_options(retrieval, audit, generation_id) -> dict:
        """Bounded literal sentence/windows with exact selection offsets."""
        sources, references = {}, []
        for ref in audit["raw_citations"]:
            if ref["valid"]:
                continue
            pi = ref["passage"]
            passage = retrieval.passages[pi]
            chunk = passage.chunk
            if not any(s["passage"] == pi for s in sources.values()):
                spans = []
                # Blank lines delimit paragraphs; windows never cross those boundaries.
                for paragraph in re.finditer(r'\S(?:.*?\S)?(?=\s*(?:\n[ \t]*\n|\Z))', chunk.text, re.S):
                    start = paragraph.start()
                    boundaries = [m.end() for m in re.finditer(
                        r'[.!?。！？](?=\s|$)', paragraph.group(),
                    )]
                    for stop in [*(paragraph.start() + b for b in boundaries), paragraph.end()]:
                        while start < stop:
                            end = min(start + 600, stop)
                            text = chunk.text[start:end]
                            left = start + len(text) - len(text.lstrip())
                            right = end - len(text) + len(text.rstrip())
                            text = chunk.text[left:right]
                            if (len(''.join(text.split())) >= 8
                                    and QAService._unique_quote_span(chunk.text, text, left, right)):
                                spans.append((left, right))
                            start = end
                            if len(spans) == 24:
                                break
                        if len(spans) == 24:
                            break
                    if len(spans) == 24:
                        break
                for si, (start, end) in enumerate(spans):
                    sources[f'p{pi}s{si}'] = {
                        "passage": pi, "text": chunk.text[start:end],
                        "span_start": chunk.span_start + start, "span_end": chunk.span_start + end,
                        "chunk_id": chunk.id, "index_id": str(chunk.index_id),
                        "document_id": str(passage.document_id), "paper_id": str(passage.paper_id),
                        "page": chunk.page,
                    }
            ci, ri = ref["claim_ordinal"], ref["citation_ordinal"]
            references.append({
                "claim_ordinal": ci, "citation_ordinal": ri,
                "prefix": f'@quote:{generation_id}:c{ci}:r{ri}:p{pi}:',
                "sources": [key for key, source in sources.items() if source["passage"] == pi
                            and (ref["reason"] != "QUOTE_TOO_SHORT"
                                 or locate_span(source["text"], ref["quote"]) is not None)],
            })
        return {"prefix": f"@quote:{generation_id}:", "sources": sources, "references": references}

    @staticmethod
    def _unique_quote_span(text, quote, start, end):
        # Also reject repeated whitespace-equivalent occurrences, including overlaps.
        pattern = r'\s+'.join(re.escape(word) for word in quote.split())
        return (bool(pattern) and locate_span(text, quote) == (start, end)
                and [m.span(1) for m in re.finditer(f'(?=({pattern}))', text)] == [(start, end)])

    @staticmethod
    def _resolve_quotes(corrected, retrieval, selections):
        """Resolve only exact current reference-bound IDs; keep provider output untouched."""
        resolved, mappings = corrected.model_copy(deep=True), []
        allowed = {(r["claim_ordinal"], r["citation_ordinal"]): r
                   for r in selections["references"]}
        for ci, claim in enumerate(resolved.claims):
            for ri, ref in enumerate(claim.citations):
                if not ref.quote.startswith('@quote:'):
                    continue
                marker = ref.quote
                binding = allowed.get((ci, ri))
                source_id = marker.removeprefix(binding["prefix"]) if binding else None
                source = selections["sources"].get(source_id)
                valid = bool(binding and marker.startswith(binding["prefix"])
                             and source_id in binding["sources"] and source
                             and ref.passage == source["passage"])
                if valid:
                    passage = retrieval.passages[ref.passage]
                    chunk = passage.chunk
                    start = source["span_start"] - chunk.span_start
                    end = source["span_end"] - chunk.span_start
                    valid = (chunk.id == source["chunk_id"]
                             and str(chunk.index_id) == source["index_id"]
                             and str(passage.document_id) == source["document_id"]
                             and str(passage.paper_id) == source["paper_id"]
                             and chunk.page == source["page"]
                             and 0 <= start < end <= len(chunk.text)
                             and chunk.text[start:end] == source["text"]
                             and QAService._unique_quote_span(chunk.text, source["text"], start, end))
                mappings.append({"marker": marker, "claim_ordinal": ci, "citation_ordinal": ri,
                                 "valid": valid, **(source if valid else {})})
                if valid:
                    ref.quote = source["text"]
        return resolved, mappings

    def _quote_repair_safe(self, draft, retrieval, scope, audit) -> bool:
        passages = retrieval.passages[:MAX_PASSAGES_IN_PROMPT]
        if any(ref.quote.startswith('@quote:') for claim in draft.claims for ref in claim.citations):
            return False
        if any(not claim.text.strip() or not claim.citations for claim in draft.claims):
            return False
        if any(ref["reason"] not in {"", "QUOTE_NOT_IN_SPAN", "QUOTE_TOO_SHORT", "QUOTE_TOO_LONG"}
               for ref in audit["raw_citations"]):
            return False
        for claim in draft.claims:
            for ref in claim.citations:
                if not 0 <= ref.passage < len(passages):
                    return False
                passage = passages[ref.passage]
                chunk = self.repository.chunk(passage.chunk.id)
                page = self.repository.page(passage.document_id, passage.chunk.page)
                if (chunk != passage.chunk or page is None
                        or page.normalized_text[chunk.span_start:chunk.span_end] != chunk.text
                        or self.repository.index_owner(chunk.index_id)
                        != (passage.document_id, passage.paper_id)
                        or not any(s.index_id == chunk.index_id and s.document_id == passage.document_id
                                   for s in scope)):
                    return False
        return True

    @staticmethod
    def _quote_only(original: AnswerDraft, corrected: AnswerDraft, audit: dict) -> bool:
        for ref in audit["raw_citations"]:
            if ref["valid"]:
                ci, ri = ref["claim_ordinal"], ref["citation_ordinal"]
                if (ci >= len(corrected.claims) or ri >= len(corrected.claims[ci].citations)
                        or corrected.claims[ci].citations[ri].quote != ref["quote"]):
                    return False
        left, right = original.model_dump(), corrected.model_dump()
        for data in (left, right):
            for claim in data["claims"]:
                for ref in claim["citations"]:
                    ref["quote"] = ""
        return left == right

    def _to_answer(
        self, draft: AnswerDraft, retrieval: RetrievalResult, scope: list[DocumentScope],
    ) -> EvidenceAnswer:

        passages = retrieval.passages[:MAX_PASSAGES_IN_PROMPT]
        claims = []
        citations = []
        for claim_draft in draft.claims:
            text = claim_draft.text.strip()
            if not text:
                continue
            groups = [
                citations_from_passage(
                    passages[ref.passage], quoted_span=ref.quote,
                    scope=scope, repository=self.repository,
                ) if ref.passage < len(passages) else []
                for ref in claim_draft.citations
            ]
            # Every original reference is required for the whole proposed claim.
            expanded = [citation for group in groups for citation in group] if all(groups) else []
            citations.extend(expanded)
            citation_ids = [citation.id for citation in expanded]
            claims.append(
                Claim(
                    text=text,
                    kind=claim_draft.kind,
                    citation_ids=citation_ids,
                )
            )
        return EvidenceAnswer(
            status="PARTIAL" if draft.missing_evidence else "ANSWERED",
            claims=claims,
            citations=citations,
            missing_evidence=list(draft.missing_evidence),
            basis=self._basis(citations),
        )

    @staticmethod
    def _basis(citations: list) -> AnswerBasis:
        kinds = {citation.source_kind for citation in citations}
        if kinds == {SourceKind.PAGE_IMAGE}:
            return AnswerBasis.PAGE_IMAGE
        if SourceKind.PAGE_IMAGE in kinds and SourceKind.TEXT_CHUNK in kinds:
            return AnswerBasis.MIXED
        return AnswerBasis.FULL_TEXT

    async def answer_with_correction(
        self,
        question: str,
        scope: list[DocumentScope],
        ctx: JobContext,
        *,
        history: list[str] | None = None,
        retrieval: RetrievalResult | None = None,
        question_id: UUID | None = None,
        phase: str = "initial",
        missing_evidence: list[str] | None = None,
        requirements=(), constraints=(),
        correct_partial: bool = False,
    ) -> EvidenceAnswer:
        """Answer, and if the evidence was insufficient try one corrective retrieval."""
        answer = await self.answer(
            question, scope, ctx, conversation_id=None, history=history, retrieval=retrieval,
            question_id=question_id, phase=phase, missing_evidence=missing_evidence,
            requirements=requirements, constraints=constraints,
        )
        # Quote recovery already used the bounded second call; retain genuine gaps
        # without turning the format round into another retrieval/generation.
        attempts = self.repository.qa_audits(job_id=ctx.job_id, question_id=answer.question_id)
        if (any(record.get("kind") == "quote_repair" for record in attempts)
                or sum(record.get("model_called", False) for record in attempts) >= 2):
            return answer
        gaps = [gap.strip() for gap in answer.missing_evidence if gap.strip()]
        partial = (correct_partial and answer.status == "PARTIAL" and bool(answer.claims)
                   and bool(gaps) and answer.failure is None
                   and not answer.completion.get("verification_errors"))
        if ((answer.status != "INSUFFICIENT_EVIDENCE" and not partial)
                or not scope or not question.strip()
                or phase == "correction"
                or answer.completion.get("verification_errors")
                or (answer.failure and answer.failure.category != "NO_EVIDENCE")):
            return answer
        second = await self.answer(
            question, scope, ctx, history=history,
            question_id=answer.question_id, phase="correction",
            missing_evidence=gaps if partial else missing_evidence,
            requirements=requirements, constraints=constraints,
            correction_query=(f"{question}\nMissing evidence: " + " ; ".join(gaps)[:1600])
            if partial else None,
        )
        if partial:
            # Each round has already validated its own claims against the pinned scope.
            # Successful supplementation replaces old gaps; a failed round cannot clear them.
            failed = second.failure is not None or not second.claims
            missing = list(dict.fromkeys([
                *(answer.missing_evidence if failed else []), *second.missing_evidence,
            ]))
            return second.model_copy(update={
                "status": "PARTIAL" if failed or missing else "ANSWERED",
                "claims": [*answer.claims, *second.claims],
                "citations": [*answer.citations, *second.citations],
                "missing_evidence": missing,
                "basis": self._basis([*answer.citations, *second.citations]),
                "completion": {**second.completion, "complete": not failed and not missing,
                               "missing_evidence": missing},
            })
        if second.status == "INSUFFICIENT_EVIDENCE":
            combined = list(dict.fromkeys([*answer.missing_evidence, *second.missing_evidence]))
            if second.failure and second.failure.category == "BUDGET":
                combined.append("纠错重试未完成（预算已用尽），保留首次检索结果")
            return second.model_copy(update={"missing_evidence": combined})
        return second


def model_unavailable_reason(model: ResearchModel | None) -> str | None:
    return None if model is not None else "CHAT_MODEL_NOT_CONFIGURED"


__all__ = [
    "ANSWER_INSTRUCTIONS",
    "AnswerDraft",
    "CitationDraft",
    "ClaimDraft",
    "QAService",
    "corrective_query",
    "model_unavailable_reason",
]
