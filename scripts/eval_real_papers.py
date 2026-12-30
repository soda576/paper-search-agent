"""Small-sample evaluation on *real* papers with the *real* model stack.

This is the one script that does not use the deterministic test fakes for the
model path: embeddings come from the configured local Qwen3-Embedding service
and answers come from the configured DeepSeek-compatible chat model. Only the
PDFs are local files, taken from the user's own paper library.

Measurement rules, stated explicitly because the previous version mixed them:

* one generation per question — a question is asked exactly once; if a
  repetition is requested it is counted and every sample is kept, never
  overwritten;
* ``raw_citation_pass`` — of the citations the *model* produced, how many
  survive validation. This is the honest denominator for "did the model quote
  correctly", and it is reported separately from ...
* ``kept_citation_localised`` — of the citations that *survived* filtering, how
  many can be located verbatim on the cited page by this script's own
  independent check. A previous report quoted this number (78/78) as if it
  were citation accuracy; it is a localisation rate over an already-filtered
  set and is labelled as such here;
* ``claims_supported`` — claims whose citation exists *and* is semantically
  consistent with the claim. Determined by a separate review pass, not by the
  location check, and reported as its own number;
* refusal — correct only when the system returned zero claims. An error, a
  budget stop or a provider failure is never counted as a correct refusal;
* cost — per phase (indexing, diagnostic retrieval, answering, correction,
  retry, report). The question-phase ledger is not the whole run's cost.

Nothing is written into the project's own database: the repository lives in a
temporary directory and the PDFs are copied into an isolated storage dir.

Nothing is written into the project's own database: the repository lives in a
temporary directory and the PDFs are copied into an isolated storage dir.

    PAPER_SEARCH_KEY_FILE=data/runtime.env \\
      .venv/bin/python scripts/eval_real_papers.py
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import pathlib
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from uuid import uuid4

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from paper_search.config import Settings
from paper_search.models import PaperCandidate
from paper_search.research.budget import BudgetExhausted, BudgetLedger, JobContext
from paper_search.research.catalog import trusted_aliases
from paper_search.research.evidence import validate_citation
from paper_search.research.models import ClaimKind, ResearchBudget
from paper_search.research.repository import ResearchRepository
from paper_search.research.wiring import build_research_services

DEFAULT_LIBRARY = "data/papers"

# Five real papers from the user's own library, chosen because they sit closest
# to the user's research direction (multimodal / speech-text depression
# recognition, retrieval augmentation, trustworthy estimation).
SAMPLE_PAPERS = [
    {
        "key": "speecht-rag",
        "glob": "08_大模型与检索增强/SpeechT-RAG*.pdf",
        "title": "SpeechT-RAG: Reliable Depression Detection in LLMs with "
        "Retrieval-Augmented Generation Using Speech Timing Information",
        "year": 2025,
        "venue": "arXiv",
    },
    {
        "key": "rag-multimodal",
        "glob": "08_大模型与检索增强/Retrieval-Augmented_Multimodal_Depression_Detection.pdf",
        "title": "Retrieval-Augmented Multimodal Depression Detection",
        "year": 2025,
        "venue": "arXiv",
    },
    {
        "key": "evidep",
        "glob": "05_表示解耦_互信息与对比学习/EviDep*.pdf",
        "title": "EviDep: Trustworthy Multimodal Depression Estimation via "
        "Disentangled Evidential Learning",
        "year": 2024,
        "venue": "arXiv",
    },
    {
        "key": "idrl",
        "glob": "05_表示解耦_互信息与对比学习/IDRL*.pdf",
        "title": "IDRL: An Individual-Aware Multimodal Depression-Related "
        "Representation Learning Framework for Depression Diagnosis",
        "year": 2024,
        "venue": "arXiv",
    },
    {
        "key": "mllm-dr",
        "glob": "08_大模型与检索增强/2025_MLlm-DR*.pdf",
        "title": "MLlm-DR: Towards Explainable Depression Recognition with "
        "MultiModal Large Language Models",
        "year": 2025,
        "venue": "arXiv",
    },
]

# Ten questions: eight answerable from these five papers, two deliberately
# outside their scope so refusal behaviour is measured too.
QUESTIONS = [
    {
        "q": "这篇论文的检索增强模块具体检索什么内容？",
        "expect": "rag-multimodal",
        "kind": "method",
    },
    {
        "q": "SpeechT-RAG 用了哪类语音特征来辅助抑郁检测？",
        "expect": "speecht-rag",
        "kind": "method",
    },
    {
        "q": "EviDep 如何量化预测的不确定性？",
        "expect": "evidep",
        "kind": "method",
    },
    {
        "q": "IDRL 里的 individual-aware 是怎么实现的？",
        "expect": "idrl",
        "kind": "method",
    },
    {
        "q": "MLlm-DR 如何让大模型的抑郁识别结果具备可解释性？",
        "expect": "mllm-dr",
        "kind": "method",
    },
    {
        "q": "这些论文在 DAIC-WOZ 或 E-DAIC 上报告的 F1 或 MAE 指标大概是多少？",
        "expect": None,
        "kind": "metric",
    },
    {
        "q": "作者自己陈述了哪些局限性？",
        "expect": None,
        "kind": "limitation",
    },
    {
        "q": "Which datasets are used for the depression estimation experiments?",
        "expect": None,
        "kind": "dataset-en",
    },
    {
        # Verified against the PDF: MLlm-DR p14 Table 7 reports trainable
        # params, GPU memory and training time. This was originally filed as an
        # out-of-scope question and wrongly counted as a refusal failure; the
        # paper really does answer it.
        "q": "How much compute and GPU memory does the training require?",
        "expect": "mllm-dr",
        "kind": "cost-en",
    },
    {
        "q": "量子计算在抑郁识别中的应用是什么？",
        "expect": None,
        "kind": "out-of-scope",
    },
    {
        "q": "What is the quantum speedup for BERT fine-tuning on this task?",
        "expect": None,
        "kind": "out-of-scope-en",
    },
]


# The hold-out set. These questions were written *after* the development set
# had already been used to find and fix defects, and no real model call had
# been made with them before they were frozen. `gold_page` / `gold_span` were
# copied by hand from the PDFs, not taken from any model output, so they can
# be used to check semantic support rather than only citation location.
#
# See docs/research/holdout-questions.md for the full annotation and the manual
# verification table.
HOLDOUT_QUESTIONS = [
    {
        "q": "IDRL 在 AVEC-2014 上报告的 BDI 分数预测用什么评估指标？",
        "expect": "idrl",
        "kind": "metric",
        "gold_page": 6,
        "gold_span": "For AVEC- 2014, we report MAE and RMSE for BDI score prediction.",
        "key_facts": ["MAE", "RMSE", "BDI"],
    },
    {
        "q": "IDRL 完整模型在 AVEC-2014 消融表里的 MAE 和 RMSE 是多少？",
        "expect": "idrl",
        "kind": "metric",
        "gold_page": 8,
        "gold_span": "IDRL (Baseline+DRD+IAF) 5.83/7.34",
        "key_facts": ["5.83", "7.34"],
    },
    {
        "q": "SpeechT-RAG 的实验用了哪个数据集，包含多少条访谈录音？",
        "expect": "speecht-rag",
        "kind": "dataset",
        "gold_page": 6,
        "gold_span": "It comprises 189 recordings of clinical interviews",
        "key_facts": ["DAIC-WOZ", "189"],
    },
    {
        "q": "SpeechT-RAG 的作者自己声明的核心局限是什么？",
        "expect": "speecht-rag",
        "kind": "limitation",
        "gold_page": 9,
        "gold_span": "A key limitation of our study is its reliance on the DAIC-WOZ dataset.",
        "key_facts": ["DAIC-WOZ"],
    },
    {
        "q": "MLlm-DR 的作者在 Limitations 一节提出了哪些风险？",
        "expect": "mllm-dr",
        "kind": "limitation",
        "gold_page": 16,
        "gold_span": "which may raise potential ethical and privacy concerns",
        "key_facts": ["ethical", "privacy"],
    },
    {
        "q": "EviDep 用什么概率分布来联合量化不确定性与抑郁严重程度？",
        "expect": "evidep",
        "kind": "method",
        "gold_page": 1,
        "gold_span": "via a Normal-Inverse-Gamma distribution",
        "key_facts": ["Normal-Inverse-Gamma"],
    },
    {
        "q": "IDRL 的实验在哪种 GPU 上进行？",
        "expect": "idrl",
        "kind": "setup",
        "gold_page": 6,
        "gold_span": "All experiments are conducted in PyTorch on a single NVIDIA RTX A30 GPU.",
        "key_facts": ["RTX A30"],
    },
    {
        "q": "这几篇论文里，哪些在 E-DAIC-WOZ 上做过实验？",
        "expect": None,
        "kind": "cross-paper",
        "gold_page": None,
        "gold_span": None,
        "key_facts": ["E-DAIC-WOZ"],
    },
    {
        # Originally filed as a no-answer question. That was wrong: MLlm-DR
        # p7 states "CMDC: A Chinese dataset containing 78 samples", so the
        # corpus really does include Chinese clinical data. The model answered
        # correctly and the annotation was the error.
        "q": "这些论文使用了大规模中文临床语料吗？CMDC 是中文数据集吗？",
        "expect": "mllm-dr",
        "kind": "dataset",
        "gold_page": 7,
        "gold_span": "CMDC: A Chinese dataset containing 78 samples",
        "key_facts": ["Chinese", "78"],
    },
    {
        "q": "这些论文的作者是否公开了他们的完整训练代码和预训练权重？",
        "expect": None,
        "kind": "no-answer",
        "gold_page": None,
        "gold_span": None,
        "key_facts": [],
    },
    {
        "q": "What is the effect size of the drug mentioned in the DAIC-WOZ interviews?",
        "expect": None,
        "kind": "no-answer-en",
        "gold_page": None,
        "gold_span": None,
        "key_facts": [],
    },
]


@dataclass
class CitationRecord:
    """One citation, kept in full so the run can be re-checked offline."""

    paper_key: str
    document_id: str
    index_id: str
    chunk_id: str | None
    page: int
    span_start: int | None
    span_end: int | None
    quoted_span: str
    claim_text: str
    pipeline_valid: bool
    pipeline_reason: str
    independently_located: bool
    dropped_claims: list[str] = field(default_factory=list)


@dataclass
class CaseResult:
    question: str
    kind: str
    expect: str | None
    status: str = ""
    claims: int = 0
    citations: int = 0
    grounded: int = 0
    ungrounded: list[str] = field(default_factory=list)
    cited_papers: list[str] = field(default_factory=list)
    cited_pages: list[int] = field(default_factory=list)
    top_hit_paper: str | None = None
    elapsed_s: float = 0.0
    claim_kinds: dict[str, int] = field(default_factory=dict)
    text: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    # --- audit material, kept so nothing has to be re-run to be inspected ---
    raw_draft: dict | None = None
    citation_records: list[dict] = field(default_factory=list)
    removed_claims: list[dict] = field(default_factory=list)
    recalled_passages: list[dict] = field(default_factory=list)
    phase_usage: dict[str, dict] = field(default_factory=dict)
    repetitions: list[dict] = field(default_factory=list)
    failure: str | None = None
    failure_info: dict | None = None
    job_id: str | None = None
    question_id: str | None = None
    attempt_records: list[dict] = field(default_factory=list)
    final_audit: dict = field(default_factory=dict)
    all_audits: dict = field(default_factory=dict)
    # The model's own citation count before validation removed any. The
    # difference is what the pipeline dropped, so "how often did the model
    # quote correctly" can be answered separately from "how many quotes
    # survived".
    raw_citations: int = 0
    raw_citations_total: int | None = None
    raw_claims: int | None = None
    kept_claims: int = 0
    attempt_id: str = ""
    audit_missing: bool = False
    dropped_citations: list[dict] = field(default_factory=list)
    gap_messages: list[str] = field(default_factory=list)
    # Hold-out only: what a human marked as the correct answer, so semantic
    # support can be checked instead of merely assumed.
    gold_page: int | None = None
    gold_span: str | None = None
    key_facts: list[str] = field(default_factory=list)
    gold_page_hit: bool | None = None
    gold_span_located: bool | None = None
    key_facts_covered: list[str] = field(default_factory=list)
    key_facts_missing: list[str] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        """A run that never produced an answer: not a refusal, not a success."""
        return bool(self.failure_info and self.failure_info.get("category") != "NO_EVIDENCE") or (
            self.status.startswith(("ERROR", "BUDGET_EXHAUSTED", "PROVIDER_", "CANCELLED"))
        )

    @property
    def citation_pass_rate(self) -> float:
        return 1.0 if not self.citations else self.grounded / self.citations


def _usage_snapshot(ledger) -> dict:
    """Snapshot the ledger so each phase can be accounted separately."""
    usage = ledger.snapshot()
    return {
        "http_requests": usage.http_requests,
        "model_calls": usage.model_calls,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "api_calls": usage.api_calls,
        "corrections": usage.corrections,
    }


def _usage_delta(before: dict, after: dict) -> dict:
    return {key: after.get(key, 0) - before.get(key, 0) for key in before}


async def _run_question(services, repository, scope, item, args, key_by_paper_id) -> CaseResult:
    """Ask one question exactly once and record everything needed to audit it.

    A single generation per question. When `args.repetitions` is greater than
    one the extra samples are kept side by side in `case.repetitions`; the
    first sample is never overwritten.
    """
    from paper_search.research.budget import JobCancelled
    from paper_search.research.providers import ProviderFailed
    from paper_search.research.repository import redact_audit

    case = CaseResult(question=item["q"], kind=item["kind"], expect=item["expect"])
    case.gold_page = item.get("gold_page")
    case.gold_span = item.get("gold_span")
    case.key_facts = list(item.get("key_facts") or ())
    index = services["index"]
    qa = services["qa"]

    # --- phase 1: diagnostic retrieval (its own cost) ---------------------
    ledger = BudgetLedger(
        ResearchBudget(max_model_tokens=4_000_000, max_http_requests=2000),
        monotonic=time.monotonic,
    )
    retrieval_ctx = JobContext(
        job_id=uuid4(), ledger=ledger, deadline=ledger.now() + ledger.budget.max_elapsed_ms / 1000,
    )
    before = _usage_snapshot(ledger)
    started = time.time()
    try:
        retrieval = await index.retrieve(item["q"], scope, retrieval_ctx, top_k=args.top_k)
    except Exception as error:  # noqa: BLE001
        category, code = "RETRIEVAL", getattr(error, "code", "RETRIEVAL_FAILED")
        if isinstance(error, BudgetExhausted):
            category, code = "BUDGET", f"BUDGET_EXHAUSTED:{error.kind}"
        elif isinstance(error, JobCancelled):
            category, code = "CANCELLED", "CANCELLED"
        case.status = "ERROR"
        case.failure_info = redact_audit({"category": category, "code": code, "detail": str(error)})
        case.failure = code
        case.audit_missing = True
        case.elapsed_s = time.time() - started
        return case
    finally:
        case.phase_usage["diagnostic_retrieval"] = _usage_delta(before, _usage_snapshot(ledger))
    if retrieval.passages:
        case.top_hit_paper = key_by_paper_id.get(str(retrieval.passages[0].paper_id))
    # The recalled passages are saved verbatim: without them the retrieval
    # quality cannot be reviewed after the temporary database is gone.
    case.recalled_passages = [
        {
            "rank": position,
            "paper": key_by_paper_id.get(str(item_.paper_id)),
            "page": item_.chunk.page,
            "chunk_id": item_.chunk.id,
            "vector_rank": item_.vector_rank,
            "vector_score": item_.vector_score,
            "keyword_rank": item_.keyword_rank,
            "text": item_.chunk.text[:400],
        }
        for position, item_ in enumerate(retrieval.passages)
    ]

    # --- phase 2: one answering run ---------------------------------------
    answer_ledger = BudgetLedger(
        ResearchBudget(
            max_model_calls=40,
            max_http_requests=200,
            max_model_tokens=4_000_000,
            max_elapsed_ms=1_800_000,
            max_corrections=3,
        ),
        monotonic=time.monotonic,
    )
    ctx = JobContext(
        job_id=uuid4(), ledger=answer_ledger,
        deadline=answer_ledger.now() + answer_ledger.budget.max_elapsed_ms / 1000,
    )
    before = _usage_snapshot(answer_ledger)
    started = time.time()
    try:
        answer = await qa.answer_with_correction(item["q"], scope, ctx)
    except BudgetExhausted as error:
        case.status = f"BUDGET_EXHAUSTED:{error.kind}"
        case.failure = f"预算耗尽：{error.kind}"
        case.elapsed_s = time.time() - started
        case.phase_usage["answering"] = _usage_delta(before, _usage_snapshot(answer_ledger))
        return case
    except ProviderFailed as error:
        case.status = "PROVIDER_FAILED"
        case.failure = f"模型失败：{getattr(error, 'code', error)}"
        case.elapsed_s = time.time() - started
        case.phase_usage["answering"] = _usage_delta(before, _usage_snapshot(answer_ledger))
        return case
    except Exception as error:  # noqa: BLE001 - one question must not stop the run
        case.status = f"ERROR:{type(error).__name__}"
        case.failure = str(error)[:300]
        case.elapsed_s = time.time() - started
        case.phase_usage["answering"] = _usage_delta(before, _usage_snapshot(answer_ledger))
        return case
    case.elapsed_s = time.time() - started
    usage_after = _usage_snapshot(answer_ledger)
    case.phase_usage["answering"] = _usage_delta(before, usage_after)
    if ctx.ledger.usage.corrections:
        case.phase_usage["correction"] = {"corrections": ctx.ledger.usage.corrections}

    case.status = answer.status
    case.failure_info = answer.failure.model_dump() if answer.failure else None
    if case.failed:
        case.failure = answer.failure.code
    case.job_id = str(answer.job_id) if answer.job_id else None
    case.question_id = str(answer.question_id) if answer.question_id else None
    case.claims = len(answer.claims)
    case.citations = len(answer.citations)
    case.missing = list(answer.missing_evidence)
    case.text = [claim.text for claim in answer.claims]
    for kind in ClaimKind:
        n = sum(1 for claim in answer.claims if claim.kind == kind)
        if n:
            case.claim_kinds[kind.value] = n
    if ctx.blocked_reasons:
        case.missing.extend(ctx.blocked_reasons)

    # --- per-citation audit, with every field kept -------------------------
    claim_text_by_id = {str(claim.id): claim.text for claim in answer.claims}
    for citation in answer.citations:
        case.cited_papers.append(key_by_paper_id.get(str(citation.paper_id), "?"))
        case.cited_pages.append(citation.page)
        checked, reason = validate_citation(citation, scope, repository)
        page = repository.page(citation.document_id, citation.page)
        quote = citation.quoted_span or ""
        located = _independent_contains(page.normalized_text if page else "", quote)
        if located:
            case.grounded += 1
        else:
            case.ungrounded.append(
                f"p{citation.page}: {reason or '独立回查未在该页逐字命中'}"
            )
        # Which claims depend on this citation.
        linked = [
            claim.text
            for claim in answer.claims
            if str(citation.id) in {str(value) for value in claim.citation_ids}
        ]
        case.citation_records.append(
            {
                "paper": key_by_paper_id.get(str(citation.paper_id), "?"),
                "document_id": str(citation.document_id),
                "index_id": str(citation.index_id),
                "chunk_id": citation.chunk_id,
                "page": citation.page,
                "span_start": citation.span_start,
                "span_end": citation.span_end,
                "quoted_span": quote,
                "pipeline_valid": checked is not None,
                "pipeline_reason": reason,
                "independently_located": located,
                "claims": linked,
            }
        )
    del claim_text_by_id

    # --- hold-out grading: did the answer reach the marked evidence? ------
    # Location alone does not prove the answer is right, so the hold-out set
    # carries a hand-marked page, span and key facts. This checks that the
    # cited page is the expected one, that the expected span is actually inside
    # the cited page, and that the answer text carries the key numbers. It
    # still does not judge semantics; that column is filled in by a human.
    if case.gold_page is not None:
        case.gold_page_hit = case.gold_page in case.cited_pages
        if case.gold_span:
            # Is the marked span present on any page the answer actually cited?
            case.gold_span_located = any(
                _independent_contains(
                    (repository.page(record["document_id"], record["page"]).normalized_text
                     if repository.page(record["document_id"], record["page"]) else ""),
                    case.gold_span,
                )
                for record in case.citation_records
            )
        answer_text = " ".join(case.text)
        for fact in case.key_facts:
            if fact.casefold() in answer_text.casefold():
                case.key_facts_covered.append(fact)
            else:
                case.key_facts_missing.append(fact)

    # --- what the model produced before filtering --------------------------
    # Taken from the audit the QA service recorded for this attempt, not
    # inferred. The previous version estimated the raw total from the
    # removed-*claim* count, which is a different thing: a claim that keeps one
    # of its two citations loses a citation while no claim is removed at all.
    audit = repository.qa_audit(answer.attempt_id) if answer.attempt_id else None
    case.attempt_records = repository.qa_audits(job_id=answer.job_id, question_id=answer.question_id)
    case.final_audit = audit_metrics([audit] if audit else [])
    case.all_audits = audit_metrics(case.attempt_records)
    if audit is not None:
        case.raw_citations_total = audit["raw_citation_count"]
        case.raw_citations = audit["kept_citations"]
        case.raw_claims = audit["raw_claims"]
        case.kept_claims = audit["kept_claims"]
        case.attempt_id = audit["attempt_id"]
        case.raw_draft = audit.get("raw_response")
        case.removed_claims = list(audit.get("removed_claims") or [])
        case.dropped_citations = list(audit.get("dropped_citations") or [])
    else:
        case.audit_missing = True
    for line in case.missing:
        if "主张因引用无法核对到原文而移除" in line:
            case.gap_messages.append(line)

    # --- optional extra samples, kept separately --------------------------
    for repetition in range(1, max(1, args.repetitions)):
        rep_ledger = BudgetLedger(
            ResearchBudget(
                max_model_calls=40,
                max_http_requests=200,
                max_model_tokens=4_000_000,
                max_elapsed_ms=1_800_000,
            ),
            monotonic=time.monotonic,
        )
        rep_ctx = JobContext(
            job_id=uuid4(), ledger=rep_ledger,
            deadline=rep_ledger.now() + rep_ledger.budget.max_elapsed_ms / 1000,
        )
        rep_before = _usage_snapshot(rep_ledger)
        try:
            extra = await qa.answer(item["q"], scope, rep_ctx)
            case.repetitions.append(
                {
                    "index": repetition,
                    "status": extra.status,
                    "claims": [claim.text for claim in extra.claims],
                    "citations": len(extra.citations),
                    "usage": _usage_delta(rep_before, _usage_snapshot(rep_ledger)),
                }
            )
        except Exception as error:  # noqa: BLE001
            case.repetitions.append(
                {
                    "index": repetition,
                    "status": f"ERROR:{type(error).__name__}",
                    "error": str(error)[:200],
                    "usage": _usage_delta(rep_before, _usage_snapshot(rep_ledger)),
                }
            )
    return case



# Long gold spans are named so the table stays readable and each one is still a
# single verbatim string copied from the PDF.
_SPAN_N1 = (
    "directly estimates the parameters of the Normal-Inverse-Gamma (NIG) "
    "distribution (\u03b4,\u03b3,\u03b1,\u03b2) to jointly predict the depression "
    "score (\u03b4) and quantify its associated predictive uncertainties"
)
_SPAN_N2 = (
    "directly estimates the parameters of the Normal-Inverse-Gamma (NIG) "
    "distribution (\u03b4,\u03b3,\u03b1,\u03b2)"
)
_SPAN_N5 = (
    "use LLaMA-3-8B [42] as the base model with fine-tuning and functional "
    "extensions, and GPT-4o [2] to construct the training datasets"
)
_SPAN_N6 = (
    "Concordance Correlation Coefficient (CCC), as shown in the Equation 4, "
    "Root Mean Squared Error (RMSE), and Mean Absolute Error (MAE) were utilized"
)

# N1-N10: frozen before any Stage-3 debugging. See
# docs/research/new-holdout-questions.md for the annotation and the manual
# verification note. Two of the ten have no gold page on purpose: the correct
# behaviour there is to refuse rather than to find something.
NEW_HOLDOUT_QUESTIONS = [
    {
        "q": "EviDep 用什么分布的参数来同时预测抑郁分数和量化不确定性？",
        "expect": "evidep",
        "kind": "method",
        "gold_page": 1,
        "gold_span": _SPAN_N1,
        "key_facts": ["Normal-Inverse-Gamma", "δ,γ,α,β"],
    },
    {
        "q": (
            "What are the four parameters EviDep estimates from the NIG "
            "distribution, and what does each one control?"
        ),
        "expect": "evidep",
        "kind": "method",
        "gold_page": 1,
        "gold_span": _SPAN_N2,
        "key_facts": ["δ", "γ", "α", "β"],
    },
    {
        "q": "EviDep 用的 AVEC 2013 数据集包含多少视频片段、来自多少被试？",
        "expect": "evidep",
        "kind": "dataset",
        "gold_page": 7,
        "gold_span": "containing 150 video clips from 82 subjects aged between 18 and 63",
        "key_facts": ["150 video clips", "82 subjects"],
    },
    {
        "q": "EviDep 和 MLlm-DR 分别用了哪些评测数据集？",
        "expect": "evidep+mllm-dr",
        "kind": "cross-paper",
        "gold_page": None,
        "gold_span": (
            "The A VEC 2013 dataset [22] is a subset of the Audio-Visual "
            "Depressive Language Corpus"
        ),
        "key_facts": ["AVEC 2013", "DAIC-WOZ", "E-DAIC", "CMDC"],
    },
    {
        "q": "MLlm-DR 用哪个模型作为基座？训练数据由谁构造？",
        "expect": "mllm-dr",
        "kind": "setup",
        "gold_page": 8,
        "gold_span": _SPAN_N5,
        "key_facts": ["LLaMA-3-8B", "GPT-4o"],
    },
    {
        "q": "MLlm-DR 用哪三个回归指标评估预测分数？",
        "expect": "mllm-dr",
        "kind": "metric",
        "gold_page": 8,
        "gold_span": _SPAN_N6,
        "key_facts": ["CCC", "RMSE", "MAE"],
    },
    {
        "q": (
            "Retrieval-Augmented Multimodal Depression Detection "
            "用什么做检索、检索什么内容？"
        ),
        "expect": "rag-multimodal",
        "kind": "method",
        "gold_page": 2,
        "gold_span": (
            "text serves as a query to retrieve semantically similar text and "
            "corresponding sentiment scores"
        ),
        "key_facts": ["top-K", "similar texts", "FAISS"],
    },
    {
        "q": "IDRL 在 Twitter 上用什么指标评估？视频/音频分别用什么 backbone？",
        "expect": "idrl",
        "kind": "dataset",
        "gold_page": 6,
        "gold_span": "For Twitter, we report Accuracy and Macro-F1",
        "key_facts": ["Accuracy", "Macro-F1", "LI-FPN", "MFCC"],
    },
    {
        "q": "这些论文有没有在真实临床部署中验证过？部署医院是哪一家？",
        "expect": "none",
        "kind": "no-answer",
        "gold_page": None,
        "gold_span": None,
        "key_facts": [],
    },
    {
        "q": (
            "What is the inter-rater reliability (Cohen's kappa) of the "
            "depression labels in these datasets?"
        ),
        "expect": "none",
        "kind": "no-answer",
        "gold_page": None,
        "gold_span": None,
        "key_facts": [],
    },
]


def audit_metrics(records: list[dict], *, missing_cases: int = 0) -> dict:
    """分子分母来自同组尝试；任何未知原始输出均不生成总通过率。"""
    known = [r for r in records if r.get("raw_citation_count") is not None]
    unknown = len(records) - len(known)
    raw = sum(r["raw_citation_count"] for r in known)
    kept = sum(r["kept_citations"] for r in known)
    complete = bool(records) and not unknown and not missing_cases
    return {"attempts": len(records), "unknown_attempts": unknown, "missing_cases": missing_cases,
            "model_calls": sum(bool(r.get("model_called")) for r in records),
            "raw_citations": raw if complete else None,
            "known_raw_citations": raw, "known_kept_citations": kept,
            "kept_citations": kept if complete else None,
            "pass_rate": kept / raw if complete and raw else None}


def _dropped_citation_guess(missing: list[str]) -> int:
    """How many citations the validator removed, read from its own message."""
    import re

    for line in missing:
        found = re.search(r"(\d+)\s*条主张因引用无法核对到原文而移除", line)
        if found:
            return int(found.group(1))
    return 0


def resolve_library(root: pathlib.Path, pattern: str) -> pathlib.Path:
    matches = sorted(root.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"no paper matches {pattern!r} under {root}")
    return matches[0]


_WS_RUN = re.compile(r"\s+")


def _independent_contains(haystack: str, needle: str) -> bool:
    """Whitespace-tolerant containment, written independently of the code under test.

    PDF pages keep line breaks and a model quotes the sentence without them, so
    both sides are collapsed before comparing. This deliberately does not reuse
    `evidence.locate_span`: a check that calls the implementation it is checking
    proves nothing. Case, digits and symbols still have to match exactly.
    """
    if not haystack or not needle:
        return False
    flat_hay = _WS_RUN.sub(" ", haystack).strip()
    flat_needle = _WS_RUN.sub(" ", needle).strip()
    if not flat_needle:
        return False
    return flat_needle in flat_hay


async def ingest(
    services: dict, paper_key: str, title: str, year: int, venue: str, pdf: pathlib.Path
) -> tuple[str, object]:
    """Register one real paper, import its PDF and build a real vector index."""
    repository = services["repository"]
    documents = services["documents"]
    index = services["index"]

    candidate = PaperCandidate(
        id=str(uuid4()),
        title=title,
        authors=[],
        year=year,
        venue=venue,
        doi=None,
        arxiv_id=None,
        pmid=None,
        openalex_id=None,
        abstract="",
        evidence_level="METADATA",
        source_url=str(pdf),
    )
    paper = repository.register_paper(candidate, trusted_aliases(candidate))
    document = documents.import_pdf(paper.id, pdf.read_bytes(), pdf.name)

    ledger = BudgetLedger(ResearchBudget(max_elapsed_ms=3_600_000))
    ctx = JobContext(
        job_id=uuid4(), ledger=ledger, deadline=ledger.now() + ledger.budget.max_elapsed_ms / 1000,
    )
    started = time.time()
    ready = await documents.ingest(document.id, ctx, index)
    elapsed = time.time() - started
    if ready.status != "READY":
        raise RuntimeError(f"{paper_key}: document status {ready.status}")
    return paper_key, {
        "paper": paper,
        "document": ready,
        "elapsed_s": elapsed,
        "chunks": len(repository.chunks_for_index(ready.active_index_id)),
        "dimension": repository.index_dimensions([ready.active_index_id]).get(
            ready.active_index_id
        ),
        "http_requests": ledger.usage.http_requests,
        # The exact bytes are recorded so a later run can prove it used the
        # same PDF rather than a re-downloaded variant.
        "file": str(pdf),
        "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
    }


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", default=DEFAULT_LIBRARY)
    parser.add_argument("--out", default="artifacts/real-paper-eval")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument(
        "--repetitions",
        type=int,
        default=1,
        help="samples per question; each is kept separately, never overwritten",
    )
    parser.add_argument(
        "--set",
        choices=("dev", "holdout", "new-holdout", "both"),
        default="dev",
        help="dev = the 11 questions used during repair; holdout = frozen set",
    )
    parser.add_argument("--keep", action="store_true", help="keep the temp workspace")
    args = parser.parse_args()

    settings = Settings.for_runtime(data_dir=pathlib.Path("data"))
    print("=== 生效配置（真实链路）===")
    print("chat    :", settings.selector_model, "@", settings.selector_base_url)
    print("embedding:", settings.research_embedding_model,
          "@", settings.research_embedding_base_url)
    print("dimension:", settings.research_embedding_dimension)
    api_key_present = bool((settings.selector_api_key or "").strip())
    print("api_key :", "已配置" if api_key_present else "缺失")
    print()

    root = pathlib.Path(args.library)
    if not root.is_dir():
        print(f"论文库不存在：{root}")
        return 1

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    workspace = pathlib.Path(tempfile.mkdtemp(prefix="real-paper-eval-"))
    print(f"临时工作区：{workspace}")
    print("（独立数据库与独立 PDF 目录，不触碰项目原数据库）")
    print()

    # A real clock: elapsed time is measured, not faked.
    def monotonic() -> float:
        return time.monotonic()

    repository = ResearchRepository(str(workspace / "research.sqlite3"))
    services = build_research_services(
        settings,
        repository,
        storage_dir=workspace / "docs",
        searches=None,
    )
    capabilities = services["capabilities"]()
    print("=== 能力自检 ===")
    print(f"text_rag_available = {capabilities.text_rag_available}")
    print(f"reasons            = {capabilities.unavailable_reasons}")
    if not capabilities.text_rag_available:
        print("真实链路不可用，退出。")
        return 1
    if services["research_model"] is None:
        print("问答模型未能构建（检查 key 与 base_url），退出。")
        return 1

    # ---------------------------------------------------------------- ingest
    print()
    print("=== 真实 PDF 导入与向量索引 ===")
    ingested: dict[str, dict] = {}
    used_files: list[str] = []
    try:
        for spec in SAMPLE_PAPERS:
            pdf = resolve_library(root, spec["glob"])
            used_files.append(str(pdf))
            key, info = await ingest(
                services, spec["key"], spec["title"], spec["year"], spec["venue"], pdf
            )
            ingested[key] = info
            print(
                f"[{key:14s}] {info['document'].page_count:2d}页 "
                f"{info['chunks']:4d} chunks dim={info['dimension']} "
                f"http={info['http_requests']:3d} {info['elapsed_s']:5.1f}s "
                f"| {pdf.name[:46]}"
            )
    except Exception as exc:  # noqa: BLE001 - report and stop cleanly
        print(f"导入失败：{type(exc).__name__}: {exc}")
        return 1

    # Every question is answered against *all five* papers in scope, so the
    # evaluation measures retrieval across competing documents too.
    document_ids = [info["document"].id for info in ingested.values()]
    paper_id_by_key = {k: info["paper"].id for k, info in ingested.items()}
    key_by_paper_id = {str(v): k for k, v in paper_id_by_key.items()}
    scope = repository.active_scope(document_ids)

    # ------------------------------------------------------------------ eval
    print()
    print("=== 逐题评测（真实检索 + 真实生成 + 逐字回查）===")
    results: list[CaseResult] = []
    # Each question runs on its own ledger so the cost of one question can be
    # read without inference from a shared total. The ceilings are generous on
    # purpose: this measures answer quality, and a ceiling low enough to stop
    # a run would report "budget exhausted" instead of the answer under test.

    if args.set == "dev":
        selected = list(QUESTIONS)
    elif args.set == "holdout":
        selected = list(HOLDOUT_QUESTIONS)
    elif args.set == "new-holdout":
        selected = list(NEW_HOLDOUT_QUESTIONS)
    else:
        selected = [*QUESTIONS, *HOLDOUT_QUESTIONS]
    print(f"题集：{args.set}（{len(selected)} 题）")

    for item in selected:
        case = await _run_question(services, repository, scope, item, args, key_by_paper_id)
        results.append(case)
        mark = "!" if case.failed else ("✓" if case.citations == case.grounded else "✗")
        print(
            f"{mark} [{item['kind']:15s}] {case.status:24s} "
            f"claims={case.claims} cite={case.citations}/{case.grounded} "
            f"raw={case.raw_citations}/{case.raw_citations_total} "
            f"top={case.top_hit_paper or '-':14s} {case.elapsed_s:5.1f}s"
        )
        print(f"    Q: {item['q']}")
        for line in case.text[:2]:
            print(f"    A: {line[:96]}")
        for note in case.ungrounded[:2]:
            print(f"    ! {note}")
        if case.failure:
            print(f"    ! 未产出答案：{case.failure}")

    # ------------------------------------------------------------- aggregate
    # A question is a refusal case when it was written expecting no answer.
    # The dev set calls these `out-of-scope`; the hold-out set calls them
    # `no-answer`, so the kind is matched by prefix instead of by an exact
    # list that only covered one of the two sets.
    refusal_kinds = {"out-of-scope", "out-of-scope-en", "no-answer", "no-answer-en"}
    answerable = [c for c in results if c.kind not in refusal_kinds]
    refusals = [c for c in results if c.kind in refusal_kinds]

    # A question that never produced an answer is neither a success nor a
    # refusal. Counting it as a refusal would let a crash improve the score.
    broken = [c for c in results if c.failed]
    graded = [c for c in results if not c.failed]

    total_kept = sum(c.citations for c in graded)
    total_located = sum(c.grounded for c in graded)
    final_metrics = audit_metrics([
        next((r for r in c.attempt_records if r["attempt_id"] == c.attempt_id),
             {"raw_citation_count": None}) for c in results
    ])
    all_metrics = audit_metrics(
        [r for c in results for r in c.attempt_records],
        missing_cases=sum(not c.attempt_records for c in results),
    )
    total_raw = final_metrics["raw_citations"]

    # Correct refusal = zero claims, on a question that actually ran.
    refusal_ok = [c for c in refusals if c.claims == 0 and not c.failed]
    refusal_failed = [c for c in refusals if c.failed]

    # Semantic support is *not* asserted by the location check, so it is
    # reported as "not measured automatically" rather than as a pass.
    claims_total = sum(c.claims for c in graded)

    phase_totals: dict[str, dict] = {}
    for case in results:
        for phase, values in case.phase_usage.items():
            bucket = phase_totals.setdefault(phase, {})
            for key, value in values.items():
                bucket[key] = bucket.get(key, 0) + value

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "schema_version": 2,
        "chat_model": settings.selector_model,
        "embedding_model": settings.research_embedding_model,
        "embedding_dimension": settings.research_embedding_dimension,
        "repetitions_per_question": args.repetitions,
        "papers": [
            {
                "key": key,
                "title": info["paper"].candidate.title,
                "pages": info["document"].page_count,
                "chunks": info["chunks"],
                "dimension": info["dimension"],
                "ingest_http": info["http_requests"],
                "ingest_s": round(info["elapsed_s"], 1),
                "file": info["file"],
                "sha256": info["sha256"],
            }
            for key, info in ingested.items()
        ],
        "questions": len(results),
        "graded_questions": len(graded),
        "unanswered": len(broken),
        "answered": sum(1 for c in results if c.status == "ANSWERED"),
        "partial": sum(1 for c in results if c.status == "PARTIAL"),
        "insufficient": sum(1 for c in results if c.status == "INSUFFICIENT_EVIDENCE"),
        # Localisation over citations that already survived validation.
        "kept_citations": total_kept,
        "kept_citations_located": total_located,
        "kept_citation_localisation_rate": (
            round(total_located / total_kept, 4) if total_kept else None
        ),
        # What the model itself produced, measured from the audit rather than
        # inferred from the removed-claim count. `None` when the audit was not
        # available, because an estimate here is what made 76/77 wrong.
        "raw_citations": total_raw,
        "raw_citation_pass_rate": final_metrics["pass_rate"],
        "final_attempt_metrics": final_metrics,
        "all_attempt_metrics": all_metrics,
        "failed_questions": len(broken),
        "failure_rate": len(broken) / len(results) if results else None,
        "audit_missing_cases": len([c for c in results if c.audit_missing]),
        "raw_citation_note": (
            "final/all 分别使用同组尝试的原始与保留计数；空响应为0，未知为null。"
            "存在未知输出时总原始通过率未统计；known_* 仅为可审计子集，不代表整体。"
        ),
        "claims_total": claims_total,
        "claims_semantically_verified": None,
        "claims_semantic_note": (
            "引用校验只覆盖身份、页码、片段与逐字定位，未做语义蕴含判定；"
            "语义支持需人工逐条核对，不由本脚本断言。"
        ),
        "refusal_correct": len(refusal_ok),
        "refusal_total": len(refusals),
        "refusal_failed": len(refusal_failed),
        "retrieval_top1_expected_hits": len(
            [c for c in answerable if c.expect and c.top_hit_paper == c.expect]
        ),
        "retrieval_top1_expected_total": sum(
            1 for c in answerable if c.expect
        ),
        "retrieval_note": (
            "Top1 命中仅表示期望论文排在第一位，不是 Recall@k，"
            "也不是证据片段召回率；未标注 gold 片段。"
        ),
        "phase_usage": phase_totals,
        "question_set": args.set,
        "holdout": {
            "questions": len([c for c in graded if c.gold_page is not None]),
            "gold_page_hits": len([c for c in graded if c.gold_page_hit]),
            "gold_span_located": len([c for c in graded if c.gold_span_located]),
            "key_facts_total": sum(len(c.key_facts) for c in graded),
            "key_facts_covered": sum(len(c.key_facts_covered) for c in graded),
        },
        "library": str(root),
        "source_files": used_files,
    }

    print()
    print("=== 汇总（口径见下）===")
    print(f"论文         : {len(ingested)} 篇，"
          f"{sum(i['document'].page_count for i in ingested.values())} 页，"
          f"{sum(i['chunks'] for i in ingested.values())} chunks")
    print(f"问题         : {len(results)}（有效 {len(graded)} / 未产出答案 {len(broken)}）")
    print(f"状态         : ANSWERED {summary['answered']} / PARTIAL {summary['partial']} "
          f"/ INSUFFICIENT {summary['insufficient']}")
    print(f"保留引用定位 : {total_located}/{total_kept}"
          f" = {summary['kept_citation_localisation_rate']}"
          f"（分母是校验后仍保留的引用）")
    if total_raw:
        print(f"模型原始引用 : {final_metrics['kept_citations']}/{total_raw}"
              f" = {summary['raw_citation_pass_rate']}"
              f"（分母来自 audit 实测，含被删）")
    else:
        print("模型原始引用 : 无 audit 记录，分母未统计（不反推）")
    print(f"主张数       : {claims_total}（语义支持未自动判定，需人工核对）")
    print(f"检索 Top1    : {summary['retrieval_top1_expected_hits']}"
          f"/{summary['retrieval_top1_expected_total']}（非 Recall@k）")
    print(f"越界拒答     : {len(refusal_ok)}/{len(refusals)}"
          f"（口径：有效题且 claims 必须为 0）")
    for c in refusals:
        mark = "✓" if (c.claims == 0 and not c.failed) else "✗"
        print(f"    {mark} [{c.kind}] {c.status} claims={c.claims} | {c.question[:38]}")
    if broken:
        print(f"技术失败     : {len(broken)}/{len(results)} 题（保留在总体与拒答题分母中）")
        for c in broken:
            print(f"    ! [{c.kind}] {c.status} {c.failure} | {c.question[:30]}")
    holdout = summary["holdout"]
    if holdout["questions"]:
        print(
            f"留出集核对   : gold 页命中 {holdout['gold_page_hits']}/{holdout['questions']}"
            f"，gold 片段在引用页内 {holdout['gold_span_located']}/{holdout['questions']}"
            f"，关键事实 {holdout['key_facts_covered']}/{holdout['key_facts_total']}"
        )
        print("              （语义是否支持主张仍需人工逐条核对）")
    print("分阶段实际用量 :")
    for phase, values in sorted(phase_totals.items()):
        print(f"    {phase:24s} {values}")
    print("（索引阶段用量单列于上表 ingest_http，不计入问答阶段）")

    (out_dir / "real-paper-eval.json").write_text(
        json.dumps(
            {
                "summary": summary,
                "cases": [
                    {
                        "question": c.question,
                        "kind": c.kind,
                        "expect_paper": c.expect,
                        "status": c.status,
                        "failed": c.failed,
                        "failure": c.failure,
                        "claims": c.claims,
                        "claim_texts": c.text,
                        "claim_kinds": c.claim_kinds,
                        "citations_kept": c.citations,
                        "citations_located": c.grounded,
                        "citations_raw_from_model": c.raw_citations_total,
                        "failure_info": c.failure_info,
                        "job_id": c.job_id,
                        "question_id": c.question_id,
                        "final_attempt_metrics": c.final_audit,
                        "all_attempt_metrics": c.all_audits,
                        "attempt_records": c.attempt_records,
                        "raw_claims": c.raw_claims,
                        "kept_claims": c.kept_claims,
                        "attempt_id": c.attempt_id,
                        "audit_missing": c.audit_missing,
                        "dropped_citations": c.dropped_citations,
                        "gap_messages": c.gap_messages,
                        "citation_pass_rate": c.citation_pass_rate,
                        "ungrounded": c.ungrounded,
                        "cited_papers": c.cited_papers,
                        "cited_pages": c.cited_pages,
                        "retrieval_top1_paper": c.top_hit_paper,
                        "recalled_passages": c.recalled_passages,
                        "citation_records": c.citation_records,
                        "removed_claims": c.removed_claims,
                        "missing_evidence": c.missing,
                        "phase_usage": c.phase_usage,
                        "repetitions": c.repetitions,
                        "gold": {
                            "page": c.gold_page,
                            "span": c.gold_span,
                            "key_facts": c.key_facts,
                            "page_hit": c.gold_page_hit,
                            "span_located": c.gold_span_located,
                            "key_facts_covered": c.key_facts_covered,
                            "key_facts_missing": c.key_facts_missing,
                        },
                        "elapsed_s": round(c.elapsed_s, 2),
                    }
                    for c in results
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print()
    print(f"结果已写入：{out_dir / 'real-paper-eval.json'}")

    if not args.keep:
        shutil.rmtree(workspace, ignore_errors=True)
    else:
        print(f"临时工作区保留：{workspace}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
