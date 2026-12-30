"""Trace one question end to end so a failure can be attributed to a stage.

A wrong answer has several possible causes, and they need different fixes:

* **recall** — the gold passage never reached the candidate set;
* **ranking** — it was retrieved but ranked below the cut;
* **context** — it was retrieved but did not survive into the prompt;
* **generation** — the model saw it and still answered wrongly;
* **filtering** — the model answered correctly and validation removed it.

This script records each stage separately for the four known-failing hold-out
questions (H3, H4, H8, H9) plus any question given on the command line, so the
repair targets the stage that actually failed instead of the most convenient
one. It makes one real model call per question and reuses one index for all of
them.

    PAPER_SEARCH_KEY_FILE=data/runtime.env \\
      .venv/bin/python scripts/trace_answer_chain.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import re
import sys
import tempfile
import time
from uuid import uuid4

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from paper_search.config import Settings
from paper_search.models import PaperCandidate
from paper_search.research.budget import BudgetLedger, JobContext
from paper_search.research.catalog import trusted_aliases
from paper_search.research.evidence import quote_is_substring
from paper_search.research.models import ResearchBudget
from paper_search.research.repository import ResearchRepository
from paper_search.research.wiring import build_research_services

DEFAULT_LIBRARY = "data/papers"

PAPERS = [
    ("evidep", "05_表示解耦_互信息与对比学习/EviDep*.pdf",
     "EviDep: Trustworthy Multimodal Depression Estimation via Disentangled Evidential Learning"),
    ("mllm-dr", "08_大模型与检索增强/2025_MLlm-DR*.pdf",
     "MLlm-DR: Towards Explainable Depression Recognition with MultiModal Large Language Models"),
    ("idrl", "05_表示解耦_互信息与对比学习/IDRL*.pdf",
     "IDRL: An Individual-Aware Multimodal Depression-Related Representation Learning Framework"),
    ("speecht-rag", "08_大模型与检索增强/SpeechT-RAG*.pdf",
     "SpeechT-RAG: Reliable Depression Detection in LLMs with Retrieval-Augmented Generation"),
    ("rag-multimodal", "08_大模型与检索增强/Retrieval-Augmented_Multimodal_Depression_Detection.pdf",
     "Retrieval-Augmented Multimodal Depression Detection"),
]

# The questions that failed, with the evidence a correct answer must reach.
TRACE_CASES = [
    {
        "id": "H3",
        "q": "SpeechT-RAG 的实验用了哪个数据集，包含多少条访谈录音？",
        "gold": {
            "paper": "speecht-rag",
            "page": 6,
            "spans": ["It comprises 189 recordings of clinical interviews"],
            "facts": ["189 recordings"],
        },
    },
    {
        "id": "H4",
        "q": "SpeechT-RAG 的作者自己声明的核心局限是什么？",
        "gold": {
            "paper": "speecht-rag",
            "page": 9,
            "spans": ["A key limitation of our study is its reliance on the DAIC-WOZ dataset"],
            "facts": ["DAIC-WOZ"],
        },
    },
    {
        "id": "H8",
        "q": "这几篇论文里，哪些在 E-DAIC-WOZ 上做过实验？",
        "gold": {
            "paper": None,
            "page": None,
            "spans": ["E-DAIC-WOZ"],
            "facts": ["E-DAIC-WOZ"],
        },
    },
    {
        "id": "H9",
        "q": "这些论文使用了大规模中文临床语料吗？CMDC 是中文数据集吗？",
        "gold": {
            "paper": "mllm-dr",
            "page": 7,
            "spans": ["CMDC: A Chinese dataset containing 78 samples"],
            "facts": ["Chinese", "78"],
        },
    },
]


async def ingest_all(services, repository, library: pathlib.Path):
    ingested = {}
    for key, pattern, title in PAPERS:
        matches = sorted(library.glob(pattern))
        if not matches:
            print(f"  ! 找不到 {key}: {pattern}")
            continue
        pdf = matches[0]
        candidate = PaperCandidate(
            id=str(uuid4()), title=title, authors=[], year=2024, venue="arXiv",
            doi=None, arxiv_id=None, pmid=None, openalex_id=None, abstract="",
            evidence_level="METADATA", source_url=str(pdf),
        )
        paper = repository.register_paper(candidate, trusted_aliases(candidate))
        document = services["documents"].import_pdf(paper.id, pdf.read_bytes(), pdf.name)
        ledger = BudgetLedger(ResearchBudget(max_elapsed_ms=1_800_000))
        ctx = JobContext(job_id=uuid4(), ledger=ledger, deadline=0.0)
        ready = await services["documents"].ingest(document.id, ctx, services["index"])
        ingested[key] = {
            "paper_id": paper.id,
            "document_id": ready.id,
            "pages": ready.page_count,
            "index_id": ready.active_index_id,
            "file": str(pdf),
        }
        print(f"  [{key:15s}] {ready.page_count:2d}页")
    return ingested


# Terms whose Chinese rendering is an equally correct answer. Kept explicit
# rather than guessed: only renderings seen in a verified answer are listed.
_FACT_EQUIVALENTS: dict[str, frozenset] = {
    "chinese": frozenset({"中文"}),
    "english": frozenset({"英文"}),
    "dataset": frozenset({"数据集", "语料"}),
    "recordings": frozenset({"录音"}),
    "accuracy": frozenset({"准确率", "准确"}),
    "limitation": frozenset({"局限", "限制"}),
}


def fact_covered(fact: str, answer_text: str) -> bool:
    """Whether `answer_text` already states `fact`.

    A fact counts as covered when the answer carries its substance. Numbers are
    compared as digits, so a Chinese unit phrase still matches, and a Chinese
    rendering of an English term is accepted. This is a reporting convenience,
    not a semantic proof: a claim that merely repeats the fact without evidence
    would still pass here, which is why the citations are audited separately.
    """
    haystack = answer_text.casefold()
    needle = fact.casefold()
    if not haystack or not needle:
        return False
    if needle in haystack:
        return True
    digits = "".join(char for char in fact if char.isdigit())
    if len(digits) >= 2 and digits in haystack:
        return True
    words = [word for word in re.split(r"[\s/]+", needle) if len(word) >= 4]
    if words and all(word in haystack for word in words):
        return True
    # Substring, not a set intersection: a two-character Chinese equivalent can
    # never equal a single character of the haystack.
    return any(word and word in haystack for word in _FACT_EQUIVALENTS.get(needle, ()))


async def trace_one(services, repository, scope, case, key_by_paper_id, args) -> dict:
    question = case["q"]
    gold = case.get("gold") or {}
    record: dict = {"id": case["id"], "question": question}

    # --- stage 1: recall + ranking -----------------------------------------
    ledger = BudgetLedger(
        ResearchBudget(max_http_requests=200, max_model_tokens=4_000_000),
        monotonic=time.monotonic,
    )
    ctx = JobContext(job_id=uuid4(), ledger=ledger, deadline=0.0)
    started = time.time()
    retrieval = await services["index"].retrieve(question, scope, ctx, top_k=args.top_k)
    record["retrieval_s"] = round(time.time() - started, 2)
    record["candidates"] = [
        {
            "rank": index,
            "paper": key_by_paper_id.get(str(item.paper_id)),
            "page": item.chunk.page,
            "chunk_id": item.chunk.id,
            "vector_score": item.vector_score,
            "keyword_rank": item.keyword_rank,
            "text_head": item.chunk.text[:200].replace("\n", " "),
        }
        for index, item in enumerate(retrieval.passages)
    ]
    record["top_paper"] = (
        key_by_paper_id.get(str(retrieval.passages[0].paper_id))
        if retrieval.passages
        else None
    )

    # Where does the gold span appear? This separates recall from ranking.
    gold_span = (gold.get("spans") or [None])[0]
    gold_paper = gold.get("paper")
    gold_page = gold.get("page")
    rank_of_gold = None
    if gold_span:
        for index, item in enumerate(retrieval.passages):
            same_paper = gold_paper is None or key_by_paper_id.get(str(item.paper_id)) == gold_paper
            same_page = gold_page is None or item.chunk.page == gold_page
            if same_paper and same_page and quote_is_substring(gold_span, item.chunk.text):
                rank_of_gold = index
                break
    record["gold_rank"] = rank_of_gold
    if gold_span is None:
        record["stage_of_failure"] = "not-applicable"
    elif rank_of_gold is None:
        # Check whether the span is in the corpus at all.
        anywhere = any(
            quote_is_substring(gold_span, (repository.page(document_id, gold_page).normalized_text
                                            if gold_page and repository.page(document_id, gold_page)
                                            else ""))
            for document_id in [info["document_id"] for info in _ingested_refs.values()]
        ) if _ingested_refs else None
        record["stage_of_failure"] = "recall" if not anywhere else "ranking"
        record["gold_in_corpus"] = anywhere
    else:
        record["stage_of_failure"] = "generation"

    # --- stage 2: what the model was actually given ------------------------
    record["context_passages"] = [
        {"ordinal": index, "page": item.chunk.page, "chars": len(item.chunk.text)}
        for index, item in enumerate(retrieval.passages[: args.top_k])
    ]
    record["context_contains_gold"] = rank_of_gold is not None and rank_of_gold < args.top_k

    # --- stage 3: the raw answer, then the filtered one -------------------
    answer_ledger = BudgetLedger(
        ResearchBudget(
            max_model_calls=20, max_http_requests=100,
            max_model_tokens=400_000, max_elapsed_ms=1_200_000, max_corrections=2,
        ),
        monotonic=time.monotonic,
    )
    answer_ctx = JobContext(job_id=uuid4(), ledger=answer_ledger, deadline=0.0)
    before = answer_ledger.snapshot()
    started = time.time()
    answer = await services["qa"].answer_with_correction(question, scope, answer_ctx)
    after = answer_ledger.snapshot()
    audits = list(getattr(services["qa"], "audits", []) or [])

    record["answer_s"] = round(time.time() - started, 2)
    record["status"] = answer.status
    record["claims"] = [claim.text for claim in answer.claims]
    record["citations"] = [
        {
            "paper": key_by_paper_id.get(str(citation.paper_id)),
            "page": citation.page,
            "quoted_span": citation.quoted_span,
        }
        for citation in answer.citations
    ]
    record["missing_evidence"] = list(answer.missing_evidence)
    # A fact is covered when the answer carries its *substance*: for a number
    # that means the digits with any Chinese unit wording, for a term the word
    # itself, and a correct Chinese translation counts as the English original.
    # Requiring the exact English phrase reported "189 条临床访谈录音" as a miss
    # for "189 recordings" and "CMDC 是中文数据集" as a miss for "Chinese".
    answer_text = " ".join(claim.text for claim in answer.claims)
    record["facts_covered"] = [
        fact for fact in (gold.get("facts") or []) if fact_covered(fact, answer_text)
    ]
    record["facts_missing"] = [
        fact for fact in (gold.get("facts") or []) if not fact_covered(fact, answer_text)
    ]
    record["audit"] = audits[-1] if audits else None
    record["usage"] = {
        "http_requests": after.http_requests - before.http_requests,
        "model_calls": after.model_calls - before.model_calls,
        "input_tokens": after.input_tokens - before.input_tokens,
        "output_tokens": after.output_tokens - before.output_tokens,
        "corrections": after.corrections,
    }
    if record["stage_of_failure"] == "generation" and record["facts_missing"]:
        record["stage_of_failure"] = "generation"
    return record


_ingested_refs: dict = {}


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", default=DEFAULT_LIBRARY)
    parser.add_argument("--out", default="artifacts/stage3-real-acceptance/evaluation/chain")
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()

    settings = Settings.for_runtime(data_dir=pathlib.Path("data"))
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    workspace = pathlib.Path(tempfile.mkdtemp(prefix="chain-"))

    repository = ResearchRepository(str(workspace / "research.sqlite3"))
    services = build_research_services(
        settings, repository, storage_dir=workspace / "docs", searches=None
    )
    if not services["capabilities"]().text_rag_available:
        print("链路不可用")
        return 1

    print("=== 建立索引（一次，供全部问题复用）===")
    global _ingested_refs
    _ingested_refs = await ingest_all(services, repository, pathlib.Path(args.library))
    if not _ingested_refs:
        print("没有导入任何论文")
        return 1

    key_by_paper_id = {str(v["paper_id"]): k for k, v in _ingested_refs.items()}
    scope = repository.active_scope([v["document_id"] for v in _ingested_refs.values()])

    print()
    print("=== 逐题链路 ===")
    traces = []
    for case in TRACE_CASES:
        record = await trace_one(services, repository, scope, case, key_by_paper_id, args)
        traces.append(record)
        covered = len(record["facts_covered"])
        total_facts = covered + len(record["facts_missing"])
        print(
            f"[{record['id']}] 失败环节={record['stage_of_failure']:15s} "
            f"gold_rank={record['gold_rank']} "
            f"事实={covered}/{total_facts} "
            f"{record['answer_s']}s"
        )
        if record["facts_missing"]:
            print(f"      缺事实: {record['facts_missing']}")
        if record["stage_of_failure"] in ("recall", "ranking"):
            print(
                f"      gold 在语料中={record.get('gold_in_corpus')}，"
                f"但未进入 top-{args.top_k}"
            )

    summary = {
        "chat_model": settings.selector_model,
        "embedding_model": settings.research_embedding_model,
        "top_k": args.top_k,
        "papers": {
            key: {
                "pages": info["pages"],
                "document_id": str(info["document_id"]),
                "file": info["file"],
            }
            for key, info in _ingested_refs.items()
        },
        "stages": {
            stage: [t["id"] for t in traces if t["stage_of_failure"] == stage]
            for stage in sorted({t["stage_of_failure"] for t in traces})
        },
    }
    (out_dir / "answer-chain.json").write_text(
        json.dumps({"summary": summary, "traces": traces}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print()
    print("=== 失败环节归类 ===")
    for stage, ids in summary["stages"].items():
        print(f"  {stage:16s} {ids}")
    print(f"\n证据目录: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
