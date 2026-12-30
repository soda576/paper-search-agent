"""One real Agent research run, driven by the real model stack.

Unlike `eval_real_papers.py`, which calls `QAService` directly, this script
goes through the actual `ResearchController` and `ResearchTools`: the model
sees observations, chooses an action, the tool executes, evidence and gaps are
updated, and the loop ends on its own. Calling the QA service and calling that
an Agent run would not be the same thing.

Everything the run did is written to `artifacts/real-agent-run/`:

* the goal and the confirmed plan;
* every action the model chose, with its arguments and stop reason;
* every tool result, including retrieved passages;
* the evidence, the gaps and how they changed;
* the final state and stop reason;
* the report and the Markdown export;
* real per-phase cost and wall-clock time.

    PAPER_SEARCH_KEY_FILE=data/runtime.env \\
      .venv/bin/python scripts/run_real_agent.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import shutil
import sys
import tempfile
import time
from uuid import uuid4

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from paper_search.config import Settings
from paper_search.models import PaperCandidate
from paper_search.research.budget import BudgetLedger, JobContext
from paper_search.research.catalog import trusted_aliases
from paper_search.research.controller import build_initial_state
from paper_search.research.models import (
    JobKind,
    JobState,
    PlanTask,
    ResearchBudget,
    ResearchJobRead,
    ResearchPlan,
    TopicRead,
)
from paper_search.research.repository import ResearchRepository
from paper_search.research.wiring import build_research_services

DEFAULT_LIBRARY = "data/papers"

# Two papers with clearly different methods, so the run has something to
# retrieve, answer and compare.
PAPERS = [
    {
        "key": "evidep",
        "glob": "05_表示解耦_互信息与对比学习/EviDep*.pdf",
        "title": (
            "EviDep: Trustworthy Multimodal Depression Estimation via "
            "Disentangled Evidential Learning"
        ),
        "year": 2024,
    },
    {
        "key": "mllm-dr",
        "glob": "08_大模型与检索增强/2025_MLlm-DR*.pdf",
        "title": (
            "MLlm-DR: Towards Explainable Depression Recognition with "
            "MultiModal Large Language Models"
        ),
        "year": 2025,
    },
]

# Three sub-questions, so the run has to do more than answer one thing.
PLAN = [
    ("EviDep 如何量化预测的不确定性？", "确认证据学习的不确定性建模方式"),
    ("MLlm-DR 如何让抑郁识别结果具备可解释性？", "确认可解释性来自哪一环"),
    ("这两篇论文在数据集选择上有什么差别？", "跨论文比较数据集与评测设置"),
]


def resolve(root: pathlib.Path, pattern: str) -> pathlib.Path:
    matches = sorted(root.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"no paper matches {pattern!r} under {root}")
    return matches[0]


async def ingest(services, repository, key, title, year, pdf):
    candidate = PaperCandidate(
        id=str(uuid4()),
        title=title,
        authors=[],
        year=year,
        venue="arXiv",
        doi=None,
        arxiv_id=None,
        pmid=None,
        openalex_id=None,
        abstract="",
        evidence_level="METADATA",
        source_url=str(pdf),
    )
    paper = repository.register_paper(candidate, trusted_aliases(candidate))
    document = services["documents"].import_pdf(paper.id, pdf.read_bytes(), pdf.name)
    ledger = BudgetLedger(ResearchBudget(max_elapsed_ms=1_800_000))
    ctx = JobContext(job_id=uuid4(), ledger=ledger, deadline=0.0)
    started = time.time()
    ready = await services["documents"].ingest(document.id, ctx, services["index"])
    return {
        "key": key,
        "paper": paper,
        "document": ready,
        "index_s": round(time.time() - started, 1),
        "http": ledger.usage.http_requests,
        "chunks": len(repository.chunks_for_index(ready.active_index_id)),
    }


def _actions_from_events(events):
    """The tool actions the controller actually performed, in order.

    The controller records what it did as events; the run object only keeps the
    final state, so the trajectory is reconstructed from the event log rather
    than from a summary field.
    """
    out = []
    for event in events or ():
        kind = str(getattr(event, "kind", ""))
        payload = getattr(event, "payload", None)
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except (ValueError, TypeError):
                payload = {"summary": payload}
        out.append(
            {
                "seq": getattr(event, "seq", None),
                "kind": kind,
                "payload": payload if isinstance(payload, dict) else {},
            }
        )
    return out


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", default=DEFAULT_LIBRARY)
    parser.add_argument("--out", default="artifacts/real-agent-run")
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()

    settings = Settings.for_runtime(data_dir=pathlib.Path("data"))
    print("=== 真实 Agent 研究任务 ===")
    print("chat    :", settings.selector_model)
    print("embedding:", settings.research_embedding_model)
    print()

    root = pathlib.Path(args.library)
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    workspace = pathlib.Path(tempfile.mkdtemp(prefix="real-agent-"))

    repository = ResearchRepository(str(workspace / "research.sqlite3"))
    services = build_research_services(
        settings, repository, storage_dir=workspace / "docs", searches=None
    )
    capabilities = services["capabilities"]()
    if not capabilities.text_rag_available:
        print("链路不可用：", capabilities.unavailable_reasons)
        return 1

    ingested = []
    for spec in PAPERS:
        pdf = resolve(root, spec["glob"])
        info = await ingest(
            services,
            repository,
            spec["key"],
            spec["title"],
            spec["year"],
            pdf,
        )
        ingested.append(info)
        print(
            f"[{info['key']:8s}] {info['document'].page_count:2d}页 "
            f"{info['chunks']:3d} chunks {info['index_s']:5.1f}s"
        )

    document_ids = [info["document"].id for info in ingested]
    paper_ids = [info["paper"].id for info in ingested]
    scope = repository.active_scope(document_ids)

    goal = PLAN[-1][0]
    topic = TopicRead(
        title="真实 Agent 研究：抑郁识别的不确定性与可解释性",
        goal=goal,
        paper_ids=paper_ids,
        scope=scope,
        plan=ResearchPlan(
            tasks=[
                PlanTask(question=question, purpose=purpose, selected=True)
                for question, purpose in PLAN
            ],
            revision=1,
        ),
        plan_revision=1,
    )
    repository.save_topic(topic)
    print(f"\n专题已建立，计划任务 {len(topic.plan.tasks)} 个")

    # A production-sized budget, recorded next to the run so the cost of this
    # demonstration is not confused with a per-question evaluation.
    budget = ResearchBudget(
        max_actions=14,
        max_model_calls=60,
        max_http_requests=120,
        max_model_tokens=1_200_000,
        max_elapsed_ms=1_800_000,
        max_corrections=4,
    )
    ledger = BudgetLedger(budget, monotonic=time.monotonic)
    job_id = uuid4()
    repository.save_job(
        ResearchJobRead(id=job_id, kind=JobKind.RESEARCH, state=JobState.QUEUED),
        input_payload={"topic_id": str(topic.id), "budget": budget.model_dump(mode="json")},
    )
    state = build_initial_state(topic, job_id, scope, document_ids)
    state.budget = budget
    repository.save_state(state)
    ctx = JobContext(job_id=job_id, ledger=ledger, deadline=0.0)

    print("\n=== 运行 ===")
    started = time.time()
    result, stop_reason = await services["controller"].run(job_id, ctx, state)
    elapsed = time.time() - started

    events = repository.events(job_id)
    report = repository.report(result.report_id) if result.report_id else None
    markdown = None
    if report is not None:
        from paper_search.research.reports import render_markdown

        try:
            markdown = render_markdown(report, state)
        except Exception as error:  # noqa: BLE001
            markdown = f"(render failed: {error})"

    usage = ledger.snapshot()
    record = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "chat_model": settings.selector_model,
        "embedding_model": settings.research_embedding_model,
        "goal": goal,
        "plan": [
            {"question": task.question, "purpose": task.purpose, "state": str(task.state)}
            for task in (result.plan.tasks if result.plan else topic.plan.tasks)
        ],
        "papers": [
            {
                "key": info["key"],
                "title": info["paper"].candidate.title,
                "pages": info["document"].page_count,
                "chunks": info["chunks"],
                "index_http": info["http"],
                "index_s": info["index_s"],
            }
            for info in ingested
        ],
        "actions": _actions_from_events(events),
        "paper_titles": {str(k): v for k, v in (state.paper_titles or {}).items()},
        "fulltext_status": {str(k): v for k, v in (state.paper_fulltext or {}).items()},
        "observations": [
            item.model_dump(mode="json") if hasattr(item, "model_dump") else str(item)
            for item in (state.recent_observations or [])
        ],
        "stop_reason": stop_reason,
        "state": str(result.state),
        "answer_ids": [str(item) for item in (result.answer_ids or [])],
        "comparison_ids": [str(item) for item in (result.comparison_ids or [])],
        "missing_evidence": [str(item) for item in result.missing_evidence],
        "answers": len(repository.answers_for_job(job_id)),
        "answer_details": [
            {
                "status": answer.status,
                "claims": [
                    {"text": claim.text, "kind": str(claim.kind)}
                    for claim in answer.claims
                ],
                "citations": [
                    {
                        "page": citation.page,
                        "quoted_span": citation.quoted_span,
                        "chunk_id": citation.chunk_id,
                    }
                    for citation in answer.citations
                ],
            }
            for answer in repository.answers_for_job(job_id)
        ],
        "report_id": str(result.report_id) if result.report_id else None,
        "report_claims": len(report.claims) if report else 0,
        "report_missing": list(report.missing_evidence) if report else [],
        "report_markdown_bytes": len(markdown or ""),
        "events": [
            {
                "seq": event.seq,
                "kind": str(event.kind),
                "payload": event.payload
                if isinstance(event.payload, dict)
                else {"raw": str(event.payload)[:400]},
            }
            for event in events
        ],
        "budget": budget.model_dump(mode="json"),
        "usage": {
            "actions": usage.actions,
            "model_calls": usage.model_calls,
            "http_requests": usage.http_requests,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "api_calls": usage.api_calls,
            "corrections": usage.corrections,
        },
        "elapsed_s": round(elapsed, 1),
    }

    (out_dir / "real-agent-run.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if markdown:
        (out_dir / "report.md").write_text(markdown, encoding="utf-8")

    print(f"停止原因     : {stop_reason}")
    print(f"最终状态     : {result.state}")
    executed = _actions_from_events(events)
    print(f"执行动作     : {len(executed)}")
    for action in executed:
        if not str(action.get("kind", "")).startswith("TOOL"):
            continue
        payload = action.get("payload") or {}
        label = (
            payload.get("question")
            or payload.get("query")
            or payload.get("title")
            or payload.get("action")
            or ""
        )
        print(f"  - {action.get('kind',''):16s} {str(label)[:62]}")
    print(f"答案         : {record['answers']}")
    print(f"报告         : claims={record['report_claims']} "
          f"markdown={record['report_markdown_bytes']}B")
    print(f"缺口         : {len(result.missing_evidence)}")
    for item in result.missing_evidence[:3]:
        print(f"  ! {str(item)[:90]}")
    print(
        f"真实用量     : actions={usage.actions} model={usage.model_calls} "
        f"http={usage.http_requests} in_tok={usage.input_tokens} "
        f"out_tok={usage.output_tokens}"
    )
    print(f"耗时         : {elapsed:.1f}s")
    print(f"\n结果目录     : {out_dir}")

    if not args.keep:
        shutil.rmtree(workspace, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
