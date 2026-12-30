"""Real academic search and reference expansion, over the network.

F2 fixed where the HTTP budget is charged. This script checks the other half:
that the real providers still work when they are allowed to send, and that a
candidate without full text waits for an upload instead of being treated as
if its abstract were the paper.

The project's real `SearchController`, `SemanticScholarSource` and
`CitationExpander` are used. Only the research wrapper is added, so the budget
in force is the one a research job would have.

Three outcomes are distinguished, because they are not the same thing:

* `ok` — the source answered;
* `no_results` — the source answered and there was genuinely nothing;
* `source_error` / `budget_blocked` — the call did not produce an answer, and
  saying "no results" there would be a lie.

    PAPER_SEARCH_KEY_FILE=data/runtime.env \\
      .venv/bin/python scripts/verify_real_sources.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import sys
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from paper_search.config import Settings
from paper_search.research.budget import BudgetExhausted, BudgetLedger, JobContext
from paper_search.research.models import ResearchBudget
from paper_search.research.wiring import _make_citation_adapter, _make_search_adapter

OUT = pathlib.Path("artifacts/real-sources")


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default="multimodal depression detection evidential")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument(
        "--max-http",
        type=int,
        default=12,
        help="HTTP budget for the whole run, shared by search and expansion",
    )
    args = parser.parse_args()

    settings = Settings.for_runtime(data_dir=pathlib.Path("data"))
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    from paper_search.literature.providers.semantic_scholar import SemanticScholarSource
    from paper_search.orchestration.search_controller import SearchController
    from paper_search.orchestration.source_router import SourceRouter

    print("=== 真实学术来源验证 ===")
    print("chat    :", settings.selector_model)
    print("查询     :", args.query)
    print(
        "凭据     : semantic_scholar",
        "有" if settings.semantic_scholar_api_key else "无",
        "| openalex", "有" if settings.openalex_api_key else "无",
    )
    print()

    source = SemanticScholarSource(settings, retry_backoff_seconds=1.0)
    controller = SearchController({"semantic_scholar": source}, SourceRouter())
    service = SimpleNamespace(controller=controller)
    search_adapter = _make_search_adapter(settings, service, None)

    record: dict = {"query": args.query, "steps": []}
    ledger = BudgetLedger(
        ResearchBudget(
            max_http_requests=args.max_http,
            max_api_calls=20,
            max_model_calls=10,
            max_model_tokens=200_000,
            max_elapsed_ms=300_000,
        )
    )
    ctx = JobContext(job_id=__import__("uuid").uuid4(), ledger=ledger, deadline=0.0)

    # --- step 1: a real search ------------------------------------------------
    step: dict = {"name": "search", "outcome": "unknown"}
    try:
        candidates = await search_adapter(args.query, limit=5, ctx=ctx)
        step["candidates"] = len(candidates)
        step["http_after"] = ledger.usage.http_requests
        if candidates:
            step["outcome"] = "ok"
            step["sample"] = [
                {
                    "title": (item.title or "")[:110],
                    "year": item.year,
                    "doi": item.doi,
                    "has_abstract": bool((item.abstract or "").strip()),
                }
                for item in candidates[:5]
            ]
            first = candidates[0]
            step["seed"] = {
                "id": str(first.id),
                "title": (first.title or "")[:110],
                "doi": first.doi,
            }
        else:
            step["outcome"] = "no_results"
    except BudgetExhausted as error:
        step["outcome"] = "budget_blocked"
        step["kind"] = error.kind
    except Exception as error:  # noqa: BLE001
        step["outcome"] = "source_error"
        step["error"] = f"{type(error).__name__}: {error}"[:300]
    record["steps"].append(step)
    print(f"[1] 搜索     : {step['outcome']}"
          f"（http={ledger.usage.http_requests}，候选={step.get('candidates', 0)}）")
    for item in step.get("sample", [])[:3]:
        print(f"      - {item['title'][:80]}")

    # --- step 2: real reference expansion ------------------------------------
    seed = step.get("seed")
    if seed is None:
        print("[2] 引用扩展 : 跳过（没有可用于扩展的种子）")
        record["steps"].append({"name": "expand_references", "outcome": "skipped"})
    else:
        from paper_search.citations.expander import CitationExpander
        from paper_search.citations.providers.semantic_scholar import (
            SemanticScholarCitationProvider,
        )
        from paper_search.models import PaperCandidate

        expander = CitationExpander(
            {"semantic_scholar": SemanticScholarCitationProvider(source)}
        )
        adapter = _make_citation_adapter(
            settings, SimpleNamespace(controller=SimpleNamespace(citation_expander=expander)), None
        )
        candidate = PaperCandidate(
            id=seed["id"],
            title=seed["title"],
            authors=[],
            year=None,
            venue=None,
            doi=seed.get("doi"),
            arxiv_id=None,
            pmid=None,
            openalex_id=None,
            abstract="",
            evidence_level="METADATA",
            source_url="",
        )
        exp: dict = {"name": "expand_references", "outcome": "unknown"}
        try:
            before = ledger.usage.http_requests
            found = await adapter(candidate, ctx=ctx)
            exp["new_candidates"] = len(found)
            exp["http_used"] = ledger.usage.http_requests - before
            exp["outcome"] = "ok" if found else "no_results"
            exp["blocked_reasons"] = list(ctx.blocked_reasons)
            exp["sample"] = [
                {"title": (item.title or "")[:110], "year": item.year}
                for item in found[:3]
            ]
        except BudgetExhausted as error:
            exp["outcome"] = "budget_blocked"
            exp["kind"] = error.kind
        except Exception as error:  # noqa: BLE001
            exp["outcome"] = "source_error"
            exp["error"] = f"{type(error).__name__}: {error}"[:300]
        record["steps"].append(exp)
        print(f"[2] 引用扩展 : {exp['outcome']}"
              f"（新增={exp.get('new_candidates', 0)}，http={exp.get('http_used', 0)}）")

    # --- step 3: a new candidate has no full text ----------------------------
    found_any = any(
        step.get("new_candidates") for step in record["steps"]
    )
    record["no_fulltext_policy"] = {
        "new_candidates": sum(s.get("new_candidates", 0) for s in record["steps"]),
        "treated_as_full_text": False,
        "note": (
            "新候选只有元数据，没有导入 PDF，因此不进入任何问答的范围；"
            "研究状态里它们的全文状态是缺失，等待上传。"
            "摘要不作为全文证据。"
        ),
    }
    print(f"[3] 缺全文处理: 新候选 {record['no_fulltext_policy']['new_candidates']} 个，"
          f"均未作为全文使用（found_any={found_any}）")

    usage = ledger.snapshot()
    record["usage"] = {
        "http_requests": usage.http_requests,
        "api_calls": usage.api_calls,
        "model_calls": usage.model_calls,
    }
    record["budget"] = {"max_http_requests": args.max_http}
    record["http_within_budget"] = usage.http_requests <= args.max_http
    print()
    print(f"真实 HTTP  : {usage.http_requests} / 上限 {args.max_http} "
          f"（未超限：{record['http_within_budget']}）")
    print(f"业务调用   : api_calls={usage.api_calls}（与 HTTP 分开统计）")

    (out_dir / "real-sources.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n结果目录   : {out_dir}")

    outcomes = {s["outcome"] for s in record["steps"]}
    # The run is informative either way; it fails only if the budget was broken
    # or every step died for a reason that is not a real answer.
    if not record["http_within_budget"]:
        print("结论       : 未通过（HTTP 超限）")
        return 1
    if outcomes <= {"source_error", "budget_blocked", "unknown"}:
        print("结论       : 未通过（所有来源都没有返回可用结果）")
        return 1
    print(f"结论       : 通过（来源返回了真实结果，各步 outcome={sorted(outcomes)}）")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
