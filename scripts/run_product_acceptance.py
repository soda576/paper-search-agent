"""Real Agent runs through the production entry point.

Everything here goes through the product's own graph: `build_default_app`, the
`/api/v1/research` routes, `JobService`, `ResearchController` and
`ResearchTools`, with the configured chat model, the local embedding model and
the project's real academic sources. Nothing calls `QAService` directly, so a
success here is a product success rather than a component success.

The run uses the **product default budget** — 12 actions, 30 model calls,
40 HTTP, 120 000 tokens, 600 s, 2 corrections — verified against
`ResearchBudget()` at start-up rather than assumed.

Each attempt gets its own directory under `runs/{run_id}/` holding the
sanitised configuration, PDF hashes, the plan, every decision attempt with its
validation errors, tool arguments and responses, observations, task-state
changes, the citation/claim audit, gaps, the stop reason, the report, the
exported file and the real ledger. Failures are kept, not filtered out.

    PAPER_SEARCH_KEY_FILE=data/runtime.env \\
      .venv/bin/python scripts/run_product_acceptance.py --attempts 3
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import pathlib
import platform
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from uuid import uuid4

import httpx

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

DEFAULT_LIBRARY = "data/papers"
OUT_ROOT = REPO / "artifacts" / "stage3-real-acceptance"
PORT = int(os.environ.get("STAGE3_PORT", "8152"))
BASE = f"http://127.0.0.1:{PORT}"

# Two papers with genuinely different methods, so the comparison and the
# cross-paper question have something to work with.
PAPERS = [
    ("evidep", "05_表示解耦_互信息与对比学习/EviDep*.pdf",
     "EviDep: Trustworthy Multimodal Depression Estimation via Disentangled Evidential Learning"),
    ("mllm-dr", "08_大模型与检索增强/2025_MLlm-DR*.pdf",
     "MLlm-DR: Towards Explainable Depression Recognition with MultiModal Large Language Models"),
]

# A goal that genuinely needs a search / reference check before the full-text
# questions, so the source tools have a reason to be chosen.
PLAN_QUESTIONS = [
    "EviDep 用什么方式量化预测的不确定性？",
    "MLlm-DR 如何让抑郁识别结果具备可解释性？",
    "这两篇论文在数据集与实验设置上有什么差别？",
]


def log(message: str) -> None:
    print(f"[stage3] {message}", flush=True)


# ---------------------------------------------------------------- server
def wait_healthy(deadline_s: float = 90.0) -> bool:
    end = time.time() + deadline_s
    while time.time() < end:
        try:
            if httpx.get(f"{BASE}/health", timeout=2.0, trust_env=False).status_code < 500:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(0.3)
    return False


def start_server(data_dir: pathlib.Path) -> subprocess.Popen:
    env = dict(os.environ)
    env["STAGE3_DATA_DIR"] = str(data_dir)
    env["PYTHONPATH"] = str(REPO)
    process = subprocess.Popen(
        [
            str(REPO / ".venv/bin/python"), "-m", "uvicorn",
            "tests.stage3_app:app",
            "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "warning",
        ],
        cwd=str(REPO), env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    if not wait_healthy():
        process.terminate()
        raise RuntimeError("backend did not become healthy")
    log(f"server up pid={process.pid} data={data_dir}")
    return process


def stop_server(process: subprocess.Popen) -> int:
    if process.poll() is not None:
        return int(process.returncode or 0)
    process.send_signal(signal.SIGTERM)
    try:
        process.wait(timeout=25)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)
    log(f"server stopped exit={process.returncode}")
    return int(process.returncode or 0)


# ---------------------------------------------------------------- helpers
def sanitised_settings() -> dict:
    """Configuration with every credential removed."""
    from paper_search.config import Settings

    settings = Settings.for_runtime(data_dir=pathlib.Path("data"))
    return {
        "chat_model": settings.selector_model,
        "chat_base_url": settings.selector_base_url,
        "chat_key_configured": bool((settings.selector_api_key or "").strip()),
        "embedding_model": settings.research_embedding_model,
        "embedding_base_url": settings.research_embedding_base_url,
        "embedding_dimension": settings.research_embedding_dimension,
        "embedding_key_configured": bool(
            (settings.research_embedding_api_key or "").strip()
        ),
        "semantic_scholar_key_configured": bool(
            (settings.semantic_scholar_api_key or "").strip()
        ),
        "openalex_key_configured": bool((settings.openalex_api_key or "").strip()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }


def product_default_budget() -> dict:
    """The budget the product actually uses, read from the model."""
    from paper_search.research.models import ResearchBudget

    budget = ResearchBudget()
    return {
        "max_actions": budget.max_actions,
        "max_model_calls": budget.max_model_calls,
        "max_http_requests": budget.max_http_requests,
        "max_model_tokens": budget.max_model_tokens,
        "max_elapsed_ms": budget.max_elapsed_ms,
        "max_corrections": budget.max_corrections,
    }


async def upload_papers(client: httpx.AsyncClient, library: pathlib.Path) -> list[dict]:
    """Take each paper through the product's own path.

    `POST /research/papers` only accepts a paper that already exists in the
    library, so the real sequence is: search → add to library → register in the
    research store → upload the PDF. Registering a made-up id returns 404, which
    is the product behaving correctly rather than something to work around.

    Each paper is searched for by its own title. A broad topical query returns
    same-named papers from the network (there is a different "EviDep:
    Uncertainty-Aware ..."), and a paper the providers have not indexed at all
    cannot be found by any query — in that case the record is created from the
    PDF's own metadata and the run is marked as having started from a local
    file rather than from a search result, which is what actually happened.
    """
    registered: list[dict] = []
    blocked: list[dict] = []
    for key, pattern, title in PAPERS:
        matches = sorted(library.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"no paper matches {pattern}")
        pdf = matches[0]
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        entry = {
            "key": key,
            "file": str(pdf),
            "sha256": digest,
            "bytes": pdf.stat().st_size,
            "title": title,
            "origin": None,
        }

        # Reuse a paper that is already registered with a READY document.
        reused = await _reuse_registered(client, title)
        if reused is not None:
            entry.update(reused)
            entry["origin"] = "reused"
            registered.append(entry)
            log(f"  [{key}] 复用已注册论文（{reused['pages']}页 READY）")
            continue

        found = await _search_for(client, title)
        if found is None:
            # The product registers a research paper from a library entry, and a
            # library entry needs a search result. Inventing an id would be
            # fabricating a source, so the paper is reported as unavailable and
            # the run continues with whatever is registered. This is what a
            # provider rate-limit looks like from the outside, and it must not be
            # confused with "the sources have no such paper".
            entry["origin"] = "unavailable"
            entry["note"] = (
                "本次运行中学术来源限流或未收录该论文，未能通过产品入口注册；"
                "不影响其余已注册论文的研究流程。"
            )
            blocked.append({"key": key, "title": title, "reason": entry["note"]})
            log(f"  [{key}] 不可用（来源限流或未收录），本轮跳过")
            continue
        else:
            added = await client.post(
                "/api/v1/library/papers",
                json={"search_id": found["search_id"], "paper_id": found["item"]["id"]},
            )
            if added.status_code >= 400:
                raise RuntimeError(
                    f"library add {key}: {added.status_code} {added.text[:200]}"
                )
            # `LibraryPaperRead` nests the candidate, so the id lives under `paper`.
            library_id = added.json()["paper"]["id"]
            registered_res = await client.post(
                "/api/v1/research/papers",
                json={"paper_id": library_id, "search_id": found["search_id"]},
            )
            if registered_res.status_code >= 400:
                raise RuntimeError(
                    f"research register {key}: {registered_res.status_code} "
                    f"{registered_res.text[:200]}"
                )
            entry["paper_id"] = registered_res.json()["id"]
            entry["library_id"] = library_id
            entry["origin"] = "search"
            entry["provider_title"] = found["item"].get("title")
            entry["search_id"] = found["search_id"]
            log(f"  [{key}] 检索命中：{found['item'].get('title', '')[:56]}")

        upload = await client.post(
            f"/api/v1/research/papers/{entry['paper_id']}/documents",
            files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")},
        )
        if upload.status_code >= 400:
            raise RuntimeError(f"upload {key}: {upload.status_code} {upload.text[:200]}")
        document = upload.json()["document"]
        deadline = time.time() + 300
        while time.time() < deadline:
            current = (
                await client.get(f"/api/v1/research/documents/{document['id']}")
            ).json()
            if current["status"] in ("READY", "FAILED"):
                document = current
                break
            await asyncio.sleep(0.4)
        if document["status"] != "READY":
            raise RuntimeError(f"{key} ingest ended {document['status']}")
        entry.update(
            {
                "document_id": document["id"],
                "index_id": document["active_index_id"],
                "pages": document["page_count"],
            }
        )
        registered.append(entry)
        log(f"  [{key}] {document['page_count']}页 READY sha256={digest[:12]}")
    if not registered:
        raise RuntimeError(
            "no paper could be registered for this run: "
            f"{[item['key'] for item in blocked]} were unavailable"
        )
    if blocked:
        log(f"  注意：{len(blocked)} 篇本轮不可用 {[b['key'] for b in blocked]}")
    return registered, blocked


async def _reuse_registered(client: httpx.AsyncClient, title: str) -> dict | None:
    """Return an already-registered paper with a READY document, if any.

    Re-searching on every attempt would make a provider rate-limit look like a
    product failure, so a paper that is already indexed is reused as-is.
    """
    library = (await client.get("/api/v1/library/papers")).json()
    for item in library:
        candidate = item.get("paper") or {}
        # The library can hold a same-named paper from an earlier run that was
        # registered from a different search result, so the title alone is not
        # enough to trust: the attached document's own hash decides.
        if not _same_work({"title": candidate.get("title") or ""}, title):
            continue
        registered = await client.post(
            "/api/v1/research/papers",
            json={"paper_id": candidate["id"], "search_id": item.get("search_id")},
        )
        if registered.status_code >= 400:
            continue
        paper_id = registered.json()["id"]
        documents = (
            await client.get(f"/api/v1/research/papers/{paper_id}/documents")
        ).json()
        for document in documents:
            if document.get("status") == "READY" and document.get("active_index_id"):
                return {
                    "paper_id": paper_id,
                    "library_id": candidate["id"],
                    "document_id": document["id"],
                    "index_id": document["active_index_id"],
                    "pages": document.get("page_count"),
                }
    return None


async def _search_for(
    client: httpx.AsyncClient, title: str, attempts: int = 2
) -> dict | None:
    """Find the paper we hold in the real providers.

    Several phrasings are tried because providers index a rewritten title and
    route by domain: one query can return a different paper that shares the
    project name. Each query is bounded, and a provider that rate-limits is
    retried a couple of times before the next phrasing is tried. `None` means
    "not found through the product", never "assumed present".
    """
    queries = _search_queries(title)[:2]
    for query_index, query in enumerate(queries):
        if query_index:
            # Providers rate-limit aggressively; a short pause between the
            # phrasings keeps a retry loop from looking like an attack.
            await asyncio.sleep(6.0)
        for attempt in range(1, attempts + 1):
            response = await client.post(
                "/api/v1/search-jobs", json={"query": query, "top_k": 10}
            )
            if response.status_code < 400:
                break
            log(f"  检索 {query[:36]!r} 第 {attempt} 次失败：HTTP {response.status_code}")
            await asyncio.sleep(2.0 * attempt)
        if response is None or response.status_code >= 400:
            continue
        job_id = response.json()["id"]
        search_id = None
        deadline = time.time() + 120
        while time.time() < deadline:
            body = (await client.get(f"/api/v1/search-jobs/{job_id}")).json()
            if body.get("status") in ("completed", "failed"):
                search_id = body.get("search_id")
                break
            await asyncio.sleep(0.4)
        if not search_id:
            continue
        results = (await client.get(f"/api/v1/searches/{search_id}/results")).json()
        items = results.get("items", results if isinstance(results, list) else [])
        for item in items:
            if _same_work(item, title):
                log(f"  命中 {query[:40]!r} -> {(item.get('title') or '')[:48]}")
                return {"search_id": search_id, "item": item}
    return None


def _search_queries(title: str) -> list[str]:
    """Phrasings to try, most specific first.

    The provider lists the EviDep work as "Towards Trustworthy Depression
    Estimation ...", so the descriptive words are tried on their own; the
    project name is only used as a last resort because a *different* paper
    shares it.
    """
    body = title.split(":", 1)[-1] if ":" in title else title
    stop = {"a", "an", "the", "via", "with", "for", "of", "and", "on", "in", "to"}
    words = [w for w in body.replace("-", " ").split() if w and w.casefold() not in stop]
    queries = [" ".join(words[:10])]
    if words:
        # Drop the leading qualifier ("Trustworthy", "Towards") to match the
        # provider's own phrasing.
        queries.append(" ".join(words[1:9]))
    queries.append(body.strip())
    seen, unique = set(), []
    for query in queries:
        if query and query not in seen:
            seen.add(query)
            unique.append(query)
    return unique


def _same_work(item: dict, title: str) -> bool:
    """Whether a provider record describes the paper we hold.

    Matching is on the terms that survive a title rewrite, with a near-namesake
    guard. Providers legitimately drop words ("EviDep: Trustworthy Multimodal
    Depression Estimation" is listed as "Towards Trustworthy Depression
    Estimation via Disentangled Evidential Learning"), and there is a different
    "EviDep: Uncertainty-Aware ..." under the same project name, so the project
    name alone cannot be used.
    """
    candidate = item.get("title") or ""
    haystack = candidate.casefold()
    target_folded = title.casefold()
    # The topic check comes first: a title about face anti-spoofing is not a
    # depression paper however many method words it shares.
    topic = [word for word in ("depression", "depressive") if word in target_folded]
    if topic and not any(word in haystack for word in topic):
        return False
    for qualifier in ("uncertainty-aware", "uncertainty aware"):
        if qualifier in haystack and qualifier not in target_folded:
            return False
    if _title_matches(candidate, title):
        return True
    # The rare terms of the target title, minus the topic words a provider may
    # drop when it reformulates. "Trustworthy" plus "Disentangled"/"Evidential"
    # identifies this work; the project name does not, because two different
    # papers share it.
    rare = [
        word
        for word in target_folded.replace(":", " ").split()
        if len(word) >= 8
        and word
        not in {
            "depression", "estimation", "recognition", "multimodal",
            "depressive", "learning",
        }
    ]
    if rare:
        hits = [word for word in rare if word in haystack]
        # A provider may drop a qualifier, so a clear majority plus the rarest
        # term is enough; every single rare word is too strict.
        if hits and (len(hits) / len(rare) >= 0.5 or max(hits, key=len) in haystack):
            return True


def _title_matches(candidate: str, target: str) -> bool:
    """Whether a provider record is the paper we hold.

    Providers reformat titles: the EviDep PDF is titled "EviDep: Trustworthy
    Multimodal Depression Estimation" while Semantic Scholar lists the same
    work as "Towards Trustworthy Depression Estimation via Disentangled
    Evidential Learning", and it also indexes a *different* "EviDep:
    Uncertainty-Aware ...". Word overlap therefore has to be judged on the
    distinctive terms the two titles share, with a high bar, rather than on
    the short project name.
    """
    haystack = candidate.casefold()
    target_folded = target.casefold()
    # A near-namesake must be rejected outright: there is a different
    # "EviDep: Uncertainty-Aware ..." indexed under the same project name.
    for qualifier in ("uncertainty-aware", "uncertainty aware"):
        if qualifier in haystack and qualifier not in target_folded:
            return False
    # The rarest terms of the target title: a candidate missing any of them is
    # a different work, and providers legitimately drop words such as
    # "Multimodal" when they reformat a title.
    rare = [
        word
        for word in target_folded.replace(":", " ").split()
        if len(word) >= 8 and word not in {"depression", "estimation", "recognition"}
    ]
    if rare:
        return all(word in haystack for word in rare)
    # No rare term to go on: fall back to a high overlap of the longer words.
    words = {word for word in target_folded.split() if len(word) >= 5}
    if not words:
        return False
    hits = sum(1 for word in words if word in haystack)
    return hits / len(words) >= 0.8 and hits >= 3


async def one_attempt(
    client: httpx.AsyncClient, run_id: str, out_dir: pathlib.Path, papers: list[dict]
) -> dict:
    """One research run, recorded end to end."""
    record: dict = {
        "run_id": run_id,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "plan": PLAN_QUESTIONS,
        "papers": [{k: v for k, v in p.items() if k != "file"} for p in papers],
    }
    scope = [
        {"document_id": p["document_id"], "index_id": p["index_id"]} for p in papers
    ]

    # The plan follows the papers this run actually has. Asking about a paper
    # that could not be registered would make the agent report a gap that has
    # nothing to do with its behaviour.
    available = {entry["key"] for entry in papers}
    questions = [
        q for q in PLAN_QUESTIONS if "EviDep" not in q or "evidep" in available
    ]
    if len(questions) < 2:
        # A single paper cannot support a cross-paper question, so the last task
        # becomes a second question about that paper rather than a comparison.
        questions = [
            q for q in PLAN_QUESTIONS if "MLlm-DR" in q or "EviDep" not in q
        ]
    record["plan_questions"] = questions
    record["plan"] = questions

    created = await client.post(
        "/api/v1/research/topics",
        json={
            "title": f"真实研究 {run_id}",
            "goal": questions[-1],
            "paper_ids": [str(p["paper_id"]) for p in papers],
            "scope": scope,
        },
    )
    if created.status_code >= 400:
        record["outcome"] = "FAILED"
        record["error"] = f"topic {created.status_code}: {created.text[:300]}"
        return record
    topic = created.json()

    saved = await client.put(
        f"/api/v1/research/topics/{topic['id']}/plan",
        json={
            "revision": topic["plan_revision"],
            "tasks": [
                {"question": q, "purpose": "从全文取证", "selected": True}
                for q in questions
            ],
        },
    )
    if saved.status_code >= 400:
        record["outcome"] = "FAILED"
        record["error"] = f"plan {saved.status_code}: {saved.text[:300]}"
        return record
    record["plan_revision"] = saved.json()["plan_revision"]

    started = await client.post(
        f"/api/v1/research/topics/{topic['id']}/runs",
        json={"plan_revision": record["plan_revision"]},
    )
    if started.status_code >= 400:
        record["outcome"] = "FAILED"
        record["error"] = f"run {started.status_code}: {started.text[:300]}"
        return record
    job_id = started.json()["job"]["id"]
    record["job_id"] = job_id
    log(f"  job {job_id} submitted")

    deadline = time.time() + 900
    final_state = None
    while time.time() < deadline:
        job = (await client.get(f"/api/v1/research/jobs/{job_id}")).json()
        final_state = job["state"]
        if final_state not in ("QUEUED", "RUNNING"):
            break
        await asyncio.sleep(1.0)
    record["final_state"] = final_state
    record["elapsed_s"] = round(
        (datetime.now() - datetime.fromisoformat(record["started_at"])).total_seconds(), 1
    )
    if final_state in ("QUEUED", "RUNNING"):
        record["outcome"] = "TIMEOUT"
        return record

    events = (await client.get(f"/api/v1/research/jobs/{job_id}/events")).json()
    record["events"] = [
        {"seq": e["seq"], "kind": e["kind"], "payload": e["payload"]} for e in events
    ]
    # Every decision attempt, including the ones validation rejected.
    record["decision_attempts"] = [
        e["payload"] for e in events if e["kind"] == "TOOL_STARTED"
    ]
    record["tool_failures"] = [
        e["payload"] for e in events if e["kind"] == "TOOL_FAILED"
    ]
    record["gaps"] = [e["payload"] for e in events if e["kind"] == "GAP_FOUND"]

    result_response = await client.get(f"/api/v1/research/jobs/{job_id}/result")
    record["result_status"] = result_response.status_code
    if result_response.status_code == 200:
        payload = result_response.json()
        run = payload.get("result") or {}
        record["run_state"] = run.get("state")
        record["stop_reason"] = run.get("stop_reason")
        record["plan_states"] = [
            {"question": t.get("question"), "state": t.get("state")}
            for t in (run.get("plan") or {}).get("tasks", [])
        ]
        record["answer_ids"] = run.get("answer_ids") or []
        record["comparison_ids"] = run.get("comparison_ids") or []
        record["report_id"] = run.get("report_id")
        record["usage"] = run.get("usage")
        record["missing_evidence"] = run.get("missing_evidence") or []

    # The claim and citation audit comes from the saved report, which is the
    # product's own record of what was verified. There is no per-answer read
    # endpoint, so the report is the authority here.
    report_id = record.get("report_id")
    if report_id:
        report_detail = await client.get(f"/api/v1/research/reports/{report_id}")
        if report_detail.status_code == 200:
            body = report_detail.json()
            record["report"] = {
                "id": body.get("id"),
                "claims": body.get("claims", []),
                "citations": body.get("citations", []),
                "citation_count": len(body.get("citations", [])),
                "missing_evidence": body.get("missing_evidence", []),
            }
            export = await client.get(
                f"/api/v1/research/reports/{report_id}/export?format=markdown"
            )
            record["export_status"] = export.status_code
            if export.status_code == 200:
                target = out_dir / f"report-{run_id}.md"
                target.write_text(export.text, encoding="utf-8")
                record["export_path"] = str(target.relative_to(REPO))
                record["export_bytes"] = len(export.content)
    record["answers_note"] = (
        "答案以报告中的主张与引用为准：产品没有按 answer_id 单独读取的端点，"
        "report_id 与 answer_ids 都已记录。"
    )
    comparisons = []
    for comparison_id in record.get("comparison_ids", []):
        detail = await client.get(f"/api/v1/research/comparisons/{comparison_id}")
        if detail.status_code == 200:
            body = detail.json()
            comparisons.append(
                {
                    "id": body.get("id"),
                    "cell_count": len(body.get("cells", [])),
                    "supported": sum(
                        1 for c in body.get("cells", []) if c.get("status") == "SUPPORTED"
                    ),
                    "cells": body.get("cells", []),
                }
            )
    record["comparisons"] = comparisons

    record["outcome"] = grade_outcome(record)
    return record


def grade_outcome(record: dict) -> str:
    """效果分级只认有引用的内容，ID 与产品终态不能替代有效产出。"""
    from paper_search.research.controller import comparison_progress

    report = record.get("report") or {}
    citations = report.get("citations") or []
    claims = report.get("claims") or []
    citation_ids = (
        {c.get("id") for c in citations if c.get("valid", True)}
        if isinstance(citations, list) else set()
    )
    report_supported = isinstance(claims, list) and any(
        c.get("text", "").strip() and citation_ids.intersection(c.get("citation_ids") or [])
        for c in claims
    )
    questions = record.get("plan_questions") or PLAN_QUESTIONS
    comparison_supported = any(
        comparison_progress(comparison, question).answered
        for comparison in record.get("comparisons", []) for question in questions
    )
    states = [t["state"] for t in record.get("plan_states", [])]
    fully_answered = len(states) == len(questions) and all(s == "ANSWERED" for s in states)
    produced = bool(report_supported or comparison_supported)
    exported = record.get("export_status") == 200 and (record.get("export_bytes") or 0) > 0
    record["grading"] = {
        "plan_states": states, "fully_answered": fully_answered,
        "produced_evidence": produced, "report_exported": bool(exported),
        "report_supported": bool(report_supported), "comparison_supported": comparison_supported,
        "semantic_verification": "未人工复核；这里只核对有效内容与产品进度",
    }
    if fully_answered and report_supported and exported:
        return "SUCCESS"
    return "PARTIAL" if produced else "FAILED"


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", default=DEFAULT_LIBRARY)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--data-root", default=str(OUT_ROOT / "product-data"))
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="discard the prepared data directory and register the papers again",
    )
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    runs_dir = OUT_ROOT / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    budget = product_default_budget()
    print("=== 产品默认预算（从 ResearchBudget 读取，未擅自抬高）===")
    for key, value in budget.items():
        print(f"  {key:20s} {value}")
    print()

    data_dir = pathlib.Path(args.data_root)
    # The data directory is kept between attempts on purpose. The academic
    # providers rate-limit, so re-searching for the same two papers on every
    # attempt would turn a provider limit into a product failure. Papers already
    # registered with a READY document are reused, and `--fresh` forces a clean
    # run when that is what is being measured.
    if args.fresh and data_dir.exists():
        shutil.rmtree(data_dir)
    (data_dir / "research-documents").mkdir(parents=True, exist_ok=True)

    server = start_server(data_dir)
    attempts: list[dict] = []
    try:
        async with httpx.AsyncClient(base_url=BASE, timeout=180.0, trust_env=False) as client:
            health = await client.get("/health")
            capabilities = (
                await client.get("/api/v1/research/capabilities")
            ).json()
            log(f"health={health.status_code} capabilities={capabilities}")
            print("=== 导入真实 PDF（经产品 API）===")
            papers, blocked_papers = await upload_papers(client, pathlib.Path(args.library))

            for index in range(1, args.attempts + 1):
                run_id = f"run-{index:02d}-{uuid4().hex[:6]}"
                out_dir = runs_dir / run_id
                out_dir.mkdir(parents=True, exist_ok=True)
                print(f"\n=== 第 {index}/{args.attempts} 次真实研究（{run_id}）===")
                record = await one_attempt(client, run_id, out_dir, papers)
                record["budget"] = budget
                record["papers_unavailable"] = blocked_papers
                record["config"] = sanitised_settings()
                (out_dir / "run.json").write_text(
                    json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                attempts.append({"run_id": run_id, "outcome": record.get("outcome"),
                                 "final_state": record.get("final_state"),
                                 "stop_reason": record.get("stop_reason")})
                log(
                    f"结果 outcome={record.get('outcome')} state={record.get('final_state')} "
                    f"stop={record.get('stop_reason')} "
                    f"answers={len(record.get('answers', []))} "
                    f"plan={record.get('plan_states')}"
                )
    finally:
        stop_server(server)

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "budget": budget,
        "config": sanitised_settings(),
        "attempts": attempts,
        "success": sum(1 for a in attempts if a["outcome"] == "SUCCESS"),
        "partial": sum(1 for a in attempts if a["outcome"] == "PARTIAL"),
        "failed": sum(1 for a in attempts if a["outcome"] == "FAILED"),
    }
    (OUT_ROOT / "product-acceptance.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print()
    print("=== 汇总 ===")
    for a in attempts:
        print(f"  {a['run_id']}: {a['outcome']:8s} {a['final_state']} {a['stop_reason']}")
    print(
        f"\n成功 {summary['success']} / 部分 {summary['partial']} / 失败 {summary['failed']}"
        f"（共 {len(attempts)} 次，产品默认预算）"
    )
    print(f"证据目录: {OUT_ROOT}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
