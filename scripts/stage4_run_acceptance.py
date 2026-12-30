"""第四轮隔离验收：正常产品入口、追加式限额登记和只增不改的运行证据。"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / "tmp/stage4/real"
OUT = ROOT / "artifacts/stage4-repair-acceptance/real"
STAGE = OUT.parent
OLD = ROOT / "artifacts/stage3-real-acceptance"
PROPOSAL = STAGE / "evaluation/normal-input-proposal.json"
REGISTRY = OUT / "attempts.jsonl"
SECRETS = []
PREFIX = "/api/v1/research"
IDENTITIES = {
    "evidep": ("35122684-9640-4255-8936-4559d2746019", "3a89dfbf-1f4b-564c-ad74-ada598d5636b", "2604.16579"),
    "mllm-dr": ("0f24337e-05b4-4877-b04f-278ddb953d2d", "45b23743-3085-537e-8725-0987946896ae", "2507.05591"),
}


def isolate():
    # 必须早于任何产品包导入；默认 app 与显式运行配置各自隔离。
    TMP.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    os.chdir(TMP)
    os.environ["PAPER_SEARCH_TEST_DATA_DIR"] = str(TMP / "default-app")
    os.environ["PAPER_SEARCH_KEY_FILE"] = str(ROOT / "data/runtime.env")
    os.environ["PYTHONPATH"] = f"{ROOT}:{ROOT / 'src'}"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["TMPDIR"] = str(TMP)
    for key in ("XDG_CACHE_HOME", "HF_HOME", "TORCH_HOME", "MPLCONFIGDIR"):
        os.environ[key] = str(TMP / "cache" / key.lower())
    os.environ["SOURCE_SNAPSHOT_MODE"] = "off"
    os.environ["SOURCE_SNAPSHOT_DIR"] = str(TMP / "source-snapshots")
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def now():
    return datetime.now(UTC).isoformat()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def safe(value):
    from paper_search.research.repository import redact_audit

    text = json.dumps(redact_audit(value), ensure_ascii=False, default=str)
    for secret in SECRETS:
        text = text.replace(secret, "[REDACTED]")
    return json.loads(text)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(safe(value), stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def fingerprint(path):
    path = Path(path)
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest(path)}


def source_version():
    files = {
        str(path.relative_to(ROOT)): digest(path)
        for tree in ("src", "scripts", "web/src")
        for path in sorted((ROOT / tree).rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }
    value = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"sha256": value, "files": files}


def baseline():
    proposal = load(PROPOSAL)
    paths = {
        ROOT / "data/research.sqlite3",
        PROPOSAL,
        STAGE / "evaluation/keyword-bonus-comparison.json",
        STAGE / "tests/repair-summary.json",
        STAGE / "browser/g-summary.json",
    }
    paths.update(p for p in OLD.rglob("*") if p.is_file())
    paths.update((ROOT / "docs/research").glob("*第四轮*.md"))
    paths.update(Path(p["pdf_path"]) for p in proposal["papers"])
    origin = fingerprint(ROOT / "data/research.sqlite3")
    assert origin["sha256"] == "da7a4592a0d6d87f72e36f093c2e10da11d24a147f27d5d28d2fb16248d05cad", (
        "原库与交接指纹不一致，停止"
    )
    save(
        OUT / "protection-before.json",
        {
            "at": now(),
            "original_db_opened_by_sqlite": False,
            "files": [fingerprint(p) for p in sorted(paths)],
            "prior_incident": "既有002迁移事故不回滚；以事故后文件为保护基线",
        },
    )


def verify_protection():
    before = load(OUT / "protection-before.json")
    changed = []
    for item in before["files"]:
        path = Path(item["path"])
        current = fingerprint(path) if path.exists() else None
        if current != item:
            changed.append({"before": item, "after": current})
    return {"at": now(), "checked": len(before["files"]), "unchanged": not changed, "changed": changed}


def readonly(path):
    con = sqlite3.connect(Path(path).as_uri() + "?mode=ro&immutable=1", uri=True)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA query_only=ON")
    return con


def backup(source, target):
    assert not Path(target).exists(), "禁止覆盖数据库"
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    src = readonly(source)
    dst = sqlite3.connect(target)
    try:
        src.backup(dst)
    finally:
        src.close()
        dst.close()


def settings_for(group):
    from paper_search.config import Settings

    settings = Settings.for_runtime(data_dir=TMP / group)
    for field in (
        "selector_api_key",
        "research_embedding_api_key",
        "semantic_scholar_api_key",
        "openalex_api_key",
        "serper_api_key",
    ):
        value = getattr(settings, field, None)
        if value and value not in SECRETS:
            SECRETS.append(value)
    return settings


def config_names(settings):
    return {
        "chat_model": settings.selector_model,
        "chat_base_url": settings.selector_base_url,
        "chat_provider": settings.selector_provider,
        "embedding_model": settings.research_embedding_model,
        "embedding_base_url": settings.research_embedding_base_url,
        "embedding_dimension": settings.research_embedding_dimension,
        "chat_configured": bool(settings.selector_api_key and settings.selector_base_url),
        "semantic_scholar_configured": bool(settings.semantic_scholar_api_key),
        "openalex_configured": bool(settings.openalex_api_key),
        "source_snapshot_mode": settings.source_snapshot_mode,
    }


def app_for(group):
    from paper_search.api import build_default_app

    return build_default_app(settings_for(group))


def entries(path=REGISTRY):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def register(group, payload, path=REGISTRY, limit=None):
    caps = {"normal": 3, "degraded": 1, "sources": 1, "ingest": 2}
    cap = caps[group] if limit is None else limit
    if group == "normal":
        assert cap <= 5
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        rows = [json.loads(line) for line in stream if line.strip()]
        used = sum(row["group"] == group for row in rows)
        if used >= cap:
            raise RuntimeError(f"{group} 已登记 {used} 次，不自动追加")
        record = {
            "attempt_id": str(uuid4()),
            "group": group,
            "ordinal": used + 1,
            "registered_before_request_at": now(),
            "status": "REQUEST_PENDING",
            **payload,
        }
        stream.seek(0, os.SEEK_END)
        stream.write(json.dumps(safe(record), ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return record


async def request(client, method, path, **kwargs):
    response = await client.request(method, PREFIX + path, **kwargs)
    if response.status_code >= 400:
        raise RuntimeError(f"API {method} {path} HTTP {response.status_code}: {response.text[:1000]}")
    return response.json()


async def all_events(client, job_id):
    result = []
    after = -1
    while True:
        page = await request(
            client, "GET", f"/jobs/{job_id}/events", params={"after_seq": after, "limit": 100}
        )
        if not page:
            break
        assert page[0]["seq"] > after
        result.extend(page)
        after = page[-1]["seq"]
    assert len({event["seq"] for event in result}) == len(result)
    return result


async def wait_job(client, jobs, job_id):
    # 等待已有 JobService 任务；不重试研究、不创建额外请求。
    await jobs.drain(timeout=660)
    job = await request(client, "GET", f"/jobs/{job_id}")
    assert job["state"] not in ("QUEUED", "RUNNING"), "任务尚未终止，保留登记并停止"
    return job


async def export_job(client, app, job_id, record, folder):
    repo = app.state.research["repository"]
    record["job"] = await request(client, "GET", f"/jobs/{job_id}")
    record["usage"] = record["job"]["usage"]
    record["input"] = repo.job_input(UUID(job_id))
    record["events"] = await all_events(client, job_id)
    record["decisions"] = [
        e
        for e in record["events"]
        if e["kind"] in ("DECISION_INPUT", "MODEL_ATTEMPT", "TOOL_STARTED", "TOOL_FAILED")
    ]
    record["answers"] = [a.model_dump(mode="json") for a in repo.answers_for_job(UUID(job_id))]
    with repo.connect() as con:
        record["audits"] = [
            json.loads(row[0])
            for row in con.execute(
                "SELECT payload_json FROM qa_attempt_audits WHERE job_id=? ORDER BY sequence", (job_id,)
            )
        ]
    raw = await client.get(PREFIX + f"/jobs/{job_id}/result")
    record["result_http_status"] = raw.status_code
    record["result"] = raw.json()
    record["comparisons"] = []
    record["reports"] = []
    record["exports"] = []
    # 引用 ID 可出现于事件、结果和完整 state 中，不依赖单一路径。
    state = repo.load_state(UUID(job_id))
    record["state"] = state.model_dump(mode="json") if state else None
    comparison_ids, report_ids = set(), set()

    def collect(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "comparison_id" and isinstance(item, str):
                    comparison_ids.add(item)
                if key == "report_id" and isinstance(item, str):
                    report_ids.add(item)
                if key == "comparison_ids" and isinstance(item, list):
                    comparison_ids.update(item)
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    collect(record)
    for item_id in sorted(comparison_ids):
        record["comparisons"].append(await request(client, "GET", f"/comparisons/{item_id}"))
    for item_id in sorted(report_ids):
        record["reports"].append(await request(client, "GET", f"/reports/{item_id}"))
        export = await client.get(PREFIX + f"/reports/{item_id}/export", params={"format": "markdown"})
        record["exports"].append(
            {"report_id": item_id, "http_status": export.status_code, "markdown": export.text}
        )
    record["finished_at"] = now()
    for key in ("events", "decisions", "answers", "audits", "comparisons", "reports", "exports", "usage"):
        save(folder / f"{key}.json", record[key])
    save(folder / "run.json", record)


def task_payloads():
    from paper_search.research.models import PlanTask

    questions = load(PROPOSAL)["subquestions"]
    fields = [["DATASET"], ["METHOD"], ["METHOD", "EXPERIMENT_SETUP"]]
    result = []
    for q, mapped in zip(questions, fields, strict=True):
        task = PlanTask(
            id=uuid5(NAMESPACE_URL, "stage4-normal-input-v1/" + q["id"]),
            question=q["question"],
            required_fields=mapped,
            purpose="按题干完整回答并引用原文；缺失证据须明确保留，不以部分字段代替整题。",
        )
        result.append(task.model_dump(mode="json"))
    return result


async def create_topic(client, paper_ids, scope, group):
    topic = await request(
        client,
        "POST",
        "/topics",
        json={
            "title": "第四轮固定三题验收-" + group,
            "goal": "完整回答三个固定问题，逐主张保留原文引用和缺口，并形成可导出的研究报告。",
            "paper_ids": paper_ids,
            "scope": scope,
        },
    )
    plan = await request(
        client, "PUT", f"/topics/{topic['id']}/plan", json={"revision": 1, "tasks": task_payloads()}
    )
    return plan, plan["plan"]


def current_scope(repo, paper_ids):
    documents = [doc for p in paper_ids for doc in repo.documents_for_paper(UUID(p))]
    return [s.model_dump(mode="json") for s in repo.active_scope([d.id for d in documents])]


def identity_check():
    from pypdf import PdfReader

    proposal = load(PROPOSAL)
    records = []
    con = readonly(OLD / "product-data/searches.sqlite3")
    try:
        for paper in proposal["papers"]:
            search_id, paper_id, arxiv_id = IDENTITIES[paper["paper_key"]]
            stored = con.execute("SELECT results_json FROM search_runs WHERE id=?", (search_id,)).fetchone()
            candidates = json.loads(stored[0])
            # 历史 results_json 是候选列表或包含 candidates 的封装。
            if isinstance(candidates, dict):
                candidates = candidates.get("candidates", candidates.get("papers", []))
            candidate = next(p for p in candidates if p["id"] == paper_id)
            assert candidate["arxiv_id"] == arxiv_id
            assert digest(paper["pdf_path"]) == paper["pdf_sha256"]
            reader = PdfReader(paper["pdf_path"])
            assert len(reader.pages) == paper["pages"]
            first = reader.pages[0].extract_text()
            assert arxiv_id + "v2" in first
            assert "".join(paper["title"].split()).casefold() in "".join(first.split()).casefold()
            records.append(
                {
                    **paper,
                    "search_id": search_id,
                    "paper_id": paper_id,
                    "candidate": candidate,
                    "first_page_text": first,
                    "identity_accepted": True,
                    "arxiv_id": arxiv_id,
                    "acceptance_basis": (
                        "PDF首页arXiv编号与历史真实候选可信标识完全一致；"
                        "保留PDF v2及候选原始元数据，不改标题或作者。"
                    ),
                    "metadata_difference": (
                        "EviDep候选为Uncertainty-Aware，PDF为Trustworthy，作者列表有差异；"
                        "按相同arXiv工作接纳，未独立联网验证版本改名史。"
                    )
                    if paper["paper_key"] == "evidep"
                    else "PDF含占位DOI；身份以arXiv编号、标题及实际PDF哈希核对，不以占位DOI确认。",
                }
            )
    finally:
        con.close()
    # 在真实PDF重新抽取文本中逐条定位提案引文，不把旧文本文件当本次原文。
    from paper_search.research.chunking import normalize_page_text

    evidence = {}

    def gather(value):
        if isinstance(value, dict):
            if "evidence_id" in value:
                evidence[value["evidence_id"]] = value
            for item in value.values():
                gather(item)
        elif isinstance(value, list):
            for item in value:
                gather(item)

    gather(proposal)
    checks = []
    for paper in proposal["papers"]:
        reader = PdfReader(paper["pdf_path"])
        pages = [normalize_page_text(page.extract_text()) for page in reader.pages]
        save(OUT / "pdf-pages" / (paper["paper_key"] + ".json"), pages)
        for key, item in evidence.items():
            if item["paper"] != paper["paper_key"]:
                continue
            text = pages[item["page"] - 1]
            quoted = normalize_page_text(item["quoted_span"])
            start = text.find(quoted)
            matched = start >= 0
            checks.append(
                {
                    "evidence_id": key,
                    "page": item["page"],
                    "paper": item["paper"],
                    "found_in_actual_pdf": matched,
                    "normalized_span_start": start,
                    "normalized_span_end": start + len(quoted) if matched else None,
                    "quoted_span": quoted,
                    "proposal_span_start": item["span_start"],
                    "proposal_span_end": item["span_end"],
                }
            )
    save(
        OUT / "gold-evidence-check.json",
        {
            "at": now(),
            "reviewer": "助手逐条原文定位复核",
            "checks": checks,
            "all_found": all(c["found_in_actual_pdf"] for c in checks),
        },
    )
    assert all(c["found_in_actual_pdf"] for c in checks), "提案引文在实际PDF无法定位，停止准备"
    save(
        OUT / "pdf-identity.json",
        {"at": now(), "reviewer": "助手原文核验，非人类用户签字", "papers": records},
    )
    return records


def check_offline_version():
    checks = [load(p) for p in OUT.glob("offline-check*.json")]
    assert any(c["passed"] and c["source_version"] == source_version() for c in checks), (
        "须先离线验证当前源码"
    )


async def prepare():
    import httpx

    check_offline_version()
    assert verify_protection()["unchanged"]
    papers = identity_check()
    for group in ("normal", "degraded"):
        backup(OLD / "product-data/searches.sqlite3", TMP / group / "searches.sqlite3")
    app = app_for("normal")
    jobs = app.state.research["jobs"]
    prepared = []
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://stage4.local", timeout=700
    ) as client:
        for p in papers:
            registered = await request(
                client, "POST", "/papers", json={"paper_id": p["paper_id"], "search_id": p["search_id"]}
            )
            assert registered["id"] == p["paper_id"]
        # 先索引MLlm-DR，再复制仅含这一篇全文的独立降级库。
        for key in ("mllm-dr", "evidep"):
            p = next(p for p in papers if p["paper_key"] == key)
            folder = OUT / "preparation" / key
            folder.mkdir(parents=True, exist_ok=False)
            reg = register(
                "ingest",
                {"paper_key": key, "source_version": source_version()["sha256"], "output_dir": str(folder)},
            )
            response = await request(
                client,
                "POST",
                f"/papers/{p['paper_id']}/documents",
                files={
                    "file": (Path(p["pdf_path"]).name, Path(p["pdf_path"]).read_bytes(), "application/pdf")
                },
            )
            save(folder / "upload.json", response)
            if response["job"]:
                job_id = response["job"]["id"]
                await wait_job(client, jobs, job_id)
                await export_job(client, app, job_id, dict(reg), folder)
            doc = await request(client, "GET", f"/documents/{response['document']['id']}")
            assert doc["status"] == "READY" and doc["active_index_id"]
            assert doc["version_hash"] == p["pdf_sha256"]
            pdf = await client.get(PREFIX + f"/documents/{doc['id']}/file")
            assert hashlib.sha256(pdf.content).hexdigest() == p["pdf_sha256"]
            repo = app.state.research["repository"]
            index = repo.index(UUID(doc["active_index_id"]))
            assert index.status == "READY"
            prepared.append(
                {
                    "paper_key": key,
                    "paper_id": p["paper_id"],
                    "document": doc,
                    "index": index.model_dump(mode="json"),
                }
            )
            if key == "mllm-dr":
                backup(TMP / "normal/research.sqlite3", TMP / "degraded/research.sqlite3")
        paper_ids = [p["paper_id"] for p in papers]
        scope = current_scope(app.state.research["repository"], paper_ids)
        assert len(scope) == 2
    degraded = app_for("degraded")
    missing_scope = current_scope(degraded.state.research["repository"], paper_ids)
    assert len(missing_scope) == 1
    save(
        OUT / "prepared.json",
        {
            "at": now(),
            "paper_ids": paper_ids,
            "papers": prepared,
            "scope": scope,
            "degraded_scope": missing_scope,
            "degraded_missing": "evidep",
            "copied_answers": False,
            "product_path": "历史searches只读备份→正常注册API→上传API→真实本地embedding INGEST JobService",
        },
    )


def freeze():
    from paper_search.research.models import ResearchBudget

    assert verify_protection()["unchanged"]
    check_offline_version()
    prep = load(OUT / "prepared.json")
    version = source_version()
    save(
        OUT / "freeze.json",
        {
            "at": now(),
            "version": version,
            "git_head": subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
            ).strip(),
            "git_status": subprocess.check_output(
                ["git", "-C", str(ROOT), "status", "--porcelain"], text=True
            ),
            "config": config_names(settings_for("normal")),
            "proposal_sha256": digest(PROPOSAL),
            "tasks": task_payloads(),
            "budget": ResearchBudget().model_dump(mode="json"),
            "prepared": prep,
            "pdf_identity_sha256": digest(OUT / "pdf-identity.json"),
            "retrieval_decision_sha256": digest(OUT / "evaluation/retrieval-decision.json"),
            "field_mapping": {
                "DATASET_SCALE": (
                    "并入DATASET且完整保留量表题干；required_facts枚举仅支持SAMPLE_COUNT，"
                    "无法编码六项事实，需助手独立逐事实复核。"
                ),
                "METRIC": (
                    "映射EXPERIMENT_SETUP；三个回归指标要求完整保留在题干，不以任务ANSWERED状态替代事实验收。"
                ),
            },
            "normal_phase_cap": 5,
            "initial_execution_cap": 3,
            "normal_attempts_before_freeze": sum(r["group"] == "normal" for r in entries()),
            "not_holdout": True,
        },
    )


def assert_frozen():
    frozen = load(OUT / "freeze.json")
    assert source_version() == frozen["version"], "冻结后源码改变，禁止静默继续或重置次数"
    assert digest(PROPOSAL) == frozen["proposal_sha256"]
    assert config_names(settings_for("normal")) == frozen["config"]
    assert task_payloads() == frozen["tasks"]
    assert verify_protection()["unchanged"]
    return frozen


async def run_group(group):
    import httpx

    frozen = assert_frozen()
    app = app_for(group)
    repo = app.state.research["repository"]
    prep = frozen["prepared"]
    scope = current_scope(repo, prep["paper_ids"])
    assert scope == prep["scope" if group == "normal" else "degraded_scope"]
    cap = 3 if group == "normal" else 1
    used = sum(row["group"] == group for row in entries())
    if used >= cap:
        raise RuntimeError("本组已登记到限额，不补跑")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://stage4.local", timeout=700
    ) as client:
        for _ in range(used, cap):
            assert_frozen()
            topic, plan = await create_topic(client, prep["paper_ids"], scope, group)
            folder = OUT / group / str(uuid4())
            folder.mkdir(parents=True, exist_ok=False)
            save(folder / "topic-plan.json", {"topic": topic, "plan": plan})
            record = register(
                group,
                {
                    "source_version": frozen["version"]["sha256"],
                    "freeze_sha256": digest(OUT / "freeze.json"),
                    "topic_id": topic["id"],
                    "scope": scope,
                    "output_dir": str(folder),
                },
            )
            save(
                folder / "request.json",
                {
                    "registration": record,
                    "body": {"plan_revision": plan["revision"]},
                    "budget": frozen["budget"],
                },
            )
            try:
                response = await request(
                    client, "POST", f"/topics/{topic['id']}/runs", json={"plan_revision": plan["revision"]}
                )
                save(folder / "submitted.json", response)
                job_id = response["job"]["id"]
                await wait_job(client, app.state.research["jobs"], job_id)
                await export_job(client, app, job_id, record, folder)
            except Exception as error:
                save(
                    folder / "runner-failure.json",
                    {"at": now(), "registration": record, "error": f"{type(error).__name__}: {error}"},
                )
                # 登记不删除；部分导出异常不能让已开始任务脱离当前生命周期。
                await app.state.research["jobs"].drain(timeout=660)
                raise


async def sources():
    from paper_search.bootstrap import build_default_service
    from paper_search.research.budget import BudgetLedger, JobContext
    from paper_search.research.models import ResearchBudget
    from paper_search.research.wiring import _make_search_adapter

    frozen = assert_frozen()
    settings = settings_for("sources")
    controller = build_default_service(settings).controller
    captured = []

    async def capture(*args, **kwargs):
        result = await controller.run(*args, **kwargs)
        captured.append(result.model_dump(mode="json"))
        return result

    wrapper = SimpleNamespace(controller=SimpleNamespace(providers=controller.providers, run=capture))
    adapter = _make_search_adapter(settings, wrapper, None)
    budget = ResearchBudget(max_http_requests=8, max_elapsed_ms=60000)
    ledger = BudgetLedger(budget)
    ctx = JobContext(job_id=uuid4(), ledger=ledger, deadline=ledger.now() + 60)
    folder = OUT / "sources" / str(uuid4())
    folder.mkdir(parents=True, exist_ok=False)
    record = register(
        "sources",
        {
            "source_version": frozen["version"]["sha256"],
            "output_dir": str(folder),
            "query": "EviDep",
            "budget": budget.model_dump(mode="json"),
        },
    )
    try:
        candidates = await adapter("EviDep", limit=5, ctx=ctx)
        record["candidates"] = [c.model_dump(mode="json") for c in candidates]
        calls = [call for execution in captured for rd in execution["rounds"] for call in rd["calls"]]
        record["outcome"] = (
            "ok"
            if candidates
            else "no_results"
            if calls and all(c["status"] == "completed" for c in calls)
            else "source_error_or_budget_blocked"
        )
    except Exception as error:
        record["outcome"] = "source_error_or_budget_blocked"
        record["error"] = f"{type(error).__name__}: {error}"
    record.update(
        executions=captured,
        usage=ledger.snapshot().model_dump(mode="json"),
        finished_at=now(),
        expansion="本组仅执行受限真实搜索，不额外扩展",
        source="生产SearchController的已注册来源", providers=list(controller.providers),
    )
    save(folder / "run.json", record)


async def offline():
    import socket
    from unittest.mock import patch

    import httpx

    from paper_search.research.models import EventKind
    from tests.research import fakes
    from tests.research.test_research_api import ScriptedModel, build_client, register_paper

    folder = OUT / "offline" / str(uuid4())
    folder.mkdir(parents=True, exist_ok=False)
    registry = folder / "attempts-fixture.jsonl"
    for _ in range(5):
        register("normal", {"fixture": True}, registry, limit=5)
    blocked = False
    try:
        register("normal", {"fixture": True}, registry, limit=5)
    except RuntimeError:
        blocked = True
    assert blocked and len(entries(registry)) == 5
    model = ScriptedModel([{"action": "STOP", "reason": "离线验证自主入口", "args": {}}])
    with patch.object(socket.socket, "connect", side_effect=AssertionError("离线检查禁止联网")):
        client_sync, research = build_client(TMP / "offline" / folder.name, model=model)
        app = client_sync.app
        paper = register_paper(research)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://stage4.local"
        ) as client:
            uploaded = await request(
                client,
                "POST",
                f"/papers/{paper.id}/documents",
                files={"file": ("a.pdf", fakes.fixture_pdf("a.pdf"), "application/pdf")},
            )
            await wait_job(client, research["jobs"], uploaded["job"]["id"])
            scope = current_scope(research["repository"], [str(paper.id)])
            assert len(scope) == 1
            topic, plan = await create_topic(client, [str(paper.id)], scope, "fixture")
            assert [t["question"] for t in plan["tasks"]] == [
                q["question"] for q in load(PROPOSAL)["subquestions"]
            ]
            job = await request(
                client, "POST", f"/topics/{topic['id']}/runs", json={"plan_revision": plan["revision"]}
            )
            job_id = job["job"]["id"]
            await wait_job(client, research["jobs"], job_id)
            for i in range(205):
                research["repository"].append_event(UUID(job_id), EventKind.GAP_FOUND, {"fixture": i})
            events = await all_events(client, job_id)
            assert len(events) >= 205
            await export_job(client, app, job_id, {"fixture": True}, folder)
    save(
        OUT / f"offline-check-{folder.name}.json",
        {
            "at": now(),
            "passed": True,
            "fixture_only": True,
            "network_calls": 0,
            "normal_attempts": 0,
            "max5_guard": blocked,
            "events_exported": len(events),
            "fixed_tasks": task_payloads(),
            "artifact_dir": str(folder),
            "source_version": source_version(),
        },
    )


def inventory():
    records = []
    for phase, base in (("stage3", OLD), ("stage4", OUT)):
        for path in sorted(base.rglob("run.json")):
            value = load(path)
            records.append(
                {
                    "phase": phase,
                    "path": str(path),
                    "sha256": digest(path),
                    "purpose": value.get("group")
                    or ("fixture离线验证" if value.get("fixture") else str(path.parent.relative_to(base))),
                    "metadata": {
                        k: v
                        for k, v in value.items()
                        if k
                        not in (
                            "events",
                            "audits",
                            "answers",
                            "comparisons",
                            "reports",
                            "exports",
                            "decisions",
                            "state",
                            "result",
                        )
                    },
                    "usage": value.get("usage", value.get("job", {}).get("usage")),
                    "version": value.get("source_version", value.get("version", value.get("fingerprint"))),
                    "legacy_raw_citation_rates_usable": False,
                }
            )
    assert sum(r["phase"] == "stage3" for r in records) == 13, "历史run数量不等于13，须核查"
    save(
        OUT / ("run-inventory-" + str(uuid4()) + ".json"),
        {
            "at": now(),
            "records": records,
            "registry": entries(),
            "limitation": "历史版本/usage缺失标null，不把旧raw引用率当验收指标；离线与真实分开。",
        },
    )


def main():
    isolate()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=[
            "baseline",
            "offline",
            "prepare",
            "freeze",
            "normal",
            "degraded",
            "sources",
            "inventory",
            "verify",
        ],
    )
    args = parser.parse_args()
    with (TMP / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == "baseline":
            baseline()
        elif args.mode == "freeze":
            freeze()
        elif args.mode == "inventory":
            inventory()
        elif args.mode == "verify":
            save(OUT / ("protection-after-" + str(uuid4()) + ".json"), verify_protection())
        else:
            funcs = {
                "offline": offline,
                "prepare": prepare,
                "normal": lambda: run_group("normal"),
                "degraded": lambda: run_group("degraded"),
                "sources": sources,
            }
            asyncio.run(funcs[args.mode]())


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # 不打印可能含凭据的完整traceback；失败文件永不覆盖。
        failure = {"at": now(), "mode": sys.argv[1:], "error": f"{type(error).__name__}: {error}"}
        save(OUT / ("runner-error-" + str(uuid4()) + ".json"), failure)
        print(json.dumps(safe(failure), ensure_ascii=False), flush=True)
        raise SystemExit(1) from None
