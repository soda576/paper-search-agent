"""第四轮：两个真实进程完整比对已完成 fixture 任务，不生成新答案。"""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "tmp/stage4/ui"
OUT = ROOT / "artifacts/stage4-repair-acceptance/restart"
PORT = int(os.environ.get("RESTART_PROBE_PORT", "8148"))
BASE = f"http://127.0.0.1:{PORT}"
OPENER = build_opener(ProxyHandler({}))


def get(path):
    with OPENER.open(BASE + path, timeout=3) as response:
        return json.load(response)


def reachable():
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", PORT)) == 0


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def snapshot(job_id, data_dir):
    result = get(f"/api/v1/research/jobs/{job_id}/result")
    assert result["result"]["state"] in ("COMPLETED", "PARTIAL")
    report = get(f"/api/v1/research/reports/{result['result']['report_id']}")
    events = get(f"/api/v1/research/jobs/{job_id}/events")
    with sqlite3.connect((data_dir / "research.sqlite3").as_uri() + "?mode=ro", uri=True) as connection:
        rows = connection.execute(
            "SELECT payload_json FROM qa_attempt_audits WHERE job_id=? ORDER BY sequence",
            (job_id,),
        ).fetchall()
    audits = [json.loads(row[0]) for row in rows]
    assert report["claims"] and report["citations"] and events and audits
    return {"result": result, "report": report, "events": events, "audits": audits}


def main():
    source = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else ROOT / "artifacts/stage4-repair-acceptance/browser/green/completed-task.json"
    )
    evidence = json.loads(source.read_text())
    data_dir = Path(evidence["dataDir"]).resolve()
    assert data_dir.is_relative_to(UI), "只允许第四轮测试副本"
    assert (data_dir / "research.sqlite3").is_file()
    assert not reachable(), "端口已占用，禁止接管其他服务"
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "before.json").exists(), "禁止覆盖已有重启证据"
    work = UI / "restart"
    work.mkdir(exist_ok=True)
    env = dict(os.environ)
    for key in list(env):
        if any(token in key for token in ("API_KEY", "BASE_URL", "PROXY")) or key in (
            "PAPER_SEARCH_KEY_FILE",
            "LOCAL_PAPER_CORPUS_PATH",
            "SOURCE_SNAPSHOT_DIR",
        ):
            env.pop(key)
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, (ROOT, ROOT / "src", UI))),
        PAPER_SEARCH_TEST_DATA_DIR=str(work / "default-app"),
        RESTART_PROBE_DATA_DIR=str(data_dir),
        PYTHONDONTWRITEBYTECODE="1",
        TMPDIR=str(work),
    )
    command = [
        str(ROOT / ".venv/bin/python"),
        "-m",
        "uvicorn",
        "tests.restart_app:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
    ]
    summary = {
        "generator": evidence["model"],
        "real_model_calls": 0,
        "data_dir": str(data_dir),
        "source": str(source),
        "command": command,
        "cwd": str(work),
        "pids": [],
        "stopped_unreachable": [],
    }
    snapshots = []
    for label in ("before", "after"):
        with (OUT / f"{label}-server.log").open("w") as log:
            process = subprocess.Popen(command, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
            summary["pids"].append(process.pid)
            try:
                deadline = time.monotonic() + 30
                while True:
                    if process.poll() is not None:
                        raise RuntimeError("重启探针服务器启动失败")
                    try:
                        get("/health")
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.1)
                content = snapshot(evidence["jobId"], data_dir)
                snapshots.append(content)
                (OUT / f"{label}.json").write_text(json.dumps(content, ensure_ascii=False, indent=2))
            finally:
                stop(process)
        summary["stopped_unreachable"].append(not reachable())
        assert not reachable(), "停止后端口仍可访问"
    summary["equal"] = {key: snapshots[0][key] == snapshots[1][key] for key in snapshots[0]}
    summary["equal_to_browser_completed_task"] = {
        key: snapshots[0][key] == evidence[key] for key in ("result", "report", "events")
    }
    summary["distinct_pids"] = summary["pids"][0] != summary["pids"][1]
    summary["verified"] = (
        all(summary["equal"].values())
        and all(summary["equal_to_browser_completed_task"].values())
        and summary["distinct_pids"]
        and all(summary["stopped_unreachable"])
    )
    (OUT / "restart-verification.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["verified"] else 1


if __name__ == "__main__":
    sys.exit(main())
