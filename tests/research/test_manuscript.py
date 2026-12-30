import json
import os
import sys
from uuid import uuid4

import pytest

from tests.research.test_dialog_agent import CHECK, DRAFT, PLAN, Session


@pytest.mark.asyncio
async def test_edit_sends_only_selected_text_and_never_changes_saved_draft(tmp_path):
    s = Session(tmp_path, [{"text": "研究纳入 12 个样本。"}])
    path = f"topics/{s.topic.id}/manuscript"
    saved = (await s.http.put(path, json={
        "revision": 0, "tex": "% confidential\n这项研究一共包含 12 个样本。", "comments": [],
    })).json()
    selection = {"quote": "这项研究一共包含 12 个样本。", "instruction": "请改简洁"}
    response = await s.http.post(path + "/suggestion", json=selection)
    assert response.status_code == 200
    assert response.json() == {"text": "研究纳入 12 个样本。"}
    assert json.loads(s.models[0]["messages"][-1]["content"]) == selection
    assert "confidential" not in str(s.models)
    assert (await s.http.get(path)).json() == saved
    assert (await s.http.post(path + "/suggestion", json={**selection, "tex": "x"})).status_code == 422
    assert (await s.http.post(f"topics/{uuid4()}/manuscript/suggestion", json=selection)).status_code == 404
    assert len(s.models) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output",
    [r"\input{file}", "结果达到 99.9%。", "这是正文[9]。", "\x60\x60\x60tex\n正文\n\x60\x60\x60", 503],
)
async def test_suggestion_rejects_commands_changed_figures_unknown_references_and_provider_details(
    tmp_path, output
):
    s = Session(tmp_path, [output if isinstance(output, int) else {"text": output}])
    path = f"topics/{s.topic.id}/manuscript/suggestion"
    payload = {"quote": "正文内容", "instruction": "精简"}
    assert (await s.http.post(path, json={**payload, "quote": r"\ref{fig}"})).status_code == 422
    assert not s.models
    response = await s.http.post(path, json=payload)
    assert response.status_code in (422, 503) and len(s.models) == 1
    assert "secret" not in response.text


@pytest.mark.asyncio
async def test_local_revision_anchors_conflicts_and_immutable_research(tmp_path):
    s = Session(tmp_path, [PLAN, DRAFT, CHECK])
    job = await s.submit()
    original, = await s.history()
    path = f"topics/{s.topic.id}/manuscript?job_id={job}"
    template = (await s.http.get(path)).json()
    assert template["revision"] == 0 and template["comments"] == []
    assert template["tex"] == (await s.http.get(f"jobs/{job}/export?format=tex")).text
    comment = {"start": 8, "quote": "核对样本", "text": "请按原文复核。", "resolved": False}
    edited = {"revision": 0, "tex": "% 第一版   核对样本\n" + template["tex"], "comments": [comment]}
    saved = await s.http.put(path, json=edited)
    assert saved.status_code == 200
    assert saved.json()["revision"] == 1
    assert (await s.http.put(path, json=edited)).status_code == 409
    s.db.migrate()
    assert (await s.http.get(path)).json() == saved.json()
    edited.update(revision=1, tex="% 第二版\n" + edited["tex"])
    comment.update(resolved=True, start=14)
    assert (await s.http.put(path, json=edited)).json()["revision"] == 2
    assert (await s.http.get(path + "&revision=1")).json() == saved.json()
    assert (await s.http.get(path + "&revision=0")).json() == template
    assert (await s.http.get(path + "&revision=3")).status_code == 404
    assert (await s.http.get(path)).json()["comments"] == [comment]
    assert (await s.history())[0]["result"] == original["result"]
    assert len(s.models) == 3


@pytest.mark.asyncio
async def test_manual_manuscript_separate_from_job_and_other_topics(tmp_path):
    s = Session(tmp_path, [PLAN, DRAFT, CHECK])
    job = await s.submit()
    await s.history()
    second = (await s.http.post("topics", json={"title": "Other", "paper_ids": [str(s.papers[0].id)]})).json()
    path = f"topics/{second['id']}/manuscript"
    doc = (await s.http.get(path)).json()
    assert r"\begin{document}" in doc["tex"] and doc["revision"] == 0
    payload = {"revision": 0, "tex": "  local\n", "comments": []}
    assert (await s.http.put(path, json=payload)).json()["tex"] == "  local\n"
    assert (await s.http.get(path + f"?job_id={job}")).status_code == 404
    assert (await s.http.put(path + f"?job_id={job}", json=payload)).status_code == 404
    assert (await s.http.put(path, json={**payload, "tex": ""})).status_code == 422
    assert (await s.http.get(f"topics/{s.topic.id}/manuscript")).json()["revision"] == 0
    assert (await s.http.get(f"topics/{uuid4()}/manuscript")).status_code == 404
    assert len(s.models) == 3


@pytest.mark.asyncio
async def test_preview_has_a_clear_local_only_fallback(tmp_path, monkeypatch):
    s = Session(tmp_path, [])
    monkeypatch.setenv("PATH", str(tmp_path))
    response = await s.http.post("manuscripts/preview", json={"tex": "raw"})
    assert response.status_code == 503 and "Tectonic" in response.json()["detail"]["message"]
    assert (await s.http.post("manuscripts/preview", json={"tex": ""})).status_code == 422
    assert not s.models


@pytest.mark.skipif(sys.platform != "darwin" or not os.getenv("TEST_LOCAL_TECTONIC"),
                    reason="requires macOS, Tectonic and a populated local ctex bundle")
@pytest.mark.asyncio
async def test_real_local_pdf_and_syntax_error(tmp_path):
    s = Session(tmp_path, [])
    template = (await s.http.get(f"topics/{s.topic.id}/manuscript")).json()["tex"]
    pdf = await s.http.post("manuscripts/preview", json={"tex": template})
    assert pdf.content.startswith(b"%PDF-") and pdf.headers["content-type"] == "application/pdf"
    bad = await s.http.post(
        "manuscripts/preview", json={"tex": template.replace("标题", r"\InvalidControlMacro")}
    )
    assert bad.status_code == 422 and "第 3 行" in bad.json()["detail"]["message"]
    assert not s.models
