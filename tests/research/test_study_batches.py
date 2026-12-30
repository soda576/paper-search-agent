"""End-to-end boundaries for a single large study, with a deterministic model transport."""
import asyncio
import json

import pytest

from paper_search.research.models import EventKind, TopicRead
from tests.research import fakes
from tests.research.test_dialog_agent import Session


async def batch_session(tmp_path, size, *, empty=0):
    s = Session(tmp_path, [], n=0)
    for i in range(1, size + 1):
        candidate = fakes.fixture_paper(f"Article {i}").model_copy(update={
            "abstract": None if i == empty else f"Method number {i} uses local attention to reduce cost.",
            "arxiv_id": None,
        })
        s.papers.append(s.services["catalog"].register_candidate(candidate))
    ids = [str(p.id) for p in s.papers]
    r = await s.http.post("topics", json={"title": "Attention", "paper_ids": ids})
    assert r.status_code in (200, 201), r.text
    s.path = f"topics/{r.json()['id']}/dialog"
    return s


async def write_checked_batch(body):
    data = json.loads(body["messages"][-1]["content"])
    if "paragraphs" in data:
        return {"checks": [
            {"paragraph": i, "supported": True, "quotes": [{"source": k, "line": 1} for k in p["sources"]]}
            for i, p in enumerate(data["paragraphs"], 1)
        ]}
    excerpts = data["excerpts"]
    if data.get("columns"):
        assert len(data["selected_papers"]) <= 10
        assert {p["paper"] for p in excerpts} <= set(data["selected_papers"])
        return {"title": "局部注意力", "paragraphs": [
            {"paper": e["paper"], "heading": h, "text": "局部注意力用于减少计算开销。", "sources": [e["id"]]}
            for e in excerpts for h in data["columns"]
        ]}
    assert len(set(e["paper"] for e in excerpts)) > 10
    return {"title": "局部注意力综述", "paragraphs": [{
        "heading": "共同思路", "text": "多项工作用局部注意力控制开销。",
        "sources": [excerpts[0]["id"], excerpts[-1]["id"]], "inference": True,
    }]}


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["failure", "cancel"])
async def test_continue_from_last_verified_batch_after_failure_or_cancellation(tmp_path, stop):
    s = await batch_session(tmp_path, 13)
    entered = asyncio.Event()

    async def wait_for_cancel(_):
        entered.set()
        await asyncio.Event().wait()

    plan = {"tool": "abstracts", "format": "comparison", "columns": ["方法", "结果"]}
    s.outputs = [
        plan,
        write_checked_batch,
        write_checked_batch,
        503 if stop == "failure" else wait_for_cancel,
    ]
    job = await s.submit("把全部论文整理成对照表", ranks=list(range(2, 15)))
    if stop == "cancel":
        await asyncio.wait_for(entered.wait(), timeout=3)
        await s.http.post(f"jobs/{job}/cancel")
    first, = await s.history()
    assert first["job"]["state"] == ("FAILED" if stop == "failure" else "CANCELLED")
    assert not first["result"] and first["processed"] == 6
    assert any(e["payload"].get("processed") == 6 for e in first["events"])
    s.db.migrate()
    s.outputs = [write_checked_batch] * 4
    resume = s.path + f"/{job}/resume"
    assert (await s.http.post(resume)).status_code == 202
    old, new = await s.history()
    assert old == first and new["job"]["usage"]["model_calls"] == 4
    assert len(new["result"]["paragraphs"]) == 26
    assert set(new["result"]["paper_numbers"].values()) == set(range(2, 15))
    assert len(new["result"]["gaps"]) == 13
    assert not s.db.job_input(new["job"]["id"]).get("checkpoint")
    assert (await s.http.post(s.path + "/" + new["job"]["id"] + "/resume")).status_code == 409
    assert not s.outputs


@pytest.mark.asyncio
async def test_progress_is_not_reusable_in_a_different_or_modified_topic(tmp_path):
    s = await batch_session(tmp_path, 13)
    plan = {"tool": "abstracts", "format": "comparison", "columns": ["方法"]}
    s.outputs = [plan, write_checked_batch, write_checked_batch, 503]
    job = await s.submit("把全部论文整理成对照表")
    await s.history()
    assert (await s.http.post(f"topics/{s.topic.id}/dialog/{job}/resume")).status_code == 409
    path = s.path.removesuffix("/dialog")
    topic = (await s.http.get(path)).json()
    s.db.save_topic(TopicRead.model_validate({**topic, "paper_ids": topic["paper_ids"][1:]}))
    assert (await s.http.post(s.path + f"/{job}/resume")).status_code == 409


@pytest.mark.asyncio
async def test_large_table_checks_the_missing_cell_by_sentence_in_its_existing_retry(tmp_path):
    s = await batch_session(tmp_path, 12)
    candidate = fakes.fixture_paper("Sentence check").model_copy(update={
        "abstract": "The study uses local attention. It reduced computation cost.", "arxiv_id": None,
    })
    new = s.services["catalog"].register_candidate(candidate)
    topic = TopicRead.model_validate((await s.http.get(s.path.removesuffix("/dialog"))).json())
    s.db.save_topic(
        topic.model_copy(update={"paper_ids": [*topic.paper_ids[:3], new.id, *topic.paper_ids[4:]]})
    )

    async def omit_one(body):
        draft = await write_checked_batch(body)
        del draft["paragraphs"][3]
        return draft

    async def fix_one(body):
        data = json.loads(body["messages"][-1]["content"])
        assert data["repair_cells"] == [[4, "方法"]]
        assert [e["text"] for e in data["excerpts"]] == ["The study uses local attention.",
                                                        "It reduced computation cost."]
        return {"paragraphs": [{"paper": 4, "heading": "方法", "text": "采用局部注意力。", "sources": [1]}]}

    plan = {"tool": "abstracts", "format": "comparison", "columns": ["方法"]}
    s.outputs = [plan, omit_one, write_checked_batch, fix_one, write_checked_batch,
                 write_checked_batch, write_checked_batch]
    await s.submit("按方法整理成对照表，每篇一行。")
    turn, = await s.history()
    assert turn["job"]["usage"]["model_calls"] == 7
    assert len(turn["result"]["paragraphs"]) == 12
    assert turn["result"]["paragraphs"][3]["citations"][0]["quote"] == "The study uses local attention."


@pytest.mark.asyncio
@pytest.mark.parametrize("can_verify", [True, False])
async def test_sequence_makes_one_targeted_pass_before_pausing_with_a_small_gap(tmp_path, can_verify):
    s = await batch_session(tmp_path, 12)
    plan = {"tool": "abstracts", "format": "comparison", "columns": ["方法"]}

    async def missing(body):
        draft = await write_checked_batch(body)
        del draft["paragraphs"][2]
        return draft

    async def repair(body):
        data = json.loads(body["messages"][-1]["content"])
        assert data["selected_papers"] == [3] and data["repair_cells"] == [[3, "方法"]]
        assert all(e["paper"] == 3 for e in data["excerpts"])
        return await write_checked_batch(body) if can_verify else {"paragraphs": []}

    s.outputs = [plan, missing, write_checked_batch, {"paragraphs":[]},
                 write_checked_batch, write_checked_batch, repair]
    if can_verify:
        s.outputs.append(write_checked_batch)
    await s.submit("先按方法整理成对照表，然后写一篇综述。")
    turn, = await s.history()
    assert not s.outputs and turn["job"]["usage"]["corrections"] == 2
    assert turn["job"]["state"] == "PARTIAL"  # The user did not approve abstracts.
    assert any(g.startswith("仅依据摘要") for g in turn["result"]["gaps"])
    assert len(turn["result"]["paragraphs"]) == (12 if can_verify else 11)
    assert any("论文 3 未核实" in g for g in turn["result"]["gaps"]) != can_verify
    if can_verify:
        assert turn["result"]["paragraphs"][2]["citations"][0]["paper_id"] == str(s.papers[2].id)


@pytest.mark.asyncio
async def test_sequence_only_follows_up_on_remaining_cells_after_verified_progress(tmp_path):
    s = await batch_session(tmp_path, 12)

    async def omit_two(body):
        draft = await write_checked_batch(body)
        del draft["paragraphs"][:2]
        return draft

    async def partial(body):
        draft = await write_checked_batch(body)
        draft["paragraphs"][1]["text"] = "准确率为 99.5%。"
        return draft

    s.outputs = [{"tool": "abstracts", "format": "comparison", "columns": ["方法"]},
                 omit_two, write_checked_batch, {"paragraphs": []}, write_checked_batch, write_checked_batch,
                 partial, write_checked_batch, write_checked_batch, write_checked_batch]
    await s.submit("先按方法整理成对照表，然后写综述。")
    turn, = await s.history()
    assert len(turn["result"]["paragraphs"]) == 12
    assert turn["job"]["usage"]["corrections"] == 3
    last = json.loads(s.models[-2]["messages"][-1]["content"])
    assert last["selected_papers"] == [2] and last["repair_cells"] == [[2, "方法"]]
    assert "99.5%" in str(last["revision"]["issues"])
    assert all(g.startswith("仅依据摘要") for g in turn["result"]["gaps"])


@pytest.mark.asyncio
async def test_failed_cell_keeps_specific_feedback_until_reverified(tmp_path):
    s = await batch_session(tmp_path, 12)
    plan = {"tool": "abstracts", "format": "comparison", "columns": ["方法", "指标"]}

    async def wrong_number(body):
        draft = await write_checked_batch(body)
        for block in draft["paragraphs"]:
            if block["paper"] == 3 and block["heading"] == "指标":
                block["text"] = "准确率为 98.7%。"
        return draft

    s.outputs = [plan, wrong_number, write_checked_batch, wrong_number, write_checked_batch,
                 write_checked_batch, write_checked_batch, {"paragraphs": []}]
    job = await s.submit("先按方法和指标整理成对照表，再写综述。")
    original, = await s.history()
    assert len(original["result"]["paragraphs"]) == 23
    s.outputs = [{"paragraphs": []}]
    assert (await s.http.post(s.path + f"/{job}/resume")).status_code == 202
    _, pending = await s.history()
    assert pending["result"]["paragraphs"] == original["result"]["paragraphs"]
    s.outputs = [write_checked_batch, write_checked_batch]
    assert (await s.http.post(s.path + "/" + pending["job"]["id"] + "/resume")).status_code == 202
    _, _, filled = await s.history()
    for raw in s.models[7:10]:
        data = json.loads(raw["messages"][-1]["content"])
        assert data["repair_cells"] == [[3, "指标"]] and data["columns"] == ["指标"]
        assert data["selected_papers"] == [3] and set(data["papers"]) == {"3"}
        assert "98.7%" in str(data["revision"]["issues"])
    result = filled["result"]
    assert len(result["paragraphs"]) == 24
    assert "98.7%" not in str(result) and all(g.startswith("仅依据摘要") for g in result["gaps"])


@pytest.mark.asyncio
async def test_full_50_paper_table_preserves_ranks_quotes_and_csv(tmp_path):
    s = await batch_session(tmp_path, 50)
    plan = {"tool": "abstracts", "format": "comparison", "columns": ["方法", "目标"], "papers": [73]}
    s.outputs = [plan] + [write_checked_batch] * 40
    job = await s.submit("把这五十篇论文按方法、目标整理成对照表", ranks=list(range(73, 123)))
    turn, = await s.history()
    r = turn["result"]
    assert turn["events"][-1]["kind"] == "FINISHED"
    assert turn["job"]["state"] == "PARTIAL"  # Abstract-only work stays explicitly qualified.
    assert len(r["paragraphs"]) == 100
    assert r["matrix"]["paper_ids"] == [str(p.id) for p in s.papers]
    for i, block in enumerate(r["paragraphs"]):
        cite, = block["citations"]
        assert cite["paper_id"] == str(s.papers[i // 2].id)
        assert cite["quote"] == s.papers[i // 2].candidate.abstract
        assert block["heading"] == ["方法", "目标"][i % 2]
    table = await s.http.get(f"jobs/{job}/export?format=matrix")
    assert table.status_code == 200 and len(table.text.splitlines()) == 51
    assert table.text.splitlines()[-1].startswith("122,")
    assert all(not n or not k.startswith("held_") for k, n in turn["job"]["usage"].items())


@pytest.mark.asyncio
async def test_cross_batch_review_carries_independent_sources_and_names_unread_paper(tmp_path):
    s = await batch_session(tmp_path, 13, empty=7)
    s.outputs = [{"tool": "abstracts", "format": "review"}] + [write_checked_batch] * 40
    job = await s.submit("依据全部论文写一篇综述，保留每篇原文依据。")
    turn, = await s.history()
    r = turn["result"]
    assert r["format"] == "review" and not r["matrix"]
    assert r["evidence_start"] == 1
    assert r["paragraphs"][0]["heading"] == "共同思路"
    assert len(r["paragraphs"]) == 13
    assert any("Article 7" in g for g in r["gaps"])
    assert [b["citations"][0]["paper_id"] for b in r["paragraphs"][1:]] == [
        str(p.id) for i, p in enumerate(s.papers, 1) if i != 7
    ]
    md = await s.http.get(f"jobs/{job}/export?format=md")
    assert md.status_code == 200 and "逐篇依据" in md.text
    assert not s.downloads


@pytest.mark.asyncio
async def test_reuse_checked_large_matrix_once_without_regenerating_or_losing_rows(tmp_path):
    s = await batch_session(tmp_path, 13)
    s.outputs = [{"tool": "abstracts", "format": "comparison", "columns": ["方法", "结果"]}] + [
        write_checked_batch
    ] * 10
    first = await s.submit("按方法、结果整理成对照表")
    table, = await s.history()
    assert len(table["result"]["paragraphs"]) == 26
    s.outputs = [{"tool": "reuse", "format": "review"}, write_checked_batch, write_checked_batch]
    job = await s.submit("复用对照表的证据，基于全部论文做综述", parent_id=first)
    turn = (await s.history())[-1]
    r = turn["result"]
    assert turn["job"]["usage"]["model_calls"] == 3 and r
    assert r["evidence_start"] == 1
    assert len(r["paragraphs"]) == 14
    assert r["paragraphs"][1]["citations"] == table["result"]["paragraphs"][0]["citations"]
    assert r["paragraphs"][-1]["citations"] == table["result"]["paragraphs"][-1]["citations"]
    md = await s.http.get(f"jobs/{job}/export?format=md")
    assert "逐篇依据" in md.text and r"\[13\] Article 13" in md.text.split("参考文献")[0]
    assert not s.outputs


@pytest.mark.asyncio
async def test_50_paper_sequence_keeps_the_verified_rows_when_the_planner_defaults_to_read(tmp_path):
    s = await batch_session(tmp_path, 50)
    table = {"tool": "abstracts", "format": "comparison", "columns": ["方法"]}
    writer = [{"tool": "read", "format": "review"}, write_checked_batch, write_checked_batch]
    s.outputs = [table] + [write_checked_batch] * 18 + writer + writer
    await s.submit("先把这五十篇论文按方法整理成对照表，然后写综述，最后给出研究方案。", allow_abstracts=True)
    turns = await s.history()
    assert [t["job"]["usage"]["model_calls"] for t in turns] == [19, 3, 3]
    assert [t["result"]["format"] for t in turns] == ["comparison", "review", "proposal"]
    for t in turns[1:]:
        assert t["result"]["paragraphs"][1:] == turns[0]["result"]["paragraphs"]
        assert t["result"]["gaps"] == turns[0]["result"]["gaps"]


@pytest.mark.asyncio
async def test_large_proposal_sees_the_review_sources_first_without_discarding_any_paper(tmp_path):
    s = await batch_session(tmp_path, 13)
    table = {"tool": "abstracts", "format": "comparison", "columns": ["方法"]}

    async def proposal(body):
        data = json.loads(body["messages"][-1]["content"])
        assert {p["paper"] for p in data["excerpts"]} == set(range(1,14))
        assert [p["paper"] for p in data["excerpts"][:2]] == [1,13]
        assert any("聚焦的研究方案" in msg["content"] for msg in body["messages"] if msg["role"] == "system")
        return await write_checked_batch(body)

    s.outputs = [table] + [write_checked_batch] * 6
    s.outputs.extend([{"tool": "read", "format": "review"}, write_checked_batch, write_checked_batch,
                      {"tool": "read", "format": "proposal"}, proposal, write_checked_batch])
    await s.submit("先按方法整理成对照表，再写综述，最后给出研究方案。", allow_abstracts=True)
    turns = await s.history()
    assert len(turns) == 3 and turns[2]["result"] and turns[2]["result"]["evidence_start"] == 1


@pytest.mark.asyncio
async def test_explicit_reuse_of_a_large_table_does_not_lose_checked_rows_if_synthesis_has_no_support(
    tmp_path,
):
    s = await batch_session(tmp_path, 12)
    table = {"tool": "abstracts", "format": "comparison", "columns": ["方法"]}
    s.outputs = [table] + [write_checked_batch] * 4
    first = await s.submit("整理成对照表")
    parent, = await s.history()
    s.outputs = [{"tool": "read", "format": "review"}, {"title": "", "paragraphs": []}]
    await s.submit("复用已核对的依据写综述", parent_id=first)
    _, turn = await s.history()
    assert turn["job"]["state"] == "PARTIAL"
    assert turn["result"]["paragraphs"] == parent["result"]["paragraphs"]
    assert turn["result"]["evidence_start"] == 0
    assert "正文" in turn["result"]["gaps"][-1]


@pytest.mark.asyncio
@pytest.mark.parametrize("last", [True, False])
async def test_evidence_only_does_not_count_as_a_completed_deliverable(tmp_path, last):
    s = await batch_session(tmp_path, 12)
    table = {"tool": "abstracts", "format": "comparison", "columns": ["方法"]}
    s.outputs = (
        [table] + [write_checked_batch] * 4 + [{"tool": "read", "format": "review"}, {"paragraphs": []}]
    )
    question = "先按方法整理成对照表，然后写一篇综述" + ("" if last else "，最后给出研究方案。")
    await s.submit(question, allow_abstracts=True)
    _, second = await s.history()
    assert second["result"]["evidence_start"] == 0
    job_id = second["job"]["id"]
    if last:
        assert (await s.http.get(f"jobs/{job_id}/export?format=zip")).status_code == 409
    else:
        answer = await s.http.post(s.path, json={"question": question, "parent_id": job_id, "stage": 2})
        assert answer.status_code == 409


def test_longest_paper_name_wins_without_erasing_a_separately_named_shorter_paper():
    from paper_search.research.dialog import _mentions
    names = {"swin transformer": 1, "video swin transformer": 2}
    assert _mentions("本文提出 Video Swin Transformer。", names) == {2}
    assert _mentions("比较 Video Swin Transformer 和 Swin Transformer。", names) == {1, 2}


@pytest.mark.asyncio
async def test_history_includes_the_end_of_runs_with_over_a_hundred_events(tmp_path):
    s = Session(tmp_path, [])

    async def plan(_):
        for i in range(105):
            s.db.append_event(job, EventKind.TOOL_STARTED, {"label": str(i)})
        return {"tool": "abstracts", "format": "comparison", "columns": ["方法"]}

    s.outputs = [plan, write_checked_batch, write_checked_batch]
    job = await s.submit("请给出对照表")
    turn, = await s.history()
    assert turn["events"][-1]["seq"] > 105
    assert turn["events"][-1]["kind"] == "FINISHED" and turn["result"]
