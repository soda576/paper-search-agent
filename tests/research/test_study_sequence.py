"""One instruction can request several independent, verified and recoverable results."""

import asyncio
import json
from io import BytesIO
from uuid import UUID
from zipfile import ZipFile

import pytest

from tests.research.test_dialog_agent import CHECK, DRAFT, PLAN, Session

QUESTION = "先按方法整理成对照表，再写一篇中文综述，最后给出研究方案。"
TABLE = [{**PLAN, "columns": ["方法"]}, {"title": "对照表", "paragraphs": [
    {**DRAFT["paragraphs"][0], "paper": 2, "heading": "方法"},
]}, CHECK]
TEXT = [PLAN, DRAFT, CHECK]


@pytest.mark.asyncio
async def test_one_request_creates_three_real_versions_and_reuses_the_same_document(tmp_path):
    s = Session(tmp_path, TABLE + TEXT + TEXT)
    first = await s.submit(QUESTION, ranks=[2])
    rows = await s.history()
    assert [t["job"]["state"] for t in rows] == ["COMPLETED"] * 3
    assert [t["result"]["format"] for t in rows] == ["comparison", "review", "proposal"]
    assert [t["stage"] for t in rows] == [0, 1, 2]
    assert all(t["sequence"] == ["matrix", "review", "proposal"] for t in rows)
    assert rows[0]["result"]["matrix"] and not rows[1]["result"]["matrix"]
    assert [t["parent_id"] for t in rows] == [None, first, rows[1]["job"]["id"]]
    assert len(s.models) == 9 and len(s.downloads) == 1
    for n, turn in enumerate(rows):
        assert turn["ranks"] == [2] and turn["question"] == QUESTION
        r = await s.http.get("jobs/" + turn["job"]["id"] + "/export?format=md")
        assert r.status_code == 200 and "[2" in r.text
        if n:
            data = json.loads(s.models[n * 3]["messages"][-1]["content"])
            assert data["previous"]["title"] == rows[n-1]["result"]["title"]
    assert s.db.dialog_summary(s.topic.id)[0] == 3
    assert (await s.http.get(f"jobs/{first}/export?format=zip")).status_code == 409
    report = await s.http.get("jobs/" + rows[-1]["job"]["id"] + "/export?format=zip")
    assert report.status_code == 200 and report.headers["content-type"].startswith("application/zip")
    with ZipFile(BytesIO(report.content)) as z:
        assert z.testzip() is None
        assert "01-matrix.csv" in z.namelist() and "01-matrix-sources.csv" in z.namelist()
        assert z.read("02-review.pdf").startswith(b"%PDF")
        assert z.read("03-proposal.tex").rstrip().endswith(b"\\end{document}")
        assert json.loads(z.read("manifest.json"))["question"] == QUESTION
    assert len(s.models) == 9


@pytest.mark.asyncio
async def test_one_paragraph_review_does_not_shorten_the_proposal_or_skip_evidence_check(tmp_path):
    question = "先针对这篇论文写一段中文文献综述，最后给出简短的研究方案。"
    too_long = {**DRAFT, "paragraphs": DRAFT["paragraphs"] * 2}
    two_checks = {"checks": [*CHECK["checks"], {**CHECK["checks"][0], "paragraph": 2}]}
    s = Session(tmp_path, [PLAN, too_long, DRAFT, CHECK, PLAN, too_long, two_checks])
    await s.submit(question)
    rows = await s.history()
    assert [t["job"]["state"] for t in rows] == ["COMPLETED", "COMPLETED"]
    assert [len(t["result"]["paragraphs"]) for t in rows] == [1, 2]
    assert rows[0]["result"]["paragraphs"][0]["citations"]
    repair = json.loads(s.models[2]["messages"][-1]["content"])
    assert "一段" in str(repair["revision"]["issues"])


@pytest.mark.asyncio
async def test_a_repeated_length_violation_cannot_silently_start_the_next_step(tmp_path):
    invalid = {**DRAFT, "paragraphs": [{**DRAFT["paragraphs"][0], "text": "第一段。\n\n第二段。"}]}
    s = Session(tmp_path, [PLAN, invalid, invalid])
    await s.submit("先用一段话写综述，再提出研究方案。")
    turn, = await s.history()
    assert turn["job"]["state"] == "FAILED" and not turn["result"]
    assert len(s.models) == 3


@pytest.mark.asyncio
async def test_repeated_supported_cells_are_visible_in_activity_but_do_not_stop_a_complete_table(tmp_path):
    cell = TABLE[1]["paragraphs"][0]
    draft = {"paragraphs": [cell, {**cell, "text": "模块专门优化检索证据。"}]}
    review = {"checks": [*CHECK["checks"], {**CHECK["checks"][0], "paragraph": 2}]}
    s = Session(tmp_path, [TABLE[0], draft, review])
    await s.submit("生成一张对照表", ranks=[2])
    turn, = await s.history()
    assert turn["job"]["state"] == "COMPLETED" and not turn["result"]["gaps"]
    assert len(turn["result"]["paragraphs"]) == 1
    assert any("重复" in str(e["payload"]) for e in turn["events"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options", [{"allow_abstracts": True}, {"question": QUESTION + "没有全文时允许用摘要继续。"}]
)
async def test_approved_abstract_fallback_keeps_qualification_and_completes_next_outputs(tmp_path, options):
    s = Session(tmp_path, TABLE + TEXT + TEXT, abstract=True)
    await s.submit(ranks=[2], **{"question": QUESTION, **options})
    rows = await s.history()
    assert [t["stage"] for t in rows] == [0, 1, 2]
    assert all(t["job"]["state"] == "PARTIAL" and t["allow_abstracts"] for t in rows)
    assert all(t["result"]["gaps"][0].startswith("仅依据摘要") for t in rows)
    assert (await s.http.get("jobs/" + rows[-1]["job"]["id"] + "/export?format=zip")).status_code == 200


@pytest.mark.asyncio
async def test_abstract_fallback_never_accepts_an_unverified_cell_or_explicit_fulltext_rule(tmp_path):
    for i, (plan, suffix) in enumerate([
        ({**TABLE[0], "columns":["方法","数据"]}, ""),
        (TABLE[0], "只用全文，不能使用摘要。"),
    ]):
        s = Session(tmp_path/str(i), [plan, *TABLE[1:]] + TEXT, abstract=True)
        question = QUESTION + suffix if suffix else QUESTION.replace("按方法", "按方法、数据")
        await s.submit(question, ranks=[2], allow_abstracts=True)
        turn, = await s.history()
        if suffix:
            assert turn["job"]["state"] == "FAILED" and len(s.models) == 1
            assert not turn["result"]
        else:
            assert turn["job"]["state"] == "PARTIAL" and len(s.models) == 3


@pytest.mark.asyncio
async def test_follow_up_requiring_full_text_cannot_reuse_abstract_evidence(tmp_path):
    s = Session(tmp_path, TEXT + [{"tool": "reuse", "format": "review"}, *TEXT[1:]], abstract=True)
    first = await s.submit("先依据摘要写综述")
    await s.history()
    await s.submit("请用完整的证据重新整理，只依据全文。", parent_id=first)
    _, followup = await s.history()
    assert followup["job"]["state"] == "FAILED" and not followup["result"]
    assert len(s.models) == 4


@pytest.mark.asyncio
async def test_partial_needs_explicit_continuation_and_cannot_jump_or_swap_scope(tmp_path):
    s = Session(tmp_path, TABLE + TEXT, abstract=True)
    first = await s.submit(QUESTION, ranks=[2])
    turn, = await s.history()
    assert turn["job"]["state"] == "PARTIAL" and len(s.models) == 3
    payload = {"question": QUESTION, "ranks": [2], "stage": 1, "parent_id": first}
    for change in ({"stage": 2}, {"parent_id": None}, {"ranks": [3]}, {"question": "其他论文的综述"}):
        res = await s.http.post(s.path, json={**payload, **change})
        assert res.status_code in (409, 422)
    await s.submit(**payload)
    old, second = await s.history()
    assert old == turn
    assert second["result"]["format"] == "review" and second["job"]["state"] == "PARTIAL"


@pytest.mark.asyncio
async def test_default_paper_numbers_cannot_be_replaced_between_outputs(tmp_path):
    first_cell = {**TABLE[1]["paragraphs"][0], "paper": 1}
    s = Session(tmp_path, [TABLE[0], {"paragraphs": [first_cell]}, CHECK] + TEXT, abstract=True)
    first = await s.submit(QUESTION)
    turn, = await s.history()
    assert turn["job"]["state"] == "PARTIAL" and not turn["ranks"]
    data = {"question": QUESTION, "parent_id": first, "stage": 1}
    assert (await s.http.post(s.path, json={**data, "ranks": [9]})).status_code == 409
    await s.submit(**data)
    assert (await s.history())[-1]["ranks"] == [1]


@pytest.mark.asyncio
async def test_failed_second_output_can_resume_without_rewriting_the_table(tmp_path):
    s = Session(tmp_path, TABLE + [PLAN, {"paragraphs": []}])
    first = await s.submit(QUESTION, ranks=[2])
    table, failed = await s.history()
    assert failed["job"]["state"] == "FAILED" and failed["stage"] == 1
    s.outputs.extend(TEXT + TEXT)
    await s.submit(QUESTION, ranks=[2], parent_id=first, stage=1)
    original, history, review, proposal = await s.history()
    assert original == table and history == failed
    assert review["result"]["format"] == "review"
    assert proposal["result"]["format"] == "proposal"
    assert proposal["parent_id"] == review["job"]["id"]


@pytest.mark.asyncio
async def test_cancel_stops_the_series_and_keeps_the_finished_first_result(tmp_path):
    started = asyncio.Event()

    async def blocked(_):
        started.set()
        await asyncio.Event().wait()

    s = Session(tmp_path, TABLE + [blocked])
    await s.submit(QUESTION, ranks=[2])
    await asyncio.wait_for(started.wait(), timeout=3)
    active = (await s.http.get(s.path)).json()[-1]
    assert active["stage"] == 1
    assert (await s.http.post(s.path, json={"question": QUESTION})).status_code == 409
    s.jobs.cancel(UUID(active["job"]["id"]))
    done, stopped = await s.history()
    assert done["job"]["state"] == "COMPLETED" and done["result"]["matrix"]
    assert stopped["job"]["state"] == "CANCELLED" and len(s.models) == 4


@pytest.mark.asyncio
async def test_a_table_used_as_input_does_not_request_another_table(tmp_path):
    s = Session(tmp_path, TABLE + TEXT)
    table = await s.submit("生成对照表", ranks=[2])
    await s.history()
    await s.submit("先根据上面的对照表，再写一篇中文综述", parent_id=table)
    first, second = await s.history()
    assert first["result"]["matrix"] and not second["sequence"]
    assert second["result"]["format"] == "review" and second["result"]["matrix"] is None
    assert second["parent_id"] == table and len(s.models) == 6


def test_only_explicit_multi_output_requests_get_a_sequence():
    from paper_search.research.dialog import study_sequence

    assert study_sequence(QUESTION) == ["matrix", "review", "proposal"]
    assert study_sequence("先做一份研究方案，然后写综述") == ["proposal", "review"]
    assert study_sequence("分别生成对照表、综述和研究方案") == ["matrix", "review", "proposal"]
    assert study_sequence("先写综述，再生成方法对比表") == ["review", "matrix"]
    for question in ("先用研究方案里的图，再写综述", "请在综述中提到研究方案", "只写综述，不要生成表格",
                     "根据这张对照表写一份综述", "先读完论文，再帮我写综述", "先写综述，以后再出研究方案",
                     "先参考这篇综述，再给出研究方案", "先根据这张对照表，再写综述",
                     "先写综述，研究方案暂时先别做", "先写综述，再检查文字，不需要研究方案"):
        assert study_sequence(question) == []
