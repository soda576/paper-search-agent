"""Comparison cells are verified against one named study and keep their original result ranks."""

import csv
import json
from io import StringIO

import pytest

from tests.research.test_dialog_agent import CHECK, DRAFT, METHOD, PLAN, SECOND, Session

TABLE = {**PLAN, "format": "comparison", "columns": ["方法", "指标"]}
CELLS = {"title": "阅读器对照", "paragraphs": [
    {"paper": 2, "heading": "方法", "text": "检索模块优化证据依据。", "sources": [1]},
    {"paper": 6, "heading": "方法", "text": "选择性阅读器与基线比较。", "sources": [2]},
    {"paper": 2, "heading": "指标", "text": "证据依据。", "sources": [1]},
]}
REVIEW = {"checks": [*CHECK["checks"],
    {"paragraph": 2, "supported": True, "quotes": [{"source": 2, "quote": SECOND}]},
    {"paragraph": 3, "supported": True, "quotes": [{"source": 1, "quote": METHOD}]},
]}
QUESTION = "按方法和指标整理成对照表，每篇一行。"


@pytest.mark.asyncio
@pytest.mark.parametrize(("question", "requested"), [
    ("把第2篇和第4篇的核心方法整理成对照表，每篇一行。", ["核心方法"]),
    ("按实验依据、核心方法整理成对照表。", ["实验依据", "核心方法"]),
    ("按各篇的研究方向整理成对照表。", ["核心方法", "实验依据"]),
])
async def test_explicit_table_dimensions_override_extra_planned_columns(tmp_path, question, requested):
    plan = {**TABLE, "columns": ["核心方法", "实验依据"]}
    draft = {"paragraphs": [
        {"paper": 2, "heading": "核心方法", "text": "检索模块优化证据依据。", "sources": [1]},
        {"paper": 4, "heading": "核心方法", "text": "选择性阅读器。", "sources": [2]},
    ]}
    review = {"checks": REVIEW["checks"][:2]}
    s = Session(tmp_path, [plan, draft, review], n=2, abstract=True)
    await s.submit(question, ranks=[2, 4])
    turn, = await s.history()
    task = json.loads(s.models[1]["messages"][-1]["content"])
    assert task["columns"] == requested
    assert turn["result"]["matrix"]["columns"] == requested
    gaps = turn["result"]["gaps"]
    assert len([g for g in gaps if "仅依据摘要" in g]) == 2
    assert sum("未核实" in g for g in gaps) == (2 if "实验依据" in requested else 0)


@pytest.mark.asyncio
async def test_rechecks_only_the_empty_cells_and_never_overwrites_a_verified_cell(tmp_path):
    s = Session(tmp_path, [TABLE, CELLS, REVIEW], n=2, abstract=True)
    job = await s.submit(QUESTION, ranks=[2, 6])
    original, = await s.history()

    async def fill(body):
        data = json.loads(body["messages"][-1]["content"])
        assert data["repair_cells"] == [[6, "指标"]]
        assert data["selected_papers"] == [6] and set(data["papers"]) == {"6"}
        assert all(e["paper"] == 6 for e in data["excerpts"])
        return {"title": "补充", "paragraphs": [
            {"paper": 6, "heading": "方法", "text": "不得覆盖", "sources": [1]},
            {"paper": 6, "heading": "指标", "text": "依据原文补充指标。", "sources": [1]},
        ]}

    check = {"checks": [{"paragraph": 1, "supported": True, "quotes": [{"source": 1, "quote": SECOND}]}]}
    s.outputs = [fill, check]
    response = await s.http.post(s.path + f"/{job}/resume")
    assert response.status_code == 202
    old, revised = await s.history()
    assert old == original and revised["job"]["usage"]["model_calls"] == 2
    result = revised["result"]
    assert result["paragraphs"][:-1] == original["result"]["paragraphs"]
    assert result["paragraphs"][-1]["text"] == "依据原文补充指标。"
    assert result["matrix"] == original["result"]["matrix"] and len(result["gaps"]) == 2
    assert all(g.startswith("仅依据摘要 · ") for g in result["gaps"])
    assert (await s.http.post(s.path + "/" + revised["job"]["id"] + "/resume")).status_code == 409


@pytest.mark.asyncio
async def test_fill_chooses_one_source_sentence_and_keeps_its_original_offsets(tmp_path):
    from tests.research import fakes

    abstract = fakes.A_PAGE1_METHOD + " " + fakes.A_PAGE2_RESULT
    s = Session(tmp_path, [], n=0)
    paper = s.services["catalog"].register_candidate(fakes.fixture_paper("Individual study").model_copy(
        update={"abstract": abstract, "arxiv_id": None}))
    s.db.save_topic(s.topic.model_copy(update={"paper_ids": [paper.id]}))
    s.outputs = [TABLE, {"paragraphs": [CELLS["paragraphs"][0]]}, CHECK]
    job = await s.submit(QUESTION, ranks=[2])
    await s.history()

    async def fill(body):
        data = json.loads(body["messages"][-1]["content"])
        assert [e["text"] for e in data["excerpts"]] == [fakes.A_PAGE1_METHOD, fakes.A_PAGE2_RESULT]
        return {
            "paragraphs": [{"paper": 2, "heading": "指标", "text": "NQ 上达到 41.2 EM。", "sources": [2]}]
        }

    s.outputs = [
        fill,
        {"checks": [{"paragraph": 1, "supported": True, "quotes": [{"source": 2, "line": 1}]}]},
    ]
    assert (await s.http.post(s.path + f"/{job}/resume")).status_code == 202
    _, new = await s.history()
    c = new["result"]["paragraphs"][-1]["citations"][0]
    assert abstract[c["start"]:c["end"]] == c["quote"] == fakes.A_PAGE2_RESULT


@pytest.mark.asyncio
@pytest.mark.parametrize("result", [
    "On this data-set, our method outperformed both baselines.",
    "Specifically, our method outperformed both baselines.",
])
async def test_fill_provides_the_reviewer_with_the_dataset_from_context(tmp_path, result):
    from tests.research import fakes

    intro = "We ran our study on Corpus-23."
    abstract = " ".join([fakes.A_PAGE1_METHOD, intro, result])
    s = Session(tmp_path, [], n=0)
    paper = s.services["catalog"].register_candidate(fakes.fixture_paper("Study").model_copy(
        update={"abstract": abstract, "arxiv_id": None}))
    s.db.save_topic(s.topic.model_copy(update={"paper_ids": [paper.id]}))
    s.outputs = [TABLE, {"paragraphs": [CELLS["paragraphs"][0]]}, CHECK]
    job = await s.submit(QUESTION, ranks=[2])
    await s.history()

    async def review(body):
        data = json.loads(body["messages"][-1]["content"])
        assert set(data["paragraphs"][0]["sources"]) == {2, 3}
        return {"checks": [{"paragraph": 1, "supported": True,
                            "quotes": [{"source": i, "line": 1} for i in (2, 3)]}]}

    s.outputs = [{"paragraphs": [{"paper": 2, "heading": "指标", "text": "在 Corpus-23 上超过两种基线。",
                                  "sources": [3]}]}, review]
    assert (await s.http.post(s.path + f"/{job}/resume")).status_code == 202
    _, new = await s.history()
    assert [c["quote"] for c in new["result"]["paragraphs"][-1]["citations"]] == [intro, result]


def test_reference_can_link_a_dataset_heading_across_a_page_break():
    from types import SimpleNamespace
    from uuid import uuid4

    from paper_search.research.dialog import Paragraph, Source, _dataset_context

    heading = "4.3 Corpus-23\nCorpus-23 contains annotated text."
    text = "This dataset was used for all runs."
    quote = Source(paper_id=uuid4(), document_id=uuid4(), page=4, quote=text, start=18, end=18 + len(text))
    claim = Paragraph(text="使用 Corpus-23。", sources=[1])

    def page(document, number):
        assert document == quote.document_id and number == 3
        return SimpleNamespace(normalized_text="End.\n" + heading)

    sources = {1: quote}
    index = _dataset_context(claim, sources, SimpleNamespace(page=page))
    assert index == 2 and sources[index].page == 3
    c = sources[index]
    assert c.quote == ("End.\n" + heading)[c.start:c.end] and "Corpus-23" in c.quote
    claim.text = "使用 Corpus-2。"
    assert _dataset_context(claim, sources, SimpleNamespace(page=page)) is None


@pytest.mark.asyncio
async def test_rechecking_keeps_the_original_rows_if_the_model_cannot_supply_new_evidence(tmp_path):
    s = Session(tmp_path, [TABLE, CELLS, REVIEW], n=2, abstract=True)
    job = await s.submit(QUESTION, ranks=[2, 6])
    original, = await s.history()
    s.outputs = [{"title": "未核实", "paragraphs": []}]
    assert (await s.http.post(s.path + f"/{job}/resume")).status_code == 202
    _, revised = await s.history()
    assert revised["job"]["state"] == "PARTIAL"
    assert revised["result"]["paragraphs"] == original["result"]["paragraphs"]
    assert any("论文 6 未核实 · 指标" in g for g in revised["result"]["gaps"])


@pytest.mark.asyncio
@pytest.mark.parametrize("follow_up, describes_use", [
    ("Transformer in Transformer as Backbone for Reinforcement Learning", True),
    ("Video Transformer in Transformer", True),
    ("Video Transformer in Transformer", False),
])
async def test_shared_method_in_a_follow_up_title_needs_evidence_in_its_own_row(
    tmp_path, follow_up, describes_use
):
    from tests.research import fakes

    first = "Transformer in Transformer"
    excerpt = "We used the Transformer in Trans-\nformer backbone to encode observations."
    claim = (
        "将 Transformer in Transformer 作为骨干来编码观测。"
        if describes_use
        else "本文首次提出 Transformer in Transformer。"
    )
    s = Session(tmp_path, [], n=0)
    papers = [s.services["catalog"].register_candidate(fakes.fixture_paper(t).model_copy(
        update={"abstract": abstract, "arxiv_id": None})) for t, abstract in (
            (first, "We introduce an inner and an outer transformer."), (follow_up, excerpt))]
    s.db.save_topic(s.topic.model_copy(update={"paper_ids": [p.id for p in papers]}))
    plan = {**TABLE, "columns": ["方法"]}
    draft = {"paragraphs": [CELLS["paragraphs"][0],
                            {"paper": 6, "heading": "方法", "text": claim, "sources": [2]}]}
    verified = {"checks": [{"paragraph": i, "supported": True, "quotes": [{"source": i, "line": 1}]}
                           for i in [1, 2]]}
    s.outputs = [plan, draft, verified, {"paragraphs": []}]
    await s.submit("按方法整理成对照表", ranks=[2, 6])
    turn, = await s.history()
    cells = turn["result"]["paragraphs"]
    if describes_use:
        assert len(cells) == 2 and cells[1]["citations"][0]["quote"] == excerpt
    else:
        assert len(cells) == 1 and claim not in cells[0]["text"]


@pytest.mark.asyncio
async def test_a_single_requested_column_can_complete_with_full_text(tmp_path):
    plan = {**TABLE, "columns": ["方法", "实验依据"]}
    draft = {"paragraphs": [CELLS["paragraphs"][0]]}
    s = Session(tmp_path, [plan, draft, CHECK])
    await s.submit("把这篇论文的方法整理成对照表。", ranks=[2])
    turn, = await s.history()
    assert turn["job"]["state"] == "COMPLETED"
    assert turn["result"]["matrix"]["columns"] == ["方法"]


@pytest.mark.asyncio
async def test_cited_table_keeps_ranks_and_leaves_an_unverified_cell_empty(tmp_path):
    plan = {**TABLE, "queries": ["model", "method", "data", "experiment", "metric"]}
    s = Session(tmp_path, [plan, CELLS, REVIEW], n=2, abstract=True)
    jid = await s.submit(QUESTION, ranks=[2, 6])
    turn, = await s.history()
    result = turn["result"]
    assert result["matrix"] == {"columns": TABLE["columns"], "paper_ids": [str(p.id) for p in s.papers]}
    assert len(result["paragraphs"]) == 3
    assert any("6" in gap and "指标" in gap for gap in result["gaps"])
    assert len(s.models) == 3
    path = f"jobs/{jid}/export?format="
    response = await s.http.get(path + "matrix")
    assert response.headers["content-type"].startswith("text/csv")
    assert response.headers["content-disposition"].endswith('.csv"')
    rows = list(csv.DictReader(StringIO(response.content.decode("utf-8-sig"))))
    assert [row["论文序号"] for row in rows] == ["2", "6"]
    assert rows[0]["方法"] == CELLS["paragraphs"][0]["text"] and "摘要" in rows[0]["方法 · 来源"]
    assert rows[1]["指标"] == "" and rows[1]["指标 · 来源"] == ""
    assert "文档 ID" in (await s.http.get(path + "csv")).text
    assert "[6]" in (await s.http.get(path + "tex")).text


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [
    {"paper": 6}, {"sources": [1, 2]}, {"heading": "未指定的列"}, {"paper": 10},
])
async def test_wrong_row_shared_evidence_and_unknown_columns_cannot_enter_table(tmp_path, bad):
    draft = {**CELLS, "paragraphs": [{**CELLS["paragraphs"][0], **bad}, *CELLS["paragraphs"][1:]]}
    s = Session(tmp_path, [TABLE, draft, REVIEW, draft, REVIEW], n=2, abstract=True)
    await s.submit(QUESTION, ranks=[2, 6])
    turn, = await s.history()
    assert turn["result"] and turn["job"]["state"] == "PARTIAL"
    expected = [draft["paragraphs"][2]["text"], draft["paragraphs"][1]["text"]]
    assert [b["text"] for b in turn["result"]["paragraphs"]] == expected


@pytest.mark.asyncio
async def test_cell_revision_uses_its_own_paper_and_keeps_other_values(tmp_path):
    revised = {"paragraphs": [{"text": "改为简要介绍阅读器。", "sources": [1]}]}
    check = {"checks": [{"paragraph": 1, "supported": True, "quotes": [{"source": 1, "quote": SECOND}]}]}
    s = Session(tmp_path, [TABLE, CELLS, REVIEW, {**PLAN, "tool": "reuse"}, revised, check],
                n=2, abstract=True)
    first = await s.submit(QUESTION, ranks=[2, 6])
    await s.history()
    await s.submit("把这一格精简一下。", parent_id=first, paragraph=3)
    orig, updated = (t["result"] for t in await s.history())
    assert updated["matrix"] == orig["matrix"]
    assert updated["title"] == orig["title"]
    cell = updated["paragraphs"][2]
    assert cell["heading"] == "方法" and cell["citations"][0]["paper_id"] == str(s.papers[1].id)
    assert updated["paragraphs"][:2] == orig["paragraphs"][:2]
    assert json.loads(s.models[4]["messages"][-1]["content"])["selected_papers"] == [6]


@pytest.mark.asyncio
async def test_plain_text_request_never_receives_unrequested_table(tmp_path):
    s = Session(tmp_path, [TABLE, DRAFT, CHECK])
    jid = await s.submit("用中文简述文章表 2 的对比结果，不要做表格。")
    turn, = await s.history()
    assert not turn["result"].get("matrix")
    assert (await s.http.get(f"jobs/{jid}/export?format=matrix")).status_code == 422


@pytest.mark.asyncio
async def test_matrix_retry_limits_evidence_to_failed_row_and_preserves_checked_cells(tmp_path):
    inaccurate = {**CELLS, "paragraphs": [
        *CELLS["paragraphs"][:2], {**CELLS["paragraphs"][2], "text": "提升 98.7%。"},
    ]}
    correction = {"paragraphs": [
        {**CELLS["paragraphs"][0], "text": "重复返回另一格，不能覆盖已核实的内容。"}, CELLS["paragraphs"][2]
    ]}
    s = Session(tmp_path, [TABLE, inaccurate, REVIEW, correction, CHECK], n=2, abstract=True)
    await s.submit(QUESTION, ranks=[2, 6])
    turn, = await s.history()
    repair = json.loads(s.models[3]["messages"][-1]["content"])
    assert "98.7%" in str(repair["revision"]["issues"])
    assert "论文 2 的「指标」" in str(repair["revision"]["issues"])
    assert "98.7%" not in str(repair["revision"]["draft"])
    assert repair["revision"]["draft"] == [{"paper": 2, "heading": "指标", "quotes": [METHOD]}]
    assert {p["paper"] for p in repair["excerpts"]} == {2}
    assert turn["result"]["title"] == CELLS["title"]
    assert {p["text"] for p in turn["result"]["paragraphs"]} == {p["text"] for p in CELLS["paragraphs"]}
    assert len(s.models) == 5 and turn["job"]["usage"]["corrections"] == 1


@pytest.mark.asyncio
async def test_unverified_number_is_still_blocked_after_one_cell_repair(tmp_path):
    cell = {**CELLS["paragraphs"][2], "text": "提升 98.7%。"}
    initial = {**CELLS, "paragraphs": [*CELLS["paragraphs"][:2], cell]}
    s = Session(tmp_path, [TABLE, initial, REVIEW, {"paragraphs": [cell]}, CHECK], n=2, abstract=True)
    await s.submit(QUESTION, ranks=[2, 6])
    turn, = await s.history()
    assert len(s.models) == 5 and turn["job"]["state"] == "PARTIAL"
    assert len(turn["result"]["paragraphs"]) == 2
    assert "98.7%" not in str(turn["result"]["paragraphs"])
    assert any("论文 2 的「指标」" in gap and "98.7%" in gap for gap in turn["result"]["gaps"])
    assert "第 1 段" not in str(turn["result"]["gaps"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("claim", "source", "accepted"),
    [
        ("对比 Selective Answering 等基线。", "We compared with Selective Answering.", True),
        ("对比 Selective Answering 等基线。", "We compared with another method.", False),
        ("并与LSTM、LogTrans、Selective Answering等对比。", "We compared with Selective Answering.", True),
        ("与 Selective Answering 进行比较。", "We compared with Selective Answering.", True),
        ("与 Selective Answering 进行比较。", "We compared with another method.", False),
        ("与 Selective Answering 等对比。", "We compared with Selective AnsweringXL.", False),
        ("对比 Selective Answering 等基线。", "We compared with Selective AnsweringXL.", False),
        (
            "为便于比较，遵循 Selective Answering 的实验设置。",
            "To compare with Selective Answering, we closely fo llow their experimental setup.",
            True,
        ),
        (
            "沿用 Selective Answering 的实验配置。",
            "We follow the experimental setup of Selective Answering.",
            True,
        ),
        ("沿用 Selective Answering 的实验配置。", "We discuss Selective Answering in related work.", False),
        (
            "沿用 Selective Answering 的实验配置。",
            "We follow the experimental setup of Selective AnsweringXL.",
            False,
        ),
        (
            "沿用 Selective Answering 的实验配置。",
            "We did not follow the experimental setup of Selective Answering.",
            False,
        ),
        (
            "沿用 Selective Answering 的实验配置。",
            "We discuss Selective Answering but follow the experimental setup of another study.",
            False,
        ),
        ("本篇提出 Selective Answering。", "We compared with Selective Answering.", False),
    ],
)
async def test_other_method_counts_as_a_baseline_only_if_cited_by_the_row_itself(
    tmp_path, monkeypatch, claim, source, accepted,
):
    from tests.research import fakes
    monkeypatch.setattr(fakes, "A_PAGE1_METHOD", source)
    draft = {"paragraphs": [
        {"paper": 2, "heading": "方法", "text": claim, "sources": [1]},
        CELLS["paragraphs"][1],
    ]}
    review = {"checks": [
        {"paragraph": 1, "supported": True, "quotes": [{"source": 1, "line": 1}]},
        REVIEW["checks"][1],
    ]}
    s = Session(tmp_path, [TABLE, draft, review, {"paragraphs": []}], n=2, abstract=True)
    await s.submit(QUESTION, ranks=[2, 6])
    turn, = await s.history()
    cells = turn["result"]["paragraphs"]
    assert any(b["text"] == claim for b in cells) is accepted
    if accepted:
        assert cells[0]["citations"][0]["paper_id"] == str(s.papers[0].id)
    else:
        repair = json.loads(s.models[3]["messages"][-1]["content"])
        issue = repair["revision"]["issues"][0]
        assert "论文 2" in issue and "方法" in issue
        assert "selective answering" in issue.casefold()
        assert set(repair["papers"]) == {"2"}
        assert all(row["paper"] == 2 for row in repair["excerpts"])
