from io import BytesIO
from uuid import uuid4

import pytest
from pypdf import PdfReader

from tests.research.test_dialog_agent import CHECK, DRAFT, PLAN, Session


def test_pdf_keeps_each_short_finding_and_its_source_on_the_same_page():
    from paper_search.research.study_export import _pdf

    blocks = []
    for n in range(12):
        text = f"段落{n:02}" + ("对照结果" * 28 if not n else "")
        blocks.extend([("heading", f"方法{n:02}"), ("body", text), ("meta", f"出处{n:02}")])
    pages = [p.extract_text() for p in PdfReader(BytesIO(_pdf("研究方案", blocks))).pages]
    assert len(pages) > 1
    for n in range(12):
        assert any(f"段落{n:02}" in page and f"出处{n:02}" in page for page in pages)


@pytest.mark.asyncio
async def test_exports_group_only_consecutive_prose_headings_and_keep_each_citation(tmp_path):
    headings = ["文献依据", "文献依据", "文献依据", "对照", "文献依据"]
    blocks = [{**DRAFT["paragraphs"][0], "heading": h, "inference": i == 2} for i, h in enumerate(headings)]
    checks = [{**CHECK["checks"][0], "paragraph": n} for n in range(1, 6)]
    s = Session(tmp_path, [PLAN, {**DRAFT, "paragraphs": blocks}, {"checks": checks}])
    job_id = await s.submit()
    turn, = await s.history()
    assert [p["heading"] for p in turn["result"]["paragraphs"]] == headings
    for ext in ("md", "tex", "pdf", "csv"):
        response = await s.http.get(f"jobs/{job_id}/export?format={ext}")
        if ext == "csv":
            assert response.text.count("文献依据") == 4
            continue
        text = (
            response.text
            if ext != "pdf"
            else "".join(p.extract_text() for p in PdfReader(BytesIO(response.content)).pages)
        )
        assert text.count("文献依据") == 3
        assert text.count("推论") == 1
        assert text.count("第 1 页") == 5


@pytest.mark.asyncio
async def test_exports_are_bound_to_the_requested_version_and_its_sources(tmp_path):
    s = Session(tmp_path, [PLAN, DRAFT, CHECK])
    job_id = await s.submit()
    await s.history()
    for ext in ["md", "bib", "tex", "pdf"]:
        response = await s.http.get(f"jobs/{job_id}/export?format={ext}")
        assert response.status_code == 200
        assert f".{ext}" in response.headers["content-disposition"]
        if ext == "pdf":
            assert response.content.startswith(b"%PDF")
            text = " ".join(page.extract_text() for page in PdfReader(BytesIO(response.content)).pages)
        else:
            text = response.text
        compact = "".join(text.split())
        assert "Evidence-ConstrainedRetrieval" in compact
        if ext == "bib":
            assert "@misc{" in text and "2025" in text
        else:
            assert "Evidence review" in text and "检索模块" in compact and "第1页" in compact
        if ext == "tex":
            assert r"\begin{document}" in text and r"\end{document}" in text
    assert len(s.models) == 3
    assert (await s.http.get(f"jobs/{uuid4()}/export?format=md")).status_code == 404
    assert (await s.http.get(f"jobs/{job_id}/export?format=sh")).status_code == 422


@pytest.mark.asyncio
async def test_tex_is_plain_text_and_abstract_is_never_page_one(tmp_path):
    draft = {**DRAFT, "title": r"Research & 10% \input{outside} <b>demo</b>"}
    s = Session(tmp_path, [PLAN, draft, CHECK], abstract=True)
    job_id = await s.submit()
    await s.history()
    tex = (await s.http.get(f"jobs/{job_id}/export?format=tex")).text
    assert r"\input{outside}" not in tex and r"10\%" in tex and r"\&" in tex
    assert "摘要" in tex and "第 1 页" not in tex
    md = (await s.http.get(f"jobs/{job_id}/export?format=md")).text
    assert "<b>" not in md and "摘要" in md


@pytest.mark.asyncio
async def test_evidence_csv_round_trips_preserves_paper_ranks_and_escapes_spreadsheet_formulas(tmp_path):
    import csv
    from io import StringIO

    draft = {**DRAFT, "paragraphs": [{**DRAFT["paragraphs"][0], "heading": "=1+1"}]}
    s = Session(tmp_path, [PLAN, draft, CHECK])
    job_id = await s.submit(ranks=[8])
    turn, = await s.history()
    cite = turn["result"]["paragraphs"][0]["citations"][0]
    url = f"jobs/{job_id}/export?format="
    response = await s.http.get(url + "csv")
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/csv")
    row, = csv.DictReader(StringIO(response.content.decode("utf-8-sig")))
    assert row["段落"] == "1" and row["标题"] == "'=1+1" and row["论文序号"] == "8"
    assert row["原文"] == cite["quote"] and row["文档 ID"] == cite["document_id"]
    assert int(row["起点"]) == cite["start"] and int(row["终点"]) == cite["end"]
    assert "8 · 第 1 页" in (await s.http.get(url + "md")).text
    assert "paper8," in (await s.http.get(url + "bib")).text


@pytest.mark.asyncio
async def test_tex_protects_scientific_symbols_that_are_missing_in_latin_modern(tmp_path):
    draft = {**DRAFT, "title": "复杂度 O(L²) 与 ε ≤ 0.1， α − β → γ"}
    s = Session(tmp_path, [PLAN, draft, CHECK])
    job_id = await s.submit()
    await s.history()
    tex = (await s.http.get(f"jobs/{job_id}/export?format=tex")).text
    assert r"\epsilon" in tex and r"\leq" in tex and r"\rightarrow" in tex
    assert "²" not in tex and "ε" not in tex
