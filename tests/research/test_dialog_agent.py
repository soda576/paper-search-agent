"""Exercise the desktop research routes, job queue, document store and structured provider."""
import asyncio
import json
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

from paper_search.config import Settings
from paper_search.research.api import build_research_router
from paper_search.research.models import TopicRead
from paper_search.research.providers import OpenAICompatibleResearchModel
from paper_search.research.repository import ResearchRepository
from paper_search.research.wiring import build_research_services
from tests.research import fakes

BASE = "http://test/api/v1/research/"
METHOD = "explicitly optimizes for evidence grounding"
SECOND = "Benchmarks compare a selective reader with a baseline"
PLAN = {"tool": "read", "queries": ["retrieval module grounding"], "format": "review"}
DRAFT = {"title": "Evidence review", "paragraphs": [
    {"heading": "Grounding", "text": "该检索模块专门优化证据依据。", "sources": [1]},
]}
CHECK = {"checks": [{"paragraph": 1, "supported": True, "quotes": [{"source": 1, "quote": METHOD}]}]}


class Session:
    def __init__(self, tmp_path, outputs, *, abstract=False, empty=False, n=1):
        self.db = ResearchRepository(str(tmp_path / "r.sqlite3"))
        self.outputs = list(outputs)
        self.models = []
        self.downloads = []

        async def model_response(req):
            body = json.loads(req.content)
            self.models.append(body)
            assert body["model"] == "deepseek-v4-flash" and body["thinking"]["type"] == "disabled"
            output = self.outputs.pop(0)
            if callable(output):
                output = await output(body)
            if isinstance(output, int):
                return httpx.Response(output, json={"error": {"message": "secret should never be stored"}})
            return httpx.Response(200, json={
                "model": "deepseek-flash",
                "choices": [{"message": {"content": json.dumps(output)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 40},
            })

        def download(req):
            self.downloads.append(str(req.url))
            return httpx.Response(200, content=fakes.fixture_pdf("a.pdf"))

        model = OpenAICompatibleResearchModel("https://api.deepseek.com", "deepseek-v4-flash", None,
                                              transport=httpx.MockTransport(model_response))
        self.services = build_research_services(
            Settings(data_dir=tmp_path), self.db, research_model=model,
            transport=httpx.MockTransport(download),
        )
        self.jobs = self.services["jobs"]
        self.papers = []
        for i, key in enumerate(["a", "b"][:n]):
            candidate = fakes.fixture_papers()[key].model_copy(update={
                "abstract": None if empty else (SECOND if i else fakes.A_PAGE1_METHOD),
                "arxiv_id": None if i or abstract or empty else "2304.56789",
            })
            self.papers.append(self.services["catalog"].register_candidate(candidate))
        self.topic = self.db.save_topic(TopicRead(title="A study", paper_ids=[p.id for p in self.papers]))
        self.path = f"topics/{self.topic.id}/dialog"
        app = FastAPI()
        app.include_router(build_research_router(self.services))
        self.http = httpx.AsyncClient(base_url=BASE, transport=httpx.ASGITransport(app=app))

    async def submit(self, question="按论文写一份综述", **kwargs):
        response = await self.http.post(self.path, json={"question": question, **kwargs})
        assert response.status_code == 202, response.text
        return response.json()["id"]

    async def history(self):
        await self.jobs.drain(timeout=5)
        response = await self.http.get(self.path)
        assert response.status_code == 200
        return response.json()


@pytest.mark.asyncio
async def test_real_workflow_retrieves_original_saves_cited_draft_and_preserves_revision(tmp_path):
    revised = {"title": "Revision", "paragraphs": [
        {"heading": "方法", "text": "模块优化了检索的证据依据。", "sources": [1]},
    ]}
    s = Session(tmp_path, [PLAN, DRAFT, CHECK, {"tool": "reuse", "format": "review"}, revised, CHECK])
    first = await s.submit()
    turn, = await s.history()
    assert turn["job"]["state"] == "COMPLETED", turn
    assert turn["job"]["usage"]["model_calls"] == 3
    assert turn["job"]["usage"]["http_requests"] == 4
    result = turn["result"]
    assert result["title"] == DRAFT["title"]
    citation, = result["paragraphs"][0]["citations"]
    assert citation["paper_id"] == str(s.papers[0].id)
    assert citation["page"] == 1
    page = (await s.http.get(f"documents/{citation['document_id']}/pages/1")).json()["normalized_text"]
    assert page[citation["start"]:citation["end"]] == citation["quote"]
    assert " ".join(citation["quote"].split()) == METHOD
    assert "choices" not in json.dumps(turn) and len(turn["events"]) >= 4
    await s.submit("改写为方法说明", parent_id=first, paragraph=1)
    old, new = await s.history()
    assert old == turn and new["parent_id"] == first and new["paragraph"] == 1
    assert new["result"]["title"] == "Revision"
    assert new["result"]["paragraphs"][0]["citations"] == [citation]
    assert len(s.downloads) == 1 and not s.outputs
    assert "该检索模块" in str(s.models[4]["messages"])
    assert ResearchRepository(s.db.path).load_result(s.db.job(s.db.latest_job_for_topic(s.topic.id).id).id)


@pytest.mark.asyncio
async def test_no_full_text_discloses_abstract_and_comparison_keeps_papers_separate(tmp_path):
    draft = {"title": "对照", "paragraphs": [
        *DRAFT["paragraphs"], {"heading": "基线", "text": "选择性阅读器与基线比较。", "sources": [2]},
    ]}
    check = {"checks": [*CHECK["checks"], {
        "paragraph": 2, "supported": True, "quotes": [{"source": 2, "quote": SECOND}],
    }]}
    s = Session(tmp_path, [{**PLAN, "format": "comparison"}, draft, check], abstract=True, n=2)
    await s.submit("比较两篇的研究方法")
    turn, = await s.history()
    result = turn["result"]
    assert result["format"] == "comparison"
    assert [b["citations"][0]["paper_id"] for b in result["paragraphs"]] == [
        str(p.id) for p in s.papers
    ]
    for block in result["paragraphs"]:
        cite, = block["citations"]
        assert cite["page"] is None and cite["document_id"] is None
    assert not s.downloads and result["gaps"]


@pytest.mark.asyncio
async def test_agent_can_request_a_second_pass_before_writing(tmp_path):
    s = Session(tmp_path, [PLAN, {"look_up": ["benchmark result"]}, DRAFT, CHECK])
    await s.submit()
    turn, = await s.history()
    assert turn["result"]["paragraphs"] and len(s.models) == 4
    assert "benchmark result" in json.dumps(turn["events"])
    assert len(s.downloads) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_check", [
    {"checks": []},
    {"checks": [{"paragraph": 1, "supported": False, "quotes": [], "reason": "contradiction"}]},
    {"checks": [{"paragraph": 1, "supported": True, "quotes": [{"source": 99, "quote": METHOD}]}]},
    {"checks": [{"paragraph": 1, "supported": True, "quotes": [{"source": 1, "quote": "invented quote"}]}]},
])
async def test_unverified_statement_is_never_shown_as_a_result(tmp_path, bad_check):
    s = Session(tmp_path, [PLAN, DRAFT, bad_check, DRAFT, bad_check], abstract=True)
    await s.submit()
    turn, = await s.history()
    assert turn["job"]["state"] == "FAILED" and turn["result"] is None
    assert turn["job"]["error_code"] == "STUDY_UNSUPPORTED" and len(s.models) == 5
    assert "invented quote" not in json.dumps(turn)


@pytest.mark.asyncio
async def test_missing_evidence_never_uses_title_as_a_paper(tmp_path):
    s = Session(tmp_path, [PLAN], empty=True)
    await s.submit()
    turn, = await s.history()
    assert turn["job"]["error_code"] == "STUDY_NO_EVIDENCE"
    assert not turn["result"] and len(s.models) <= 1


@pytest.mark.asyncio
async def test_reject_unknown_or_foreign_revision_and_double_submit_then_cancel(tmp_path):
    waiting = asyncio.Event()

    async def stall(_body):
        waiting.set()
        await asyncio.Event().wait()

    s = Session(tmp_path, [stall])
    assert (await s.http.post(s.path, json={"question": "   "})).status_code == 422
    assert (await s.http.post(s.path, json={"question": "x", "parent_id": str(uuid4())})).status_code == 409
    job_id = await s.submit()
    await asyncio.wait_for(waiting.wait(), timeout=2)
    assert (await s.http.post(s.path, json={"question": "x"})).status_code == 409
    assert (await s.http.post(f"jobs/{job_id}/cancel")).status_code == 200
    turn, = await s.history()
    assert turn["job"]["state"] == "CANCELLED" and not turn["result"]


@pytest.mark.asyncio
async def test_failed_model_can_retry_without_resending_secrets(tmp_path):
    s = Session(tmp_path, [503, PLAN, DRAFT, CHECK], abstract=True)
    await s.submit()
    turn, = await s.history()
    assert turn["job"]["error_code"] == "MODEL_HTTP_ERROR" and turn["result"] is None
    assert "secret" not in json.dumps(turn)
    await s.submit()
    old, recovered = await s.history()
    assert old == turn and recovered["result"]["paragraphs"] and not s.outputs

@pytest.mark.asyncio
async def test_review_can_select_numbered_sentence_without_retyping_pdf(tmp_path):
    async def choose(body):
        review = json.loads(body["messages"][-1]["content"])
        lines = review["excerpts"][0]["lines"]
        sentence = next(int(i) for i, text in lines.items() if METHOD in text)
        return {"checks": [{"paragraph": 1, "supported": True, "quotes": [{"source": 1, "line": sentence}]}]}

    s = Session(tmp_path, [PLAN, DRAFT, choose])
    await s.submit()
    turn, = await s.history()
    assert turn["job"]["state"] == "COMPLETED"
    cite, = turn["result"]["paragraphs"][0]["citations"]
    assert " ".join(cite["quote"].split()) == fakes.A_PAGE1_METHOD


@pytest.mark.asyncio
async def test_reviewer_cannot_approve_made_up_percentage_or_source_line(tmp_path):
    draft = {"title": "结果", "paragraphs": [{"text": "精度高达 99.2%。", "sources": [1]}]}
    check = {"checks": [{"paragraph": 1, "supported": True, "quotes": [{"source": 1, "line": 9999}]}]}
    s = Session(tmp_path, [PLAN, draft, CHECK, DRAFT, check], abstract=True)
    await s.submit()
    turn, = await s.history()
    assert not turn["result"] and turn["job"]["error_code"] == "STUDY_UNSUPPORTED"

def test_bind_may_narrow_evidence_but_must_preserve_each_paper():
    from paper_search.research.dialog import Check, Paragraph, Source, _bind
    a, b = uuid4(), uuid4()
    sources = {i: Source(paper_id=pid, start=0, end=len(METHOD), quote=METHOD)
               for i, pid in enumerate([a, a, b], 1)}
    block = Paragraph(text="方法优化了证据基础。", sources=[1, 2])
    check = Check(paragraph=1, supported=True, quotes=[{"source": 1, "line": 1}])
    assert _bind(block, check, sources).citations == [sources[1]]
    block.sources = [1, 3]
    assert _bind(block, check, sources) is None
    block.sources = [3]
    assert _bind(block, check, sources) is None


@pytest.mark.asyncio
async def test_missing_paper_triggers_targeted_retry_before_partial_acceptance(tmp_path):
    draft = {"title": "扩展对照", "paragraphs": [
        *DRAFT["paragraphs"], {"heading": "方法", "text": "选择性阅读器与基线比较。", "sources": [2]},
    ]}
    check = {"checks": [*CHECK["checks"], {
        "paragraph": 2, "supported": True, "quotes": [{"source": 2, "quote": SECOND}],
    }]}
    s = Session(tmp_path, [{**PLAN, "papers": [1]}, DRAFT, CHECK, draft, check], abstract=True, n=2)
    await s.submit("请结合这两篇论文写一份研究方案，每篇都要有依据。")
    turn, = await s.history()
    assert turn["job"]["usage"]["corrections"] == 1
    assert "Selective Answering" in s.models[3]["messages"][-1]["content"]
    assert len(turn["result"]["paragraphs"]) == 2
    assert not any("未引用" in gap for gap in turn["result"]["gaps"])


@pytest.mark.asyncio
async def test_rank_from_search_and_artifact_survive_reload_without_relabeling_or_hiding_results(tmp_path):
    s = Session(tmp_path, [{**PLAN, "papers": [8]}, DRAFT, CHECK])
    await s.submit("第八篇有什么结论", ranks=[8])
    turn, = await s.history()
    assert turn["ranks"] == [8] and turn["result"]["paragraphs"]
    topics = (await s.http.get("topics")).json()
    assert topics[0]["dialog_versions"] == 1
    assert topics[0]["dialog_title"] == DRAFT["title"]
    assert topics[0]["updated_at"] >= turn["job"]["updated_at"]
    assert (await s.http.post(s.path, json={"question": "x", "ranks": [1, 2]})).status_code == 422
    foreign = s.db.save_topic(TopicRead(title="Other", paper_ids=s.topic.paper_ids))
    assert (await s.http.post(f"topics/{foreign.id}/dialog", json={
        "question": "x", "parent_id": turn["job"]["id"],
    })).status_code == 409


@pytest.mark.asyncio
async def test_inconsistent_taxonomy_is_rewritten_even_when_each_quote_was_approved(tmp_path):
    draft = {"title": "两条技术路线", "paragraphs": [
        {**DRAFT["paragraphs"][0], "heading": "路线一：检索"},
        {**DRAFT["paragraphs"][0], "heading": "路线二：证据"},
        {**DRAFT["paragraphs"][0], "heading": "路线三：优化"},
    ]}
    checks = {"checks": [{**CHECK["checks"][0], "paragraph": i} for i in range(1, 4)]}
    s = Session(tmp_path, [PLAN, draft, checks, DRAFT, CHECK], abstract=True)
    await s.submit()
    turn, = await s.history()
    assert turn["result"]["title"] == DRAFT["title"]
    assert turn["job"]["usage"]["corrections"] == 1
    assert "路线" in str(json.loads(s.models[3]["messages"][-1]["content"])["revision"]["issues"])


@pytest.mark.asyncio
async def test_unresolved_document_wide_objection_blocks_partially_true_report(tmp_path):
    conflict = {**CHECK, "issues": ["结论与标题冲突。"]}
    s = Session(tmp_path, [PLAN, DRAFT, conflict, DRAFT, conflict], abstract=True)
    await s.submit()
    turn, = await s.history()
    assert turn["result"] is None and turn["job"]["error_code"] == "STUDY_UNSUPPORTED"
    assert json.loads(s.models[2]["messages"][-1]["content"])["title"] == DRAFT["title"]


@pytest.mark.asyncio
async def test_cross_paper_claim_is_not_supported_by_another_articles_sentences(tmp_path):
    wrong = {"paragraphs": [{"text": "Selective Answering 的主要贡献是优化检索。", "sources": [1]}]}
    s = Session(tmp_path, [PLAN, wrong, CHECK, wrong, CHECK], n=2, abstract=True)
    await s.submit("对比这两篇论文")
    turn, = await s.history()
    assert not turn["result"] and turn["job"]["error_code"] == "STUDY_UNSUPPORTED"


@pytest.mark.asyncio
async def test_explicit_group_is_not_narrowed_by_planner_and_ranks_survive_follow_up(tmp_path):
    s = Session(tmp_path, [{**PLAN, "papers": [3]}, DRAFT, CHECK, DRAFT, CHECK, PLAN, DRAFT, CHECK,
                           DRAFT, CHECK], n=2, abstract=True)
    job_id = await s.submit("请对比这两篇论文", ranks=[3, 8])
    turn, = await s.history()
    assert len(json.loads(s.models[1]["messages"][-1]["content"])["excerpts"]) == 2
    assert any("未引用" in gap for gap in turn["result"]["gaps"])
    await s.submit("再解释一下", parent_id=job_id)
    _, new = await s.history()
    assert new["ranks"] == [3, 8]
    assert new["result"]["paper_numbers"] == {str(p.id): n for p, n in zip(s.papers, [3, 8], strict=True)}


@pytest.mark.asyncio
async def test_follow_up_requires_real_quote_from_this_version_and_roots_answer_in_that_span(tmp_path):
    s = Session(tmp_path, [PLAN, DRAFT, CHECK, {**PLAN, "format": "answer"}, DRAFT, CHECK])
    job_id = await s.submit()
    turn, = await s.history()
    cite = turn["result"]["paragraphs"][0]["citations"][0]
    for changed in [{"quote": "from a completely different paper"}, {"document_id": str(uuid4())},
                    {"page": 200}, {"paper_id": str(uuid4())}]:
        response = await s.http.post(s.path, json={"question": "解释", "parent_id": job_id,
                                                  "anchor": {**cite, **changed}})
        assert response.status_code == 409
    await s.submit("解释这句话", parent_id=job_id, anchor=cite)
    _, new = await s.history()
    assert new["anchor"] == cite and new["result"]["paragraphs"][0]["citations"] == [cite]
    data = json.loads(s.models[4]["messages"][-1]["content"])
    assert data["anchor_source"] == 1 and data["excerpts"][0]["text"] == METHOD


@pytest.mark.asyncio
async def test_explicit_pdf_page_never_silently_turns_into_a_first_page_or_abstract_answer(tmp_path):
    s = Session(tmp_path, [{**PLAN, "pages": [52]}, DRAFT, CHECK])
    await s.submit("请解释论文第 52 页的主要论点")
    turn, = await s.history()
    assert turn["job"]["error_code"] == "STUDY_NO_EVIDENCE" and not turn["result"]
    assert any("52" in str(e["payload"]) for e in turn["events"])
    assert len(s.models) == 1


@pytest.mark.asyncio
async def test_pdf_page_request_is_limited_to_the_requested_page_even_if_fts_returns_more(tmp_path):
    s = Session(tmp_path, [PLAN, DRAFT, CHECK])
    await s.submit("仅说明第 1 页的主要方法")
    turn, = await s.history()
    assert turn["result"]["paragraphs"]
    data = json.loads(s.models[1]["messages"][-1]["content"])
    assert {ex["page"] for ex in data["excerpts"]} == {1}


@pytest.mark.asyncio
async def test_user_page_beats_a_different_page_guessed_by_the_reader(tmp_path):
    s = Session(tmp_path, [{**PLAN, "pages": [99]}, DRAFT, CHECK])
    await s.submit("请核对第 1 页的主要方法")
    turn, = await s.history()
    assert turn["job"]["state"] == "COMPLETED"
    assert {c["page"] for c in turn["result"]["paragraphs"][0]["citations"]} == {1}


@pytest.mark.asyncio
async def test_repaired_paragraph_must_obey_a_requested_character_limit_without_truncating(tmp_path):
    shorter = {"paragraphs": [{"text": "模块优化证据定位。", "sources": [1]}]}
    s = Session(tmp_path, [PLAN, DRAFT, CHECK, PLAN, DRAFT, CHECK, shorter, CHECK])
    job_id = await s.submit()
    await s.history()
    await s.submit("精简成 10 字以内", parent_id=job_id, paragraph=1)
    old, new = await s.history()
    assert "editing_instruction" in json.loads(s.models[4]["messages"][-1]["content"])
    assert len(old["result"]["paragraphs"][0]["text"]) > 10
    assert new["result"]["paragraphs"][0]["text"] == shorter["paragraphs"][0]["text"]
    assert new["result"]["paragraphs"][0]["heading"] == old["result"]["paragraphs"][0]["heading"]
    assert new["job"]["usage"]["corrections"] == 1


@pytest.mark.asyncio
async def test_partial_result_explains_excluded_section_without_showing_unsupported_claim(tmp_path):
    bad = {"paragraphs": [*DRAFT["paragraphs"],
                          {"heading": "比较", "text": "未经证实的结论", "sources": [1]}]}
    review = {"checks": [*CHECK["checks"], {"paragraph": 2, "supported": False, "reason": "引用不支持对照"}]}
    s = Session(tmp_path, [PLAN, bad, review, bad, review])
    await s.submit()
    turn, = await s.history()
    assert turn["job"]["state"] == "PARTIAL"
    assert "未经证实" not in str(turn)
    assert any("第 2 段" in text and "比较" in text for text in turn["result"]["gaps"])
    assert any(e["kind"] == "PLAN_UPDATED" for e in turn["events"])


@pytest.mark.asyncio
@pytest.mark.parametrize("repair", [[], [{"paragraphs": [{"text": "错误的新数值", "sources": [1]}]},
                                        {"checks": [{"paragraph": 1, "supported": False}]}]])
async def test_local_conflict_keeps_independently_verified_prose_when_repair_fails(tmp_path, repair):
    draft = {"paragraphs": [*DRAFT["paragraphs"],
                            {"heading": "译文质量", "text": "得分为 99。", "sources": [1]}]}
    review = {"checks": [*CHECK["checks"], {"paragraph": 2, "supported": False,
                                            "reason": "表格与正文的分数冲突"}]}
    s = Session(tmp_path, [PLAN, draft, review, *(repair or [{"paragraphs": []}])])
    await s.submit()
    turn, = await s.history()
    assert turn["job"]["state"] == "PARTIAL"
    assert [p["text"] for p in turn["result"]["paragraphs"]] == [DRAFT["paragraphs"][0]["text"]]
    assert "译文质量" in str(turn["result"]["gaps"]) and "99" not in str(turn["result"]["gaps"])
    assert "错误的新数值" not in str(turn["result"])


@pytest.mark.asyncio
async def test_do_not_restore_a_statement_the_second_review_explicitly_rejected(tmp_path):
    draft = {"paragraphs": [*DRAFT["paragraphs"], {"text": "额外观点", "sources": [1]}]}
    review = {"checks": [*CHECK["checks"], {"paragraph": 2, "supported": False}]}
    s = Session(tmp_path, [PLAN, draft, review, DRAFT, {"checks": [{"paragraph": 1, "supported": False}]}])
    await s.submit()
    turn, = await s.history()
    assert turn["job"]["error_code"] == "STUDY_UNSUPPORTED" and not turn["result"]


@pytest.mark.asyncio
async def test_local_repair_cannot_bypass_a_global_conflict(tmp_path):
    draft = {"paragraphs": [*DRAFT["paragraphs"], {"text": "额外观点", "sources": [1]}]}
    review = {"checks": [*CHECK["checks"], {"paragraph": 2, "supported": False}]}
    s = Session(tmp_path, [PLAN, draft, review, DRAFT, {**CHECK, "issues": ["全文结论矛盾"]}])
    await s.submit()
    turn, = await s.history()
    assert turn["job"]["error_code"] == "STUDY_UNSUPPORTED" and not turn["result"]


@pytest.mark.asyncio
async def test_short_followup_does_not_rename_a_finished_manuscript(tmp_path):
    answer = {**DRAFT, "title": "原文解释"}
    s = Session(tmp_path, [PLAN, DRAFT, CHECK, {**PLAN, "format": "answer"}, answer, CHECK])
    parent = await s.submit()
    await s.history()
    await s.submit("解释第一句", parent_id=parent)
    await s.history()
    topic, = (await s.http.get("topics")).json()
    assert topic["dialog_title"] == DRAFT["title"] and topic["dialog_versions"] == 2


@pytest.mark.asyncio
async def test_reference_audit_may_supply_candidates_but_still_needs_approved_original_sentences(tmp_path):
    draft = {"paragraphs": [{"text": "检索模块和 Selective Answering 均可作为对照。", "sources": [1],
                             "inference": True}]}
    check = {"checks": [{"paragraph": 1, "supported": True, "quotes": [
        {"source": 1, "quote": METHOD}, {"source": 2, "quote": SECOND},
    ]}]}
    s = Session(tmp_path, [PLAN, draft, check], n=2, abstract=True)
    await s.submit("对比这两篇论文")
    turn, = await s.history()
    assert turn["result"] and len(turn["result"]["paragraphs"][0]["citations"]) == 2
    data = json.loads(s.models[2]["messages"][-1]["content"])
    assert {s["id"] for s in data["excerpts"]} == {1, 2}
    assert len(s.models) == 3 and not s.outputs


@pytest.mark.asyncio
async def test_schema_failure_has_one_visible_bounded_retry_and_review_is_never_skipped(tmp_path):
    wrong = {"paragraphs": [{"text": "没有可校验的来源序号", "sources": []}]}
    s = Session(tmp_path, [PLAN, wrong, DRAFT, CHECK])
    await s.submit()
    turn, = await s.history()
    assert turn["job"]["state"] == "COMPLETED"
    assert turn["job"]["usage"]["model_calls"] == 4
    assert turn["job"]["usage"]["output_recoveries"] == 1
    assert "sources" in s.models[2]["messages"][-1]["content"]
    assert any("格式" in str(e["payload"]) for e in turn["events"])
    assert "没有可校验" not in str(turn)


@pytest.mark.asyncio
async def test_persistent_invalid_review_does_not_retry_forever_or_accept_a_draft(tmp_path):
    s = Session(tmp_path, [PLAN, DRAFT, {"checks": None}, {"checks": None}])
    await s.submit()
    turn, = await s.history()
    assert not turn["result"] and turn["job"]["error_code"] == "MODEL_OUTPUT_INVALID"
    assert len(s.models) == 4 and not s.outputs


@pytest.mark.asyncio
async def test_semantic_critique_survives_when_paper_is_named_and_was_actually_cited(tmp_path):
    block = {"paragraphs": [{"text": "Evidence-Constrained Retrieval 开创了该领域。", "sources": [1]}]}
    review = {"checks": [{**CHECK["checks"][0], "supported": False, "reason": "该句无法证明首创性"}]}
    s = Session(tmp_path, [PLAN, block, review, DRAFT, CHECK])
    await s.submit()
    turn, = await s.history()
    assert turn["job"]["state"] == "COMPLETED"
    revision = json.loads(s.models[3]["messages"][-1]["content"])["revision"]
    assert "无法证明首创性" in str(revision["issues"])
    assert "删去该归属" not in str(revision["issues"])


@pytest.mark.asyncio
async def test_anchored_followup_sends_only_selected_paper_to_the_verifier(tmp_path):
    draft = {"title": "两篇论文", "paragraphs": [
        *DRAFT["paragraphs"], {"text": "选择性阅读器与基线比较。", "sources": [2]},
    ]}
    check = {"checks": [*CHECK["checks"], {
        "paragraph": 2, "supported": True, "quotes": [{"source": 2, "quote": SECOND}],
    }]}
    s = Session(
        tmp_path, [PLAN, draft, check, {**PLAN, "format": "answer"}, DRAFT, CHECK], abstract=True, n=2,
    )
    job = await s.submit()
    old, = await s.history()
    await s.submit("请结合上下文解释这段原文。", parent_id=job,
                   anchor=old["result"]["paragraphs"][0]["citations"][0])
    _, new = await s.history()
    assert new["result"] and not s.outputs
    assert set(json.loads(s.models[-1]["messages"][-1]["content"])["papers"]) == {"1"}


@pytest.mark.asyncio
async def test_revision_can_support_a_synthesis_with_citations_from_other_unchanged_paragraphs(tmp_path):
    draft = {"title": "两篇论文", "paragraphs": [
        *DRAFT["paragraphs"], {"text": "选择性阅读器与基线比较。", "sources": [2]},
    ]}
    other = {"source": 2, "quote": SECOND}
    check = {"checks": [*CHECK["checks"], {"paragraph": 2, "supported": True, "quotes": [other]}]}
    edit = {"paragraphs": [{"text": "两篇研究分别探讨证据依据与选择性阅读。", "sources": [1]}]}
    verify = {"checks": [{**CHECK["checks"][0], "quotes": [*CHECK["checks"][0]["quotes"], other]}]}
    s = Session(tmp_path, [PLAN, draft, check, {**PLAN, "tool": "reuse"}, edit, verify], n=2, abstract=True)
    parent = await s.submit()
    old, = await s.history()
    await s.submit("精简第一段，概括两篇研究", parent_id=parent, paragraph=1)
    _, new = await s.history()
    data = json.loads(s.models[4]["messages"][-1]["content"])
    assert {source["paper"] for source in data["excerpts"]} == {1, 2}
    assert "editing_instruction" not in data
    assert len(data["previous"]["paragraphs"]) == 1
    assert len(new["result"]["paragraphs"][0]["citations"]) == 2
    assert new["result"]["paragraphs"][1] == old["result"]["paragraphs"][1]


@pytest.mark.asyncio
@pytest.mark.parametrize("group", ["两篇论文", "两项研究"])
async def test_multi_paper_claim_cannot_be_approved_with_only_one_paper(tmp_path, group):
    draft = {"paragraphs": [{"text": f"{group}都优化证据依据。", "sources": [1]}]}
    s = Session(tmp_path, [PLAN, draft, CHECK, draft, CHECK], n=2, abstract=True)
    await s.submit()
    turn, = await s.history()
    assert turn["job"]["error_code"] == "STUDY_UNSUPPORTED" and not turn["result"]


@pytest.mark.asyncio
@pytest.mark.parametrize("recover", [True, False])
async def test_retry_only_interrupted_model_step_once(tmp_path, recover):
    async def disconnect(_body):
        raise httpx.ReadError("connection lost")

    s = Session(tmp_path, [PLAN, DRAFT, disconnect, CHECK if recover else disconnect])
    await s.submit()
    turn, = await s.history()
    assert turn["job"]["state"] == ("COMPLETED" if recover else "FAILED")
    assert turn["job"]["usage"]["model_calls"] == len(s.models) == 4
    assert s.models[-1] == s.models[-2] and len(s.downloads) == 1
    assert any("重试" in e["payload"].get("label", "") for e in turn["events"])


@pytest.mark.parametrize("claim, evidence", [
    ("提升 5%", "The observed relative gain was 0.5%."),
    ("准确率为 91.8%", "Accuracy was 191.8% in the erroneous table."),
    ("提升 5%", "The reported gain was 5.5% of the baseline."),
    ("吞吐量达到 108", "The recorded value was 108.9 per second."),
    ("共约 600 处", "Weather measurements cover nearly 1,600 locations."),
    ("共约 1 处", "Weather measurements cover nearly 1,600 locations."),
    ("共 1600 条", "We retained 1,600.5 items."),
    ("共 1,600 条", "The table had 1 column and 600 rows."),
    ("准确率为 78.4%", "Cost is 78.4/82.1ms."),
    ("使用 1.1 ms", "The ratio is 1.1/2.0."),
    ("准确率为 78.4/83.1%", "Accuracy reaches 78.4/82.1%."),
    ("准确率为 96.1%", "Model Acc (%) Params (M)\nModel A 82.3 96.1\nModel B 84.0 78.8"),
    ("准确率为 96.1%", "Method Acc (%)\nModel A 82.3\nModel B 95.7\n\nCost was 96.1"),
    ("准确率为 96.1%", "Method Acc (%)\nModel A 96.1 82.3\nModel B 86.1 75.7"),
    ("准确率为 96.1%", "Method Acc (ms)\nModel A 96.1\nModel B 95.7"),
    ("块长为序列的 1/4。", "In 1 experiment we used 4 separate blocks."),
    ("块长为序列的 1/4。", "The fraction was 1/40 of the sequence."),
    ("块长为序列的四分之一。", "We used one-third of the sequence."),
    ("包含 4 个块。", "Each block covered 1 / 4 of the sequence."),
    ("只用 1 个块。", "Each block covered 1/4 of the sequence."),
    ("块长为序列的 1/4。", "We used 1/8 initially and 3/4 later."),
    ("块长为序列的十四分之一。", "We used one-quarter of the sequence."),
    ("块长为序列的 1/4。", "This is one quarterly update."),
    ("块长为序列的 1/2。", "The settings are 1/2/4 rounds."),
    ("使用 1/2/4 轮。", "The settings were 1 and 4 rounds."),
    ("评估语料 A-512/2048。", "Only A-512 was tested."),
])
def test_claim_number_must_not_match_only_a_fraction_or_a_prefix(claim, evidence):
    from paper_search.research.dialog import Check, Paragraph, Source, _bind
    source = Source(paper_id=uuid4(), start=0, end=len(evidence), quote=evidence)
    review = Check(paragraph=1, supported=True, quotes=[{"source": 1, "line": 1}])
    assert _bind(Paragraph(text=claim, sources=[1]), review, {1: source}) is None


@pytest.mark.parametrize("claim, evidence", [
    ("准确率为 78.4/82.1%，延迟为 1.1/2.0 ms。", "Accuracy reaches78.4/82.1% with1.1/2.0mslatency."),
    ("准确率为 78.4%，延迟为 1.1 ms。", "Accuracy reaches 78.4 / 82.1 % with 1.1 / 2.0 ms latency."),
    ("准确率为 96.1%", "Method Style MS out Top-1 Acc(%)\nModel A ✓ 95.7\nModel B ✓ 96.1\nNext section."),
    ("共约 1600 处", "Weather measurements cover nearly 1,600 locations."),
    ("共 12,345,678 条", "The sample contained 12345678 records."),
    ("准确率为 91.8％", "Accuracy was 91.8 % on the test set."),
    ("块大小为序列长度的 1/4。", "The block size is one-quarter of the sequence length."),
    ("块大小为序列长度的四分之一。", "We used 1 / 4 of the sequence length."),
    ("块大小为序列长度的 1 / 4。", "A block covers one fourth of the sequence length."),
    ("块大小为序列长度的 1/2。", "We used one-half of the sequence."),
    ("用 1/2/4 轮。", "We trained with 1, 2 and 4 rounds."),
    ("预测窗口为 168/336/720。", "The tested horizons were 168, 336 and 720."),
    ("评估语料 Amazon-512/2048。", "Benchmarks A-512 and A-2048 are shown."),
])
def test_normalize_number_format_only_for_checks_preserving_original_pdf_offsets(claim, evidence):
    from paper_search.research.dialog import Check, Paragraph, Source, _bind
    source = Source(paper_id=uuid4(), start=12, end=12 + len(evidence), quote=evidence)
    review = Check(paragraph=1, supported=True, quotes=[{"source": 1, "line": 1}])
    assert _bind(Paragraph(text=claim, sources=[1]), review, {1: source}).citations == [source]


@pytest.mark.asyncio
async def test_selecting_multiple_pages_reserves_space_for_every_requested_page(tmp_path):
    from types import SimpleNamespace

    from paper_search.research.dialog import DialogAgent
    doc = SimpleNamespace(document_id=uuid4(), index_id=uuid4())
    chunks = [SimpleNamespace(page=p, span_start=i, span_end=i+1, text="e")
              for p in (1,2,3) for i in range(6)]
    repo = SimpleNamespace(chunks_for_index=lambda _: chunks,
                           page=lambda *_: SimpleNamespace(normalized_text="eeeeee"))
    agent = DialogAgent(SimpleNamespace(repository=repo), None)
    spans = await agent._passages(SimpleNamespace(id=uuid4()), doc, [], [1, 2, 3], 3, None)
    assert [p.page for p in spans] == [1, 2, 3]
