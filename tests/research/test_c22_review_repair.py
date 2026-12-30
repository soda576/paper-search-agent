"""C22 review regressions: membership persistence and actual provider QA failures."""

# Imported fixtures intentionally share test argument names.
# ruff: noqa: F811
import json
from uuid import uuid4

import httpx
import pytest

from paper_search.research.controller import ResearchController
from paper_search.research.models import (
    JobKind,
    JobState,
    PlanTask,
    ResearchAction,
    ResearchDecision,
    ResearchJobRead,
    ResearchPlan,
    ResearchState,
)
from paper_search.research.providers import OpenAICompatibleResearchModel
from paper_search.research.qa import QAService
from paper_search.research.reports import ReportService
from paper_search.research.tools import ResearchTools
from tests.research import fakes
from tests.research.test_c20_quote_contract import LockedIndex, offline, replay  # noqa: F401
from tests.research.test_research_api import build_client, register_paper


def test_add_topic_papers_preserves_identity_notes_and_invalidates_plan(tmp_path):
    client, services = build_client(tmp_path)
    repo = services["repository"]
    a, b = register_paper(services), register_paper(services, "b")
    with client:
        topic = client.post("/api/v1/research/topics", json={"title": "Keep", "goal": "Goal"}).json()
        base = f"/api/v1/research/topics/{topic['id']}"
        note = client.post(base + "/notes", json={"text": "Keep note"}).json()
        first = client.post(base + "/papers", json={"paper_ids": [str(a.id), str(a.id)]})
        assert first.status_code == 200, first.text
        assert first.json()["paper_ids"] == [str(a.id)]
        saved = client.put(
            base + "/plan",
            json={"revision": first.json()["plan_revision"], "tasks": [{"question": "Explain method"}]},
        ).json()
        repo.save_job(
            ResearchJobRead(id=uuid4(), kind=JobKind.RESEARCH, state=JobState.COMPLETED),
            input_payload={"topic_id": topic["id"]},
        )
        history = repo.latest_job_for_topic(topic["id"])
        added = client.post(base + "/papers", json={"paper_ids": [str(b.id)]})
        assert added.status_code == 200, added.text
        result = client.get(base).json()
        assert result["id"] == topic["id"] and result["title"] == "Keep" and result["goal"] == "Goal"
        assert result["paper_ids"] == [str(a.id), str(b.id)]
        assert result["plan"] is None and result["plan_revision"] == saved["plan_revision"] + 1
        assert client.post(base + "/runs", json={"plan_revision": saved["plan_revision"]}).status_code == 409
        assert client.get(base + "/notes").json() == [note]
        assert repo.latest_job_for_topic(topic["id"]).id == history.id
        assert (
            client.post(base + "/papers", json={"paper_ids": [str(b.id)]}).json()["plan_revision"]
            == result["plan_revision"]
        )


@pytest.mark.parametrize("kind", [JobKind.PLAN, JobKind.RESEARCH])
def test_membership_rejects_running_jobs_unknown_and_invalid_scope(tmp_path, kind):
    client, services = build_client(tmp_path)
    repo = services["repository"]
    a = register_paper(services)
    with client:
        topic = client.post("/api/v1/research/topics", json={"title": "Keep"}).json()
        base = f"/api/v1/research/topics/{topic['id']}"
        assert client.post(base + "/papers", json={"paper_ids": [str(uuid4())]}).status_code == 404
        assert (
            client.post(
                base + "/papers",
                json={
                    "paper_ids": [str(a.id)],
                    "scope": [{"document_id": str(uuid4()), "index_id": str(uuid4())}],
                },
            ).status_code
            == 422
        )
        assert (
            client.post(base + "/papers", json={"paper_ids": [str(uuid4()) for _ in range(51)]}).status_code
            == 422
        )
        repo.save_job(
            ResearchJobRead(id=uuid4(), kind=kind, state=JobState.RUNNING),
            input_payload={"topic_id": topic["id"]},
        )
        assert client.post(base + "/papers", json={"paper_ids": [str(a.id)]}).status_code == 409
        assert client.get(base).json()["paper_ids"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad,gap,good",
    [
        (True, False, True),
        (True, True, True),
        (False, False, True),
        (False, True, True),
        (True, False, False),
    ],
)
async def test_provider_qa_tool_controller_report_separates_verification(replay, bad, gap, good):
    repo, scope, passages, _ = replay
    supplied = [passages[11], passages[0], *passages[1:7]]
    raw = {
        "claims": [
            {"text": "Supported method", "citations": [{"passage": 0, "quote": supplied[0].chunk.text[:100]}]}
        ],
        "missing_evidence": ["The dataset size is absent"] if gap else [],
    }
    if bad:
        raw["claims"].append(
            {
                "text": "Rejected method",
                "citations": [{"passage": 0, "quote": "This does not occur in the source."}],
            }
        )
    if not good:
        raw["claims"] = raw["claims"][1:]
    calls = []

    def respond(request):
        calls.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {
                    "content": json.dumps(raw if len(calls) == 1 else {"choices": None}),
                }}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 20},
            },
        )

    model = OpenAICompatibleResearchModel(
        "https://offline.invalid", "fixture", None, transport=httpx.MockTransport(respond)
    )
    qa = QAService(repo, LockedIndex(), model)
    reports = ReportService(repo)
    tools = ResearchTools(repo, None, qa.index, qa, None, reports)
    ctx = fakes.job_context()
    repo.save_job(
        ResearchJobRead(id=ctx.job_id, kind=JobKind.RESEARCH, state=JobState.RUNNING), input_payload={}
    )
    task = PlanTask(question="Explain mechanism")
    state = ResearchState(topic_id=uuid4(), job_id=ctx.job_id, scope=scope, plan=ResearchPlan(tasks=[task]))
    tools._remember_passages(state, task, [p.chunk.id for p in supplied])
    decision = ResearchDecision(action=ResearchAction.ANSWER_QUESTION, task_id=task.id)
    outcome = await tools._answer_question(decision, state, ctx)
    controller = ResearchController(repo, tools, None)
    controller._record(ctx.job_id, decision, outcome, state)
    controller._apply_outcome(task, outcome, state)
    expected = raw["missing_evidence"]
    assert outcome.missing_evidence == state.missing_evidence == expected
    assert state.task_missing_evidence.get(str(task.id), []) == expected
    assert task.state == ("PARTIAL" if bad or gap else "ANSWERED")
    answer = repo.answers_for_job(ctx.job_id)[0]
    assert [c.text for c in answer.claims] == (["Supported method"] if good else [])
    assert bool((answer.completion or {}).get("verification_errors")) == bad
    if bad:
        assert answer.failure.code == "CITATION_VALIDATION_FAILED"
        audits = repo.qa_audits(job_id=ctx.job_id, question_id=task.id)
        assert audits[-1]["provider_failure"]["code"] == "MODEL_OUTPUT_INVALID"
        assert audits[-1]["provider_failure"]["detail"] == answer.failure.detail
        assert json.loads(audits[0]["response"]["choices"][0]["message"]["content"]) == raw
    assert bool(state.task_completion_reviews.get(str(task.id), {}).get("verification_errors")) == bad
    assert ("核验" in state.recent_observations[-1].message) == bad
    report = await reports.write_report(state, ctx, review=False)
    assert [c.text for c in report.claims] == (["Supported method"] if good else [])
    assert bool([m for m in report.missing_evidence if "核验" in m]) == bad
    assert ("The dataset size is absent" in report.missing_evidence) == gap
    assert repo.report(report.id).markdown == report.markdown
    assert len(calls) == ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == (2 if bad else 1)
    if not gap:
        run, reason = await controller.run(ctx.job_id, ctx, state)
        persisted = repo.load_state(ctx.job_id)
        assert reason == ("VERIFICATION_PENDING" if bad else "PLAN_COMPLETE")
        assert run.state == ("PARTIAL" if bad else "COMPLETED")
        assert not persisted.task_missing_evidence.get(str(task.id))
        assert all("核验待完成" in note or (not good and note == "本次研究没有取得可引用的证据，无法生成报告")
                   for note in persisted.missing_evidence)
        report = repo.report(persisted.report_id)
        assert len(calls) == (2 if bad else 1)
        assert ctx.ledger.usage.held_model_calls == 0
    from pathlib import Path

    # A regression run must never replace a previously delivered evidence file.
    out = Path(repo.path).parent
    (out / f"qa-chain-{bad}-{gap}-{good}.json").write_text(
        json.dumps(
            {
                "boundary": "actual provider adapter + MockTransport, zero external network",
                "outcome": outcome.model_dump(mode="json"),
                "state": state.model_dump(mode="json"),
                "answer": answer.model_dump(mode="json"),
                "report": report.model_dump(mode="json"),
                "audits": repo.qa_audits(job_id=ctx.job_id, question_id=task.id),
                "usage": ctx.ledger.snapshot().model_dump(mode="json"),
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )


def test_member_canonical_dedup_total_limit_and_scope_ownership(tmp_path):
    from paper_search.research.catalog import trusted_aliases
    from tests.research.test_research_api import upload, wait_for

    client, services = build_client(tmp_path)
    repo = services["repository"]
    original = fakes.fixture_paper("Original").model_copy(update={"doi": "10.1234/c22"})
    alias = original.model_copy(update={"id": uuid4()})
    canonical = repo.register_paper(original, trusted_aliases(original))
    assert repo.register_paper(alias, trusted_aliases(alias)).id == canonical.id != alias.id
    papers = [canonical] + [repo.register_paper(fakes.fixture_paper(str(i)), []) for i in range(50)]
    with client:
        topic = client.post(
            "/api/v1/research/topics",
            json={"title": "Canonical", "paper_ids": [str(alias.id), str(canonical.id)]},
        ).json()
        assert topic["paper_ids"] == [str(canonical.id)]
        base = f"/api/v1/research/topics/{topic['id']}"
        assert (
            client.post(base + "/papers", json={"paper_ids": [str(alias.id)]}).json()["paper_ids"]
            == topic["paper_ids"]
        )
        ingested = upload(client, papers[-1].id).json()
        assert wait_for(client, ingested["job"]["id"])["state"] == "COMPLETED"
        document = client.get("/api/v1/research/documents/" + ingested["document"]["id"]).json()
        invalid = client.post(
            base + "/papers",
            json={
                "paper_ids": [str(papers[1].id)],
                "scope": [{"document_id": document["id"], "index_id": document["active_index_id"]}],
            },
        )
        assert invalid.status_code == 422 and invalid.json()["detail"]["code"] == "SCOPE_PAPER_MISMATCH"
        assert (
            client.post(base + "/papers", json={"paper_ids": [str(p.id) for p in papers[1:50]]}).status_code
            == 200
        )
        assert client.post(base + "/papers", json={"paper_ids": [str(papers[50].id)]}).status_code == 422
        assert len(client.get(base).json()["paper_ids"]) == 50
