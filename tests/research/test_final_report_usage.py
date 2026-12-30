"""Final JobService snapshot must reach stored report/API/export without new calls."""

import asyncio
import json

import httpx
import pytest

from paper_search.api import create_app
from paper_search.bootstrap import build_default_service
from paper_search.config import Settings
from paper_search.research.budget import BudgetExhausted, ReservationKind
from paper_search.research.controller import build_initial_state
from paper_search.research.models import (
    JobKind,
    JobState,
    ResearchAction,
    ResearchBudget,
    ResearchDecision,
    ResearchRunRead,
)
from paper_search.research.providers import OpenAICompatibleResearchModel
from paper_search.research.reports import ReportDraft
from tests.research.test_repair_regressions import indexed_scope, make_topic, scripted_answer


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ending",
    ["normal", "mid_report", "budget", "cancel", "time", "no_report", "lookup", "invalid", "exception"],
)
async def test_final_job_snapshot_is_identical_in_state_result_report_and_export(tmp_path, ending):
    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    topic = make_topic(paper, scope, "Explain the retrieval method")
    repo.save_topic(topic)
    started = asyncio.Event()
    calls = []
    ledgers = []

    async def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        if len(calls) >= 3 and ending in ("cancel", "time"):
            started.set()
            await asyncio.Event().wait()
        if len(calls) == 1:
            content = scripted_answer(topic.plan.tasks[0].question).model_dump(mode="json")
            from paper_search.research.evidence import quote_is_substring
            from tests.research.fakes import A_PAGE1_METHOD, quote_catalog

            choices = quote_catalog(body["messages"][-1]["content"])
            prefix, sid, source = next(
                (prefix, sid, source) for sid, (prefix, source) in choices.items()
                if quote_is_substring(A_PAGE1_METHOD, source["text"])
            )
            content["claims"][0]["citations"] = [{"passage": source["passage"], "quote": prefix + sid}]
        else:
            content = {"missing_evidence": []}
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(content)}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 3},
            },
        )

    model = OpenAICompatibleResearchModel(
        "https://offline.invalid", "fixture", None, transport=httpx.MockTransport(respond)
    )
    services["qa"].model = services["reports"].model = model
    jobs = services["jobs"]

    async def runner(ctx, job):
        ledgers.append(ctx.ledger)
        ctx.ledger.hold_report_allowance(2000, 3000, 1)
        state = build_initial_state(topic, job.id, scope, [ready.id])
        repo.save_state(state)
        if ending == "no_report":
            raise BudgetExhausted("TIME")
        answer = await services["qa"].answer(topic.plan.tasks[0].question, scope, ctx)
        assert answer.claims
        repo.save_answer(job.id, answer)
        state.answer_ids.append(answer.id)
        state.usage = ctx.ledger.snapshot()
        await services["tools"].execute(ResearchDecision(action=ResearchAction.WRITE_REPORT), state, ctx)
        state.usage = ctx.ledger.snapshot()
        repo.save_state(state)
        if ending in ("mid_report", "cancel", "time"):
            reservation = ctx.ledger.reserve(ReservationKind.ACTION)
            ctx.ledger.settle(reservation)
            await model.generate([{"role": "user", "content": "later action"}], ReportDraft, ctx)
        if ending == "budget":
            raise BudgetExhausted("MODEL")
        if ending in ("lookup", "invalid", "exception"):
            errors = {"lookup": LookupError, "invalid": ValueError, "exception": RuntimeError}
            raise errors[ending]("Fixture terminal failure")
        repo.save_state(state)
        return ResearchRunRead(
            job_id=job.id,
            topic_id=topic.id,
            state=JobState.PARTIAL,
            report_id=state.report_id,
            answer_ids=state.answer_ids,
            usage=state.usage,
        ), "MODEL_STOPPED"

    jobs.register(JobKind.RESEARCH, runner)
    app = create_app(build_default_service(Settings(data_dir=tmp_path / "default")), research=services)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://offline.local"
    ) as client:
        job = jobs.submit(JobKind.RESEARCH, {}, budget=ResearchBudget(max_elapsed_ms=1000))
        if ending == "cancel":
            await asyncio.wait_for(started.wait(), 0.5)
            jobs.cancel(job.id)
        await jobs.drain(timeout=2)
        await asyncio.sleep(0)
        final = (await client.get(f"/api/v1/research/jobs/{job.id}")).json()
        state = repo.load_state(job.id)
        assert all(v == 0 for k, v in final["usage"].items() if k.startswith("held_"))
        assert all(b["report"] == 0 for b in ledgers[0].breakdown().values())
        if ending == "no_report":
            assert state.usage.model_dump(mode="json") == final["usage"]
            assert state.report_id is None and repo.latest_report_for_topic(topic.id) is None
            assert not calls
            return
        assert state.report_id is not None, [e.model_dump(mode="json") for e in repo.events(job.id)]
        report = (await client.get(f"/api/v1/research/reports/{state.report_id}")).json()
        export = await client.get(
            f"/api/v1/research/reports/{state.report_id}/export", params={"format": "markdown"}
        )
        assert export.status_code == 200, export.text
        assert export.text == report["markdown"]
        usage = final["usage"]
        expected = {
            "动作": usage["actions"],
            "模型调用": usage["model_calls"],
            "外部 HTTP 请求": usage["http_requests"],
            "模型 Token": usage["input_tokens"] + usage["output_tokens"],
            "检索来源调用": usage["api_calls"],
            "用时": f"{usage['elapsed_ms']} ms",
        }
        for label, value in expected.items():
            assert f"- {label}：{value}\n" in report["markdown"]
        assert state.usage.model_dump(mode="json") == final["usage"]
        assert usage["model_calls"] == usage["http_requests"] == len(calls)
        assert len(report["claims"]) == 1 and report["citations"]
        result = repo.load_result(job.id)
        if result:
            assert result[1]["usage"] == usage
        assert jobs.get_running_job() is None
        assert len(calls) == (3 if ending in ("mid_report", "cancel", "time") else 2)
        if ending == "time":
            assert final["stop_reason"] == "BUDGET_EXHAUSTED:TIME"
        if ending == "cancel":
            assert final["state"] == "CANCELLED"
        if ending in ("lookup", "invalid", "exception"):
            assert final["state"] == "FAILED"
