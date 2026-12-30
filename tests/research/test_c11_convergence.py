"""C11: preserved real context loss, grouped witnesses and terminal reservations."""

import json
import socket
from pathlib import Path

import pytest

from paper_search.research.budget import BudgetLedger
from paper_search.research.index import PersistentIndex
from paper_search.research.models import AnswerRequirement, Citation, Claim, ResearchBudget, ResearchState
from tests.research.historical_repository import historical_repository
from tests.research.replay import load_replay
from tests.research.test_witness_contract import review_payload

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "artifacts/codex-final-candidate-20261015/real/execution-01"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("C11 forbids network")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)


def c10():
    return load_replay(RUN / "run.json")


def copied_c10(tmp_path):
    return historical_repository(tmp_path, RUN)


@pytest.mark.parametrize("renamed", [False, True])
@pytest.mark.parametrize("number,prefix", [(0, "604d01"), (2, "2443a2")])
def test_c10_cached_evidence_survives_bounded_prompt_selection(tmp_path, number, prefix, renamed):
    from paper_search.research.tools import ResearchTools

    # Reconstruct the existing cache without invoking a provider or mutating the original DB.
    repo = copied_c10(tmp_path)
    if renamed:
        with repo.connect() as connection:
            connection.execute(
                "UPDATE chunks SET text=replace(replace(replace(text,'LLaMA','Cedar'),"
                "'PHQ','Scale'),'MLlm-DR','Orion')"
            )
    state = ResearchState.model_validate(c10()["state"])
    task = state.plan.tasks[number]
    tools = object.__new__(ResearchTools)
    tools.repository = repo
    cached = tools._cached_retrieval(state, task)
    index = PersistentIndex(repo, None, parser_version="offline")
    selected = index.expand_context(cached, 8, requirements=task.answer_requirements)
    assert len(selected.passages) <= 8
    assert any(p.chunk.id.startswith(prefix) for p in selected.passages)
    assert all(p.chunk == repo.chunk(p.chunk.id) for p in selected.passages)


@pytest.mark.asyncio
async def test_c10_actual_respective_group_is_uniquely_expanded():
    run = c10()
    task = run["state"]["plan"]["tasks"][1]
    answer = next(a for a in run["answers"] if a["question_id"] == task["id"])
    e = next(
        e["payload"]
        for e in run["events"]
        if e["kind"] == "MODEL_ATTEMPT"
        and e["payload"].get("purpose") == "COMPLETION"
        and e["payload"].get("task_id") == task["id"]
    )
    payload = json.loads(e["response"]["choices"][0]["message"]["content"])
    result = await review_payload(
        [Claim.model_validate(c) for c in answer["claims"]],
        [Citation.model_validate(c) for c in answer["citations"]],
        [AnswerRequirement.model_validate(r) for r in task["answer_requirements"]],
        payload,
    )
    assert result.complete and not result.verification_errors
    group = next(r for r in result.requirements if r.requirement_id == "variance-roles")
    assert [w.item_index for w in group.witnesses] == [0, 1]
    assert [w.subject_quote for w in group.witnesses] == ["α", "β"]


def test_report_default_holds_one_call_and_terminal_releases_real_ledger():
    ledger = BudgetLedger(ResearchBudget())
    assert ledger.hold_report_allowance(2000, 3000)
    assert ledger.usage.held_model_calls == ledger.usage.held_http_requests == 1
    ledger.release_unused()
    assert all(v == 0 for k, v in ledger.snapshot().model_dump().items() if k.startswith("held_"))
    assert ledger.breakdown()["model_calls"]["reserved"] == 0


@pytest.mark.asyncio
async def test_c10_context_reaches_same_provider_review_and_rejected_claim_stays_out_of_report(tmp_path):
    import httpx

    from paper_search.research.models import PlanTask
    from paper_search.research.providers import OpenAICompatibleResearchModel
    from paper_search.research.reports import ReportService
    from paper_search.research.tools import ResearchTools
    from tests.research import fakes

    run = c10()
    state = ResearchState.model_validate(run["state"])
    task = PlanTask.model_validate(run["state"]["plan"]["tasks"][2])
    answer = next(a for a in run["answers"] if a["question_id"] == str(task.id))
    event = next(
        e["payload"]
        for e in run["events"]
        if e["kind"] == "MODEL_ATTEMPT"
        and e["payload"].get("purpose") == "COMPLETION"
        and e["payload"].get("task_id") == str(task.id)
    )
    payload = json.loads(event["response"]["choices"][0]["message"]["content"])
    wrong_id = answer["claims"][0]["id"]
    calls = []

    def respond(request):
        prompt = json.loads(request.content)["messages"][-1]["content"]
        context = json.loads(prompt.split("Locked source context:\n")[1].split("\nEvidence:")[0])
        assert any("4.2 Implementation Details" in c["text"] and "LLaMA-3-8B" in c["text"] for c in context)
        assert any("Stability and Robustness Analysis" in c["text"] for c in context)
        assert all(c["document_id"] in {str(s.document_id) for s in state.scope} for c in context)
        calls.append(context)
        payload["claim_reviews"] = [
            {
                "claim_id": claim["id"],
                "supported": claim["id"] != wrong_id,
                "context_chunk_ids": [c["chunk_id"] for c in context],
                "reason": "Stability configuration does not support the body implementation claim",
            }
            for claim in answer["claims"]
        ]
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(payload)}}],
                "usage": {"prompt_tokens": 21, "completion_tokens": 14},
            },
        )

    repo = copied_c10(tmp_path)
    tools = object.__new__(ResearchTools)
    tools.repository = repo
    tools.index = PersistentIndex(repo, None, parser_version="offline")
    model = OpenAICompatibleResearchModel(
        "https://offline.invalid", "fixture", None, transport=httpx.MockTransport(respond)
    )
    ctx = fakes.job_context(state.job_id)
    review = await tools._review_completion(
        task.question,
        [Claim.model_validate(c) for c in answer["claims"]],
        [Citation.model_validate(c) for c in answer["citations"]],
        model,
        ctx,
        task,
        state,
    )
    assert len(calls) == ctx.ledger.usage.model_calls == 1
    assert not review.complete and review.rejected_claim_ids == [wrong_id]
    state.task_completion_reviews[str(task.id)] = review.model_dump()
    report = await ReportService(repo).write_report(state, ctx, review=False)
    assert wrong_id not in {str(c.id) for c in report.claims}
    assert "Stability configuration does not support" in report.markdown
    assert any(str(c.id) == wrong_id for a in repo.answers_for_job(state.job_id) for c in a.claims)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["correct", "no_marker", "reversed", "count", "source_only"])
async def test_group_normalization_preserves_correspondence_guards_with_new_entities(mode):
    from uuid import uuid4

    from tests.research.test_relation_witnesses import source

    text = "Cedar and Maple respectively use copper and silver"
    if mode == "no_marker":
        text = text.replace("respectively ", "")
    elif mode == "reversed":
        text = text.replace("copper and silver", "silver and copper")
    citation = source(uuid4(), text)
    claim = Claim(text="Cedar and Maple" if mode == "source_only" else text, citation_ids=[citation.id])
    requirement = AnswerRequirement(
        id="pairs", description="Explain both assigned materials", paper_ids=[citation.paper_id]
    )
    items = [{"subject": "Cedar", "target": "copper"}, {"subject": "Maple", "target": "silver"}]
    if mode == "count":
        items.append({"subject": "Pine", "target": "gold"})
    payload = {
        "requirements": [
            {
                "requirement_id": "pairs",
                "complete": True,
                "supported": True,
                "claim_ids": [str(claim.id)],
                "items": items,
                "witnesses": [
                    {
                        "item_index": 0,
                        "claim_id": str(claim.id),
                        "answer_quote": text,
                        "relation": "uses",
                        "subject_quote": "Cedar and Maple",
                        "target_quote": "silver and copper" if mode == "reversed" else "copper and silver",
                        "relation_quote": "use",
                        "mapping": "RESPECTIVE",
                    }
                ],
            }
        ]
    }
    review = await review_payload([claim], [citation], [requirement], payload)
    assert review.complete is (mode == "correct")
    if mode != "correct":
        assert review.verification_errors and not review.missing_evidence


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["supported", "contradicted", "wrong_index", "missing_judgment"])
async def test_context_support_decode_and_identity_are_separate_from_literal_coverage(mode):
    from uuid import uuid4

    import httpx

    from paper_search.research.completion import review_completion
    from paper_search.research.providers import OpenAICompatibleResearchModel
    from tests.research import fakes
    from tests.research.test_relation_witnesses import source

    citation = source(uuid4(), "Implementation uses Cedar-v1. Stability uses Cedar-v2.")
    claim = Claim(text="Implementation uses Cedar-v1", citation_ids=[citation.id])
    requirement = AnswerRequirement(
        id="base", description="Identify implementation base", paper_ids=[citation.paper_id]
    )
    context = [
        {
            "chunk_id": "implementation-context",
            "paper_id": str(citation.paper_id),
            "document_id": str(citation.document_id),
            "index_id": str(citation.index_id),
            "section": "Implementation",
            "text": citation.quoted_span,
        }
    ]
    if mode == "wrong_index":
        context[0]["index_id"] = str(uuid4())
    payload = {
        "requirements": [
            {
                "requirement_id": "base",
                "complete": True,
                "supported": True,
                "claim_ids": [str(claim.id)],
                "items": [{"subject": "Implementation", "target": "Cedar-v1"}],
                "witnesses": [
                    {
                        "item_index": 0,
                        "claim_id": str(claim.id),
                        "answer_quote": claim.text,
                        "relation": "uses",
                    }
                ],
            }
        ],
        "claim_reviews": []
        if mode == "missing_judgment"
        else [
            {
                "claim_id": str(claim.id),
                "supported": mode != "contradicted",
                "context_chunk_ids": ["implementation-context"],
                "reason": "Wrong experimental setting",
            }
        ],
    }

    def respond(request):
        prompt = json.loads(request.content)["messages"][-1]["content"]
        assert "Implementation uses Cedar-v1. Stability uses Cedar-v2." in prompt
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(payload)}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 8},
            },
        )

    model = OpenAICompatibleResearchModel(
        "https://offline.invalid", "fixture", None, transport=httpx.MockTransport(respond)
    )
    ctx = fakes.job_context()
    review = await review_completion(
        "Which implementation base?",
        [claim],
        [citation],
        model,
        ctx,
        requirements=[requirement],
        source_context=context,
    )
    assert ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == 1
    assert review.complete is (mode == "supported")
    assert bool(review.rejected_claim_ids) is (mode == "contradicted")
    assert bool(review.unverified_claim_ids) is (mode in ["wrong_index", "missing_judgment"])


@pytest.mark.asyncio
async def test_three_cached_questions_have_review_capacity_and_one_report_at_fixed_budget(tmp_path):
    import re

    import httpx

    from paper_search.api import create_app
    from paper_search.bootstrap import build_default_service
    from paper_search.config import Settings
    from paper_search.research.controller import build_initial_state
    from paper_search.research.models import JobKind, PlanTask, ResearchPlan, TopicRead
    from paper_search.research.providers import OpenAICompatibleResearchModel
    from tests.research import fakes
    from tests.research.test_repair_regressions import indexed_scope

    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    cached = (await services["index"].retrieve("evidence grounding", scope, fakes.job_context())).passages
    task_list = [
        PlanTask(
            question=f"Explain method {i}",
            answer_requirements=[
                AnswerRequirement(
                    id="method",
                    description="Explain evidence grounding method",
                    paper_ids=[paper.id],
                    search_query="evidence grounding method",
                )
            ],
        )
        for i in range(3)
    ]
    topic = TopicRead(
        title="Fixed review capacity",
        paper_ids=[paper.id],
        scope=scope,
        plan=ResearchPlan(tasks=task_list, revision=1),
        plan_revision=1,
    )
    repo.save_topic(topic)
    calls, ledgers = [], []

    def respond(request):
        body = json.loads(request.content)
        schema = json.loads(body["messages"][0]["content"].split("\n", 1)[1])["title"]
        prompt = body["messages"][-1]["content"]
        calls.append(schema)
        if schema == "DecisionDraft":
            output = {"action": "ANSWER_QUESTION", "reason": "Use cached evidence", "args": {}}
        elif schema == "AnswerDraft":
            blocks = re.findall(
                r"\[(\d+)\] paper=[^ ]+ page=\d+\n(.*?)(?=\n\n\[|\n\nAnswer with)", prompt, re.S
            )
            from paper_search.research.evidence import quote_is_substring

            position = next(int(i) for i, text in blocks if quote_is_substring(fakes.A_PAGE1_METHOD, text))
            output = {
                "claims": [
                    {
                        "text": "The module optimizes evidence grounding",
                        "citations": [{"passage": position, "quote": fakes.A_PAGE1_METHOD}],
                    }
                ]
            }
        elif schema == "CompletionReview":
            evidence = json.loads(prompt.split("Evidence:\n")[1])
            context = json.loads(prompt.split("Locked source context:\n")[1].split("\nEvidence:")[0])
            output = {
                "requirements": [
                    {
                        "requirement_id": "method",
                        "complete": True,
                        "supported": True,
                        "claim_ids": [evidence[0]["id"]],
                        "items": [{"subject": "module", "target": "evidence grounding"}],
                        "witnesses": [
                            {
                                "item_index": 0,
                                "claim_id": evidence[0]["id"],
                                "answer_quote": evidence[0]["text"],
                                "relation": "optimizes",
                            }
                        ],
                    }
                ],
                "claim_reviews": [
                    {
                        "claim_id": evidence[0]["id"],
                        "supported": True,
                        "context_chunk_ids": [c["chunk_id"] for c in context
                                              if c["chunk_id"] in
                                              {s["chunk_id"] for s in evidence[0]["sources"]}],
                    }
                ],
            }
        else:
            assert schema == "ReportDraft"
            output = {"missing_evidence": []}
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(output)}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10},
            },
        )

    model = OpenAICompatibleResearchModel(
        "https://offline.invalid", "fixture", None, transport=httpx.MockTransport(respond)
    )
    for key in ["controller", "qa", "reports"]:
        services[key].model = model

    async def runner(ctx, job):
        ledgers.append(ctx.ledger)
        state = build_initial_state(topic, job.id, scope, [ready.id])
        for task in state.plan.tasks:
            state.task_passage_ids[str(task.id)] = [p.chunk.id for p in cached]
            state.task_requirement_passage_ids[str(task.id)] = {"method": [p.chunk.id for p in cached]}
        repo.save_state(state)
        return await services["controller"].run(job.id, ctx, state)

    services["jobs"].register(JobKind.RESEARCH, runner)
    budget = ResearchBudget(max_model_calls=10, max_http_requests=10)
    job = services["jobs"].submit(JobKind.RESEARCH, {}, budget=budget)
    await services["jobs"].drain(timeout=3)
    final = repo.job(job.id)
    state = repo.load_state(job.id)
    assert [t.state for t in state.plan.tasks] == ["ANSWERED"] * 3
    assert calls.count("CompletionReview") == 3 and calls.count("ReportDraft") == 1
    assert len(calls) == final.usage.model_calls == final.usage.http_requests == 10
    assert all(not v for k, v in final.usage.model_dump().items() if k.startswith("held_"))
    assert ledgers[0].breakdown()["model_calls"]["reserved"] == 0
    assert final.usage == state.usage
    assert repo.load_result(job.id)[1]["usage"] == final.usage.model_dump(mode="json")
    app = create_app(build_default_service(Settings(data_dir=tmp_path / "default")), research=services)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://offline.local"
    ) as client:
        export = await client.get(
            f"/api/v1/research/reports/{state.report_id}/export", params={"format": "markdown"}
        )
    report = repo.report(state.report_id)
    assert export.status_code == 200 and export.text == report.markdown
    assert "- 模型调用：10\n" in export.text


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["budget", "truncated", "pending"])
async def test_report_falls_back_locally_without_retry_and_preserves_pending_text(tmp_path, mode):
    import httpx

    from paper_search.research.evidence import citation_from_passage
    from paper_search.research.models import EvidenceAnswer
    from paper_search.research.providers import OpenAICompatibleResearchModel
    from paper_search.research.reports import ReportService
    from tests.research import fakes
    from tests.research.test_evidence_handoff import state_for
    from tests.research.test_repair_regressions import indexed_scope

    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    state = state_for(repo, paper, ready, scope, "Explain the method")
    passage = (await services["index"].retrieve("grounding", scope, fakes.job_context())).passages[0]
    citation = citation_from_passage(passage, quoted_span=fakes.A_PAGE1_METHOD)
    claim = Claim(text="The module optimizes evidence grounding", citation_ids=[citation.id])
    answer = EvidenceAnswer(question_id=state.plan.tasks[0].id, claims=[claim], citations=[citation])
    repo.save_answer(state.job_id, answer)
    if mode == "pending":
        state.task_completion_reviews[str(state.plan.tasks[0].id)] = {
            "unverified_claim_ids": [str(claim.id)],
            "verification_errors": ["Review budget unavailable"],
        }
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "length", "message": {"content": "{"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 8},
            },
        )

    model = OpenAICompatibleResearchModel(
        "https://offline.invalid", "fixture", None, transport=httpx.MockTransport(respond)
    )
    ctx = fakes.job_context(state.job_id)
    if mode == "truncated":
        ctx.ledger.hold_report_allowance(2000, 3000)
    report = await ReportService(repo, model).write_report(state, ctx)
    assert len(calls) == (1 if mode == "truncated" else 0)
    assert ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == len(calls)
    assert ctx.ledger.usage.output_recoveries == 0
    assert report.citations
    if mode == "pending":
        assert report.claims == [] and claim.text in report.markdown
        assert "核验待完成声明（非事实缺口）" in report.markdown
    else:
        assert [c.id for c in report.claims] == [claim.id]
    ctx.ledger.terminal_snapshot()
    assert not ctx.ledger.usage.held_model_calls
