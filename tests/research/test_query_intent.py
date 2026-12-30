"""C13: explicit intent survives tools; automatic retrieval only fills valid cache gaps."""

import json
import socket
from pathlib import Path

import httpx
import pytest

from paper_search.research.index import PersistentIndex
from paper_search.research.models import EvidenceAnswer, ResearchDecision, ResearchState
from paper_search.research.providers import OpenAICompatibleEmbeddingProvider
from paper_search.research.tools import ResearchTools
from tests.research import fakes
from tests.research.historical_repository import historical_repository
from tests.research.replay import load_replay
from tests.research.test_evidence_handoff import state_for
from tests.research.test_repair_regressions import indexed_scope

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "artifacts/codex-c11-candidate-20261015/real/execution-01"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("C13 forbids network")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)


@pytest.mark.asyncio
async def test_c12_actual_decision_reaches_index_without_default_query_override(tmp_path):
    run = load_replay(RUN / "run.json")
    repo = historical_repository(tmp_path, RUN, synthetic_vectors=True)
    state = ResearchState.model_validate(run["state"])
    raw = next(e["payload"] for e in run["events"] if e["seq"] == 55)
    decision = ResearchDecision.model_validate(raw)
    dimension = next(iter(repo.index_dimensions([s.index_id for s in state.scope]).values()))
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append(body["input"])
        return httpx.Response(
            200,
            json={
                "data": [{"index": 0, "embedding": [1.0] + [0.0] * (dimension - 1)}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 0},
            },
        )

    embedding = OpenAICompatibleEmbeddingProvider(
        "https://offline.invalid",
        "fixture",
        None,
        dimension=dimension,
        transport=httpx.MockTransport(respond),
    )
    tools = object.__new__(ResearchTools)
    tools.repository = repo
    tools.index = PersistentIndex(repo, embedding, parser_version="offline")
    ctx = fakes.job_context(state.job_id)
    outcome = await tools.execute(decision, state, ctx)
    for rid in decision.args["requirement_ids"]:
        assert any(rid in p["requirement_ids"] for p in outcome.data["passages"])
    assert requests == [[decision.args["query"]]]  # Same query/scope shared by both labels, one actual send.
    assert ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == 1
    traces = [
        e.payload
        for e in repo.events(state.job_id)
        if e.seq > run["events"][-1]["seq"] and e.payload.get("action") == "RETRIEVAL_TRACE"
    ]
    assert {t["requirement_id"] for t in traces} == set(decision.args["requirement_ids"])
    assert all(t["query"] == decision.args["query"] for t in traces)
    assert all(t["scope"] == [state.scope[0].model_dump(mode="json")] for t in traces)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["answer", "comparison"])
async def test_answer_only_fills_missing_requirement_without_requerying_cached_ones(
    tmp_path,
    monkeypatch,
    operation,
):
    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    state = state_for(repo, paper, ready, scope, "Explain all roles")
    task = state.plan.tasks[0]
    from paper_search.research.models import AnswerRequirement

    task.answer_requirements = [
        AnswerRequirement(id=str(i), description=f"role {i}", search_query=f"role {i}") for i in range(4)
    ]
    passages = (await services["index"].retrieve("grounding", scope, fakes.job_context())).passages
    state.task_passage_ids[str(task.id)] = [p.chunk.id for p in passages]
    state.task_requirement_passage_ids[str(task.id)] = {str(i): [passages[0].chunk.id] for i in range(3)}
    queries = []
    retrieve = services["index"].retrieve

    async def observe(query, selected_scope, ctx):
        queries.append(query)
        return await retrieve(query, selected_scope, ctx)

    async def refuse(*args, **kwargs):
        return EvidenceAnswer(status="INSUFFICIENT_EVIDENCE", missing_evidence=["controlled refusal"])

    monkeypatch.setattr(services["index"], "retrieve", observe)
    monkeypatch.setattr(services["qa"], "answer_with_correction", refuse)
    if operation == "comparison":
        from paper_search.research.models import ComparisonRead, DocumentScope

        other = repo.register_paper(fakes.fixture_papers()["b"], ["fixture:b"])
        imported = services["documents"].import_pdf(other.id, fakes.fixture_pdf("b.pdf"), "b.pdf")
        other_ready = await services["documents"].ingest(imported.id, fakes.job_context(), services["index"])
        state.scope.append(DocumentScope(document_id=other_ready.id, index_id=other_ready.active_index_id))

        async def empty_comparison(*args, **kwargs):
            return ComparisonRead(topic_id=state.topic_id, scope=state.scope, cells=[])

        monkeypatch.setattr(services["comparison"], "compare", empty_comparison)
        await services["tools"]._compare_papers(
            ResearchDecision(action="COMPARE_PAPERS", task_id=task.id),
            state,
            fakes.job_context(state.job_id),
        )
    else:
        await services["tools"]._answer_question(
            ResearchDecision(action="ANSWER_QUESTION", task_id=task.id),
            state,
            fakes.job_context(state.job_id),
        )
    assert queries == ["role 3"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["valid", "missing_id", "outside_scope", "not_ready", "wrong_owner"])
async def test_automatic_fill_requires_ready_scope_and_owner_valid_cache(tmp_path, monkeypatch, kind):
    from paper_search.research.models import AnswerRequirement, DocumentScope

    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    other = repo.register_paper(fakes.fixture_papers()["b"], ["fixture:b"])
    imported = services["documents"].import_pdf(other.id, fakes.fixture_pdf("b.pdf"), "b.pdf")
    other_ready = await services["documents"].ingest(imported.id, fakes.job_context(), services["index"])
    other_scope = DocumentScope(document_id=other_ready.id, index_id=other_ready.active_index_id)
    chunk = repo.chunks_for_index(ready.active_index_id)[0]
    foreign = repo.chunks_for_index(other_ready.active_index_id)[0]
    state = state_for(repo, paper, ready, scope, "Explain method")
    task = state.plan.tasks[0]
    task.answer_requirements = [
        AnswerRequirement(
            id="method",
            description="Explain method",
            paper_ids=[paper.id],
            search_query="missing method hint",
        )
    ]
    cid = chunk.id
    if kind == "missing_id":
        cid = "nonexistent-chunk"
    elif kind == "outside_scope":
        cid = foreign.id
    elif kind == "not_ready":
        index = repo.index(ready.active_index_id)
        repo.save_index(index.model_copy(update={"status": "FAILED"}))
    elif kind == "wrong_owner":
        state.scope.append(other_scope)
        cid = foreign.id  # Valid in overall scope, wrong paper for this requirement.
    state.task_passage_ids[str(task.id)] = [cid]
    state.task_requirement_passage_ids[str(task.id)] = {"method": [cid]}
    queries = []

    async def retrieve(query, selected_scope, ctx):
        from paper_search.research.models import RetrievalResult

        queries.append((query, selected_scope))
        return RetrievalResult(query=query, scope=selected_scope, status="NO_HITS")

    async def refuse(*args, **kwargs):
        return EvidenceAnswer(status="INSUFFICIENT_EVIDENCE", missing_evidence=["Not answered"])

    monkeypatch.setattr(services["index"], "retrieve", retrieve)
    monkeypatch.setattr(services["qa"], "answer_with_correction", refuse)
    result = await services["tools"]._answer_question(
        ResearchDecision(action="ANSWER_QUESTION", task_id=task.id), state, fakes.job_context(state.job_id)
    )
    assert len(queries) == (0 if kind == "valid" else 1)
    if queries:
        assert queries[0] == ("missing method hint", scope[:1])
    assert result.status == "NO_EVIDENCE"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["same_scope", "other_paper", "other_version", "different_query"])
async def test_reuse_is_within_one_call_and_exact_query_locked_scope_only(tmp_path, kind):
    from paper_search.research.models import AnswerRequirement, DocumentScope

    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    other_paper = paper
    if kind == "other_paper":
        other_paper = repo.register_paper(fakes.fixture_papers()["b"], ["fixture:b"])
    imported = services["documents"].import_pdf(other_paper.id, fakes.fixture_pdf("b.pdf"), "other.pdf")
    other_ready = await services["documents"].ingest(imported.id, fakes.job_context(), services["index"])
    other_scope = DocumentScope(document_id=other_ready.id, index_id=other_ready.active_index_id)
    state = state_for(repo, paper, ready, scope, "Explain both methods")
    task = state.plan.tasks[0]
    task.answer_requirements = [
        AnswerRequirement(id="a", description="first", paper_ids=[paper.id], search_query="method"),
        AnswerRequirement(
            id="b",
            description="second",
            paper_ids=[other_paper.id],
            search_query="benchmark" if kind == "different_query" else "method",
        ),
    ]
    sent = []

    def respond(request):
        body = json.loads(request.content)
        sent.append(body["input"])
        return httpx.Response(
            200,
            json={
                "data": [{"index": 0, "embedding": [1.0] + [0.0] * 63}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 0},
            },
        )

    services["index"].embeddings = OpenAICompatibleEmbeddingProvider(
        "https://offline.invalid", "fixture", None, dimension=64, transport=httpx.MockTransport(respond)
    )
    ctx = fakes.job_context(state.job_id)
    if kind == "other_paper":
        state.scope.append(other_scope)
    # No explicit revised query: requirement defaults may differ, so they may not be coalesced.
    query = None if kind == "different_query" else "specific revised query"
    await services["tools"]._requirement_retrieval(state, task, query, state.scope, ctx)
    expected = 2 if kind in ["other_paper", "different_query"] else 1
    assert len(sent) == ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == expected
    if kind == "other_version":
        state.scope = [other_scope]
    await services["tools"]._requirement_retrieval(state, task, "new evidence query", state.scope, ctx)
    assert len(sent) == expected + (2 if kind == "other_paper" else 1)
    traces = [e.payload for e in repo.events(state.job_id) if e.payload.get("action") == "RETRIEVAL_TRACE"]
    assert traces[-1]["query"] == "new evidence query"
    assert traces[-1]["reused_result"] is (kind != "other_paper")
    if kind == "other_version":
        assert traces[-1]["scope"] == [other_scope.model_dump(mode="json")]
        assert all(
            p.chunk.index_id == other_ready.active_index_id
            for p in services["tools"]._cached_retrieval(state, task).passages
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("new_evidence", [True, False])
async def test_controller_specific_gap_query_then_existing_one_supplement(
    tmp_path, monkeypatch, new_evidence
):
    import re

    from paper_search.api import create_app
    from paper_search.bootstrap import build_default_service
    from paper_search.config import Settings
    from paper_search.research.controller import build_initial_state
    from paper_search.research.evidence import quote_is_substring
    from paper_search.research.models import AnswerRequirement, JobKind
    from paper_search.research.providers import OpenAICompatibleResearchModel
    from tests.research.test_repair_regressions import make_topic

    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    topic = make_topic(paper, scope, "Explain method and benchmark result")
    task = topic.plan.tasks[0]
    task.answer_requirements = [
        AnswerRequirement(
            id="method", description="Explain method", search_query="initial method", paper_ids=[paper.id]
        ),
        AnswerRequirement(
            id="result",
            description="Explain result",
            search_query="initial generic result",
            paper_ids=[paper.id],
        ),
    ]
    repo.save_topic(topic)
    chunks = repo.chunks_for_index(ready.active_index_id)
    method_chunk = next(c for c in chunks if quote_is_substring(fakes.A_PAGE1_METHOD, c.text))
    calls, queries, prompts = [], [], []
    decision_count = 0
    qa_count = 0
    revised = "NQ benchmark 41.2 EM missing numerical result"

    def respond(request):
        nonlocal decision_count, qa_count
        body = json.loads(request.content)
        schema = json.loads(body["messages"][0]["content"].split("\n", 1)[1])["title"]
        prompt = body["messages"][-1]["content"]
        calls.append(schema)
        if schema == "DecisionDraft":
            decision_count += 1
            if decision_count == 1:
                output = {"action": "ANSWER_QUESTION", "args": {}, "reason": "Assess cached evidence"}
            elif decision_count == 2:
                assert "Missing benchmark result" in prompt
                output = {
                    "action": "RETRIEVE_PASSAGES",
                    "args": {"query": revised, "requirement_ids": ["result"]},
                    "reason": "Find concrete missing result",
                }
            elif decision_count == 3:
                output = {"action": "ANSWER_QUESTION", "args": {}, "reason": "Use the one allowed supplement"}
            else:
                output = {"action": "STOP", "args": {}, "reason": "No additional supported result"}
        elif schema == "AnswerDraft":
            qa_count += 1
            prompts.append(prompt)
            blocks = re.findall(
                r"\[(\d+)\] paper=[^ ]+ page=\d+\n(.*?)(?=\n\n\[|\n\nAnswer with)", prompt, re.S
            )
            if qa_count == 1 or not new_evidence:
                i = next(int(i) for i, text in blocks if quote_is_substring(fakes.A_PAGE1_METHOD, text))
                output = {
                    "claims": [
                        {
                            "text": "The module optimizes evidence grounding",
                            "citations": [{"passage": i, "quote": fakes.A_PAGE1_METHOD}],
                        }
                    ]
                }
            else:
                i = next(int(i) for i, text in blocks if quote_is_substring(fakes.A_PAGE2_RESULT, text))
                output = {
                    "claims": [
                        {
                            "text": "NQ reaches 41.2 EM",
                            "citations": [{"passage": i, "quote": fakes.A_PAGE2_RESULT}],
                        }
                    ]
                }
        elif schema == "CompletionReview":
            evidence = json.loads(prompt.split("Evidence:\n")[1])
            context = json.loads(prompt.split("Locked source context:\n")[1].split("\nEvidence:")[0])
            complete = any(e["text"] == "NQ reaches 41.2 EM" for e in evidence)
            checks = []
            for rid, subject, target in [
                ("method", "module", "evidence grounding"),
                ("result", "NQ", "41.2 EM"),
            ]:
                claim = next((e for e in evidence if subject in e["text"]), None)
                checks.append(
                    {
                        "requirement_id": rid,
                        "complete": bool(claim),
                        "supported": bool(claim),
                        "claim_ids": [claim["id"]] if claim else [],
                        "missing_evidence": [] if claim else ["Missing benchmark result"],
                        "items": [{"subject": subject, "target": target}],
                        "witnesses": [
                            {
                                "item_index": 0,
                                "claim_id": claim["id"],
                                "answer_quote": claim["text"],
                                "relation": "optimizes" if rid == "method" else "reaches",
                            }
                        ]
                        if claim
                        else [],
                    }
                )
            output = {
                "complete": complete,
                "requirements": checks,
                "claim_reviews": [
                    {
                        "claim_id": e["id"],
                        "supported": True,
                        "context_chunk_ids": [c["chunk_id"] for c in context
                                              if c["chunk_id"] in {s["chunk_id"] for s in e["sources"]}],
                    }
                    for e in evidence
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
    retrieve = services["index"].retrieve

    async def observe(query, locked_scope, ctx):
        queries.append(query)
        assert query == revised
        result = await retrieve(query, locked_scope, ctx)
        if not new_evidence:
            result.passages = [p for p in result.passages if p.chunk.id == method_chunk.id]
        return result

    monkeypatch.setattr(services["index"], "retrieve", observe)

    async def runner(ctx, job):
        state = build_initial_state(topic, job.id, scope, [ready.id])
        state.task_passage_ids[str(task.id)] = [method_chunk.id]
        state.task_requirement_passage_ids[str(task.id)] = {
            "method": [method_chunk.id],
            "result": [method_chunk.id],
        }
        repo.save_state(state)
        return await services["controller"].run(job.id, ctx, state)

    services["jobs"].register(JobKind.RESEARCH, runner)
    job = services["jobs"].submit(JobKind.RESEARCH, {})
    await services["jobs"].drain(timeout=3)
    final = repo.job(job.id)
    state = repo.load_state(job.id)
    assert qa_count == 2 and state.task_answer_attempts[str(task.id)] == 2
    assert queries == [revised]
    assert state.plan.tasks[0].state == ("ANSWERED" if new_evidence else "PARTIAL")
    assert calls.count("CompletionReview") == 2
    assert final.usage.corrections == 1
    report = repo.report(state.report_id)
    assert ("NQ reaches 41.2 EM" in report.markdown) is new_evidence
    assert ("Missing benchmark result" in report.markdown) is not new_evidence
    assert final.usage == state.usage
    app = create_app(build_default_service(Settings(data_dir=tmp_path / "default")), research=services)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://offline.local"
    ) as client:
        export = await client.get(
            f"/api/v1/research/reports/{state.report_id}/export", params={"format": "markdown"}
        )
    assert export.status_code == 200 and export.text == report.markdown
