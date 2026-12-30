"""C30 automatic capacity contracts; provider responses are explicitly synthetic."""

import json
from collections import Counter
from pathlib import Path
from uuid import UUID

import pytest
from pydantic import ValidationError

from paper_search.research.planner import PlanDraft
from tests.research.replay import load_replay
from tests.research.test_plan_contract import plan_client
from tests.research.test_research_api import register_paper, wait_for

FIXTURE = Path(__file__).parent / "fixtures/c30-c29-plan.json"


def test_actual_c29_plan_exceeds_automatic_capacity():
    payload = load_replay(FIXTURE)
    tasks = payload["tasks"]
    assert len(tasks) == 7
    assert sum(len(t["answer_requirements"]) for t in tasks) == 25
    assert 2 * len(tasks) + 1 == 15 > 12
    # Persisted API plan only, never passed off as the original provider wire.
    with pytest.raises(ValidationError):
        PlanDraft.model_validate({"tasks": tasks})


@pytest.mark.parametrize("tasks", [
    [],  # A goal that cannot fit must fail explicitly, preserving the saved plan.
    [{"question": str(i)} for i in range(4)],
    [{"question": str(i), "answer_requirements": [
        {"id": str(j), "description": f"Fact {j}"} for j in range(3)]} for i in range(3)],
    [{"question": "Old facts", "required_facts": [f"Legacy {j}" for j in range(8)]},
     {"question": "Extra", "required_facts": ["One more fact"]}],
])
def test_provider_rejects_over_capacity_without_truncating_saved_plan(tmp_path, tasks):
    client, services, requests = plan_client(tmp_path, tasks)
    with client:
        paper = register_paper(services)
        topic = client.post("/api/v1/research/topics", json={
            "title": "Capacity", "goal": "Describe the requested mechanisms only",
            "paper_ids": [str(paper.id)],
        }).json()
        url = f"/api/v1/research/topics/{topic['id']}"
        saved = client.put(url + "/plan", json={
            "revision": topic["plan_revision"], "tasks": [{"question": "Retain explicit user goal"}],
        }).json()
        job = wait_for(client, client.post(url + "/plans", json={}).json()["job"]["id"])
        assert job["state"] == "FAILED", job
        assert job["error_code"] == "PLAN_OUTPUT_INVALID"
        assert job["usage"]["model_calls"] == job["usage"]["http_requests"] == len(requests) == 1
        loaded = client.get(url).json()
        assert loaded["plan"] == saved["plan"]
        assert loaded["plan_revision"] == saved["plan_revision"]


def test_small_provider_plan_keeps_goal_all_papers_roles_and_constraints(tmp_path):
    tasks = []
    client, services, requests = plan_client(tmp_path, tasks)
    with client:
        papers = [register_paper(services), register_paper(services, "b")]
        ids = [str(p.id) for p in papers]
        constraints = ["Only author-stated limitations", "Keep design and analysis roles distinct"]
        goal = "Compare mechanisms and author-stated limitations; keep design and analysis roles distinct"
        for i, question in enumerate(["Compare requested mechanisms", "Compare author-stated limitations",
                                      "Explain their requested relationship"]):
            tasks.append({"question": question, "answer_constraints": constraints,
                          "answer_requirements": [{"id": f"r{i}-{j}",
                                                   "description": f"Requested fact {i}-{j}",
                                                   "paper_ids": ids, "search_query": "neutral mechanism"}
                                                  for j in range(3 if i < 2 else 2)]})
        topic = client.post("/api/v1/research/topics", json={
            "title": "Small plan", "goal": goal, "paper_ids": ids,
        }).json()
        url = f"/api/v1/research/topics/{topic['id']}"
        job = wait_for(client, client.post(url + "/plans", json={}).json()["job"]["id"])
        assert job["state"] == "COMPLETED", job
        loaded = client.get(url).json()
        assert loaded["goal"] == goal and loaded["paper_ids"] == ids
        assert [{k: t[k] for k in tasks[0]} for t in loaded["plan"]["tasks"]] == tasks
        assert all(t["state"] == "PENDING" for t in loaded["plan"]["tasks"])
        schema = json.loads(requests[0]["messages"][0]["content"].split("\n", 1)[1])
        assert schema["properties"]["tasks"]["maxItems"] == 3
        assert "at most 8 answer_requirements in total" in schema["properties"]["tasks"]["description"]
        prompt = requests[0]["messages"][-1]["content"]
        assert goal in prompt and all(p in prompt for p in ids)
        assert "12 actions" in prompt and "30 model calls" in prompt
        assert "Do not add research goals" in prompt
        assert "Do not create separate per-paper collection tasks" in prompt
        assert ("Preserve every explicit user goal, all selected papers, "
                "necessary roles and restrictions") in prompt
        assert "return an empty tasks list rather than a subset of the goal" in prompt
        assert len(requests) == job["usage"]["model_calls"] == job["usage"]["http_requests"] == 1
        (tmp_path / "small-plan-witness.json").write_text(json.dumps({
            "synthetic_offline": True, "request": requests[0], "job": job, "topic": loaded,
        }, indent=2))


def test_manual_eight_task_plan_and_legacy_facts_remain_editable(tmp_path):
    client, services, requests = plan_client(tmp_path, [])
    with client:
        paper = register_paper(services)
        topic = client.post("/api/v1/research/topics", json={
            "title": "Manual", "goal": "User-authored plan", "paper_ids": [str(paper.id)],
        }).json()
        url = f"/api/v1/research/topics/{topic['id']}"
        tasks = [{"question": f"Manual question {i}", "required_facts": ["SAMPLE_COUNT"],
                  "answer_requirements": [{"id": str(j), "description": f"Fact {j}"} for j in range(8)]}
                 for i in range(8)]
        response = client.put(url + "/plan", json={"revision": topic["plan_revision"], "tasks": tasks})
        assert response.status_code == 200, response.text
        saved = response.json()
        assert len(saved["plan"]["tasks"]) == 8
        from paper_search.research.controller import build_initial_state
        state = build_initial_state(
            services["repository"].topic(UUID(topic["id"])), UUID(topic["id"]), [], [],
        )
        assert len(state.plan.tasks) == 8
        assert all(len(t.answer_requirements) == 8 and t.required_facts == ["SAMPLE_COUNT"]
                   for t in state.plan.tasks)
        assert client.put(url + "/plan", json={
            "revision": saved["plan_revision"], "tasks": tasks + [tasks[0]],
        }).status_code == 422
        assert not requests


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_witness", [False, True])
async def test_fixed_small_plan_controller_real_ledger_and_cited_report(tmp_path, bad_witness):
    """Synthetic text corpus, real retrieval/QA/review/report; no PDF or fake ANSWERED."""
    import re
    from uuid import uuid4

    import httpx

    from paper_search.config import Settings
    from paper_search.research.evidence import quote_is_substring, validate_citation
    from paper_search.research.models import DocumentRead, JobKind, PageText, TextChunk, TopicRead
    from paper_search.research.providers import (
        OpenAICompatibleEmbeddingProvider,
        OpenAICompatibleResearchModel,
    )
    from paper_search.research.repository import ResearchRepository
    from paper_search.research.wiring import build_research_services
    from tests.research import fakes

    chat_calls, embedding_calls, turns = [], [], {}
    sentences = [
        ["Cedar uses amber signals.", "Cedar acknowledges narrow scope.", "Cedar assigns the design role."],
        ["Boreal uses blue signals.", "Boreal acknowledges limited coverage.",
         "Boreal assigns the analysis role."],
    ]
    questions = [
        "Compare requested mechanisms", "Compare author-stated limitations", "Compare assigned roles",
    ]
    # The fixed plan isolates Controller feasibility from planner generation quality.
    tasks = []

    def chat_response(request):
        body = json.loads(request.content)
        chat_calls.append(body)
        schema = json.loads(body["messages"][0]["content"].split("\n", 1)[1])
        kind = schema["title"]
        prompt = body["messages"][-1]["content"]
        if kind == "DecisionDraft":
            question = prompt.split("Current sub-question: ", 1)[1].split("\n", 1)[0]
            turn = turns.get(question, 0)
            turns[question] = turn + 1
            action = ["RETRIEVE_PASSAGES", "ANSWER_QUESTION", "STOP"][min(turn, 2)]
            payload = {"action": action, "args": {"query": question}, "reason": "Fixed offline test decision"}
        elif kind == "AnswerDraft":
            question = next(q for q in questions if f"Question: {q}" in prompt)
            i = questions.index(question)
            blocks = re.findall(r"\[(\d+)\] paper=[^ ]+ page=\d+\n(.*?)(?=\n\n\[|\n\nAnswer with)",
                                prompt, re.S)
            payload = {"claims": [
                {"text": paper[i], "citations": [{"passage": next(int(n) for n, text in blocks
                                                                   if quote_is_substring(paper[i], text)),
                                                  "quote": paper[i]}]}
                for paper in sentences
            ]}
        elif kind == "CompletionReview":
            evidence = json.loads(prompt.split("Evidence:\n", 1)[1])
            context = json.loads(prompt.split("Locked source context:\n", 1)[1].split("\nEvidence:", 1)[0])
            requirements = json.loads(prompt.split("Requirements: ", 1)[1].split("\n", 1)[0])
            reviews = []
            for requirement in requirements:
                claim = next(c for c in evidence
                             if c["sources"][0]["paper_id"] == requirement["paper_ids"][0])
                subject, relation, target = claim["text"].rstrip(".").split(" ", 2)
                witness = {"item_index": 0, "claim_id": claim["id"], "answer_quote": claim["text"],
                           "subject_quote": subject, "relation_quote": relation, "target_quote": target,
                           "relation": relation}
                if bad_witness and requirement["id"].startswith("r0-"):
                    witness["target_quote"] = "fabricated target"
                reviews.append({"requirement_id": requirement["id"], "complete": True, "supported": True,
                                "claim_ids": [claim["id"]], "items": [{"subject": subject, "target": target}],
                                "witnesses": [witness]})
            payload = {"complete": True, "claim_ids": [c["id"] for c in evidence], "requirements": reviews,
                       "claim_reviews": [{"claim_id": c["id"], "supported": True,
                                          "context_chunk_ids": [x["chunk_id"] for x in context
                                                                if x["chunk_id"] in
                                                                {s["chunk_id"] for s in c["sources"]}]}
                                         for c in evidence]}
        elif kind == "ReportDraft":
            payload = {"missing_evidence": []}
        else:
            raise AssertionError(kind)
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(payload)}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 30},
        })

    def embedding_response(request):
        body = json.loads(request.content)
        embedding_calls.append(body)
        return httpx.Response(200, json={"data": [
            {"index": i, "embedding": [1.0, 0.0]} for i, _ in enumerate(body["input"])],
            "usage": {"prompt_tokens": 5, "completion_tokens": 0}})

    model = OpenAICompatibleResearchModel(
        "https://offline.invalid", "mock-chat", None,
        transport=httpx.MockTransport(chat_response), max_output_tokens=1024,
    )
    embedding = OpenAICompatibleEmbeddingProvider(
        "https://offline.invalid", "mock-embedding", None,
        dimension=2, transport=httpx.MockTransport(embedding_response),
    )
    repo = ResearchRepository(str(tmp_path / "research.sqlite3"))
    services = build_research_services(Settings(data_dir=tmp_path), repo, research_model=model,
                                       embedding_provider=embedding)
    setup_ctx = fakes.job_context()
    papers = []
    for n, name in enumerate(["a", "b"]):
        paper = repo.register_paper(fakes.fixture_papers()[name], [f"offline:{name}"])
        papers.append(paper)
        document = repo.save_document(DocumentRead(id=uuid4(), paper_id=paper.id, version_hash=f"mock-{n}",
                                                   original_name="synthetic-text", status="INDEXING"))
        text = " ".join(sentences[n])
        repo.save_pages(document.id, [
            PageText(page=1, raw_text=text, normalized_text=text, parse_quality="TEXT"),
        ])
        index = services["index"].prepare(document.id)
        chunks = [TextChunk(id=f"mock-{n}", index_id=index.id, page=1, ordinal=0, text=text,
                            span_start=0, span_end=len(text))]
        batch = await embedding.embed([text], setup_ctx)
        services["index"].store(index.id, chunks, batch)
        services["index"].activate(document.id, index.id)
    assert (setup_ctx.ledger.usage.model_calls == setup_ctx.ledger.usage.http_requests
            == len(embedding_calls) == 2)
    setup_embedding_calls = len(embedding_calls)
    for i, question in enumerate(questions):
        tasks.append({"question": question, "answer_constraints": ["Keep paper roles distinct"],
                      "answer_requirements": [{"id": f"r{i}-{j}", "description": sentences[j][i],
                                               "paper_ids": [str(p.id)]} for j, p in enumerate(papers)]})
    from paper_search.research.models import PlanTask, ResearchPlan
    draft = PlanDraft.model_validate({"tasks": tasks})
    topic = repo.save_topic(TopicRead(
        title="Fixed small plan", goal="; ".join(questions), paper_ids=[p.id for p in papers],
        plan=ResearchPlan(tasks=[PlanTask(**t.model_dump()) for t in draft.tasks]),
    ))
    job = services["jobs"].submit(JobKind.RESEARCH, {"topic_id": str(topic.id)})
    await services["jobs"].drain()
    final = services["jobs"].get(job.id)
    _, run = services["jobs"].result(job.id)
    state = repo.load_state(job.id)
    report = repo.report(run.report_id)
    retrieval_traces = [e.payload for e in repo.events(job.id, limit=1000)
                        if e.payload.get("action") == "RETRIEVAL_TRACE"]
    chat_kinds = [json.loads(body["messages"][0]["content"].split("\n", 1)[1])["title"]
                  for body in chat_calls]
    request_audit = {
        "synthetic_offline": True, "bad_witness": bad_witness,
        "setup_embedding_requests": setup_embedding_calls,
        "research_embedding_inputs": [body["input"] for body in embedding_calls[setup_embedding_calls:]],
        "chat_kinds": chat_kinds, "retrieval_traces": retrieval_traces,
        "usage": run.usage.model_dump(mode="json"),
    }
    (tmp_path / "request-audit.json").write_text(json.dumps(request_audit, indent=2))
    assert report.claims and report.citations and report.markdown.strip()
    assert all(validate_citation(c, state.scope, repo)[0] is not None for c in report.citations)
    assert all(c.citation_ids for c in report.claims)
    research_embeddings = embedding_calls[setup_embedding_calls:]
    assert run.usage.model_calls == run.usage.http_requests == len(chat_calls) + len(research_embeddings)
    assert run.usage.input_tokens == 20 * len(chat_calls) + 5 * len(research_embeddings)
    assert run.usage.output_tokens == 30 * len(chat_calls)
    assert all(value == 0 for key, value in run.usage.model_dump().items() if key.startswith("held_"))
    assert run.usage.actions <= 12 and run.usage.model_calls < 30
    assert run.usage.corrections == run.usage.output_recoveries == 0
    # Each query is retrieved independently in two distinct paper scopes. The
    # same-query/same-scope result cache must not cross paper ownership boundaries.
    assert [body["input"] for body in research_embeddings] == [[q] for q in questions for _ in papers]
    assert len(retrieval_traces) == len(research_embeddings) == 6
    for i, task in enumerate(run.plan.tasks):
        traces = [trace for trace in retrieval_traces if trace["task_id"] == str(task.id)]
        assert [trace["requirement_id"] for trace in traces] == [f"r{i}-{j}" for j in range(2)]
        assert all(trace["query"] == questions[i] and not trace["reused_result"] for trace in traces)
        for trace, paper in zip(traces, papers, strict=True):
            assert len(trace["scope"]) == 1
            assert repo.index_owner(UUID(trace["scope"][0]["index_id"]))[1] == paper.id
            assert trace["selected_chunk_ids"]
            assert all(repo.index_owner(repo.chunk(chunk_id).index_id)[1] == paper.id
                       for chunk_id in trace["selected_chunk_ids"])
    if bad_witness:
        assert run.state == "PARTIAL" and run.plan.tasks[0].state == "PARTIAL"
        assert state.task_completion_reviews[str(run.plan.tasks[0].id)]["verification_errors"]
        assert all(t.state == "ANSWERED" for t in run.plan.tasks[1:])
    else:
        assert run.state == "COMPLETED", final
        assert all(t.state == "ANSWERED" for t in run.plan.tasks)
        assert len(report.claims) == 6 and run.usage.actions == 7
        assert Counter(chat_kinds) == {
            "DecisionDraft": 6, "AnswerDraft": 3, "CompletionReview": 3, "ReportDraft": 1,
        }
        # 13 chats + 6 scoped query embeddings = 19; the 2 indexing calls are separate.
        assert len(chat_calls) == 13 and run.usage.model_calls == 19
        assert all(review["complete"] for review in state.task_completion_reviews.values())
    (tmp_path / "controller-witness.json").write_text(json.dumps({
        "synthetic_offline": True, "bad_witness": bad_witness,
        "setup_usage": setup_ctx.ledger.snapshot().model_dump(mode="json"),
        "job": final.model_dump(mode="json"), "run": run.model_dump(mode="json"),
        "report": report.model_dump(mode="json"), "state": state.model_dump(mode="json"),
        "chat_requests": len(chat_calls), "research_embedding_requests": len(research_embeddings),
    }, indent=2))
