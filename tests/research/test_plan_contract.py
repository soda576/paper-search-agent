"""Plan contracts through real provider decoding and isolated API persistence."""

import json
from uuid import UUID, uuid4

import httpx
import pytest

from paper_search.research.controller import build_initial_state
from paper_search.research.models import PlanTask
from paper_search.research.providers import OpenAICompatibleResearchModel
from paper_search.research.repository import ResearchRepository
from tests.research.test_research_api import build_client, register_paper, wait_for


def plan_client(tmp_path, task, *, finish_reason="stop"):
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        reason = finish_reason[len(requests) - 1] if isinstance(finish_reason, list) else finish_reason
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps({"tasks": task})},
                         "finish_reason": reason}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 30},
        })

    model = OpenAICompatibleResearchModel(
        "https://offline.invalid/v1", "offline", None, transport=httpx.MockTransport(respond),
    )
    client, services = build_client(tmp_path, model=model)
    return client, services, requests


@pytest.mark.parametrize("legacy", [False, True])
def test_provider_plan_saves_preserves_and_loads(tmp_path, legacy):
    descriptions = ["Cedar design statements", "Boreal interpretation statements",
                    "Definitions explicitly supplied by the papers"]
    task = {"question": "Compare the selected designs", "required_fields": ["METHOD"],
            "required_facts": ["SAMPLE_COUNT"], "answer_constraints": ["Use author statements"]}
    client, services, requests = plan_client(tmp_path, [task])
    with client:
        paper = register_paper(services)
        explicit = {"id": "legacy-fact-1", "description": descriptions[0],
                    "paper_ids": [str(paper.id)], "search_query": "neutral design"}
        task["answer_requirements"] = [explicit]
        if legacy:
            task["required_facts"] += descriptions + [descriptions[1], "SAMPLE_COUNT"]
        else:
            task["answer_requirements"] += [
                {"id": f"explicit-{i}", "description": text} for i, text in enumerate(descriptions[1:])
            ]
        topic = client.post("/api/v1/research/topics", json={
            "title": "Neutral contract", "goal": "Compare selected designs",
            "paper_ids": [str(paper.id)],
        }).json()
        response = client.post(f"/api/v1/research/topics/{topic['id']}/plans", json={})
        assert response.status_code == 202
        job = wait_for(client, response.json()["job"]["id"])
        assert job["state"] == "COMPLETED", job
        assert job["usage"]["model_calls"] == 1
        assert job["usage"]["http_requests"] == 1
        assert len(requests) == 1
        schema = json.loads(requests[0]["messages"][0]["content"].split("\n", 1)[1])
        assert schema["$defs"]["TaskDraft"]["properties"]["required_facts"] == (
            PlanTask.model_json_schema()["properties"]["required_facts"]
        )
        saved = client.get(f"/api/v1/research/topics/{topic['id']}").json()
        assert saved["plan_revision"] == 2
        actual = saved["plan"]["tasks"][0]
        assert actual["required_facts"] == ["SAMPLE_COUNT"]
        assert actual["required_fields"] == ["METHOD"]
        assert actual["answer_constraints"] == task["answer_constraints"]
        assert [r["description"] for r in actual["answer_requirements"]] == descriptions
        assert actual["answer_requirements"][0] == explicit
        assert len({r["id"] for r in actual["answer_requirements"]}) == 3
        # Reopen SQLite and use the Controller's actual state-loading entry point.
        reopened = ResearchRepository(str(tmp_path / "research.sqlite3"))
        state = build_initial_state(reopened.topic(UUID(topic["id"])), uuid4(), [], [])
        assert state.plan.model_dump(mode="json") == saved["plan"]
        assert services["jobs"].result(UUID(job["id"]))[1].model_dump(mode="json") == saved["plan"]
        (tmp_path / "contract-witness.json").write_text(json.dumps({
            "synthetic_offline": True, "legacy": legacy, "request": requests[0],
            "job": job, "saved_topic": saved, "controller_state": state.model_dump(mode="json"),
        }, indent=2))


@pytest.mark.parametrize("bad", [
    {"required_facts": [7]},
    {"required_facts": "description"},
    {"required_facts": [None]},
    {"required_facts": [{}]},
    {"required_facts": [""]},
    {"required_facts": ["   "]},
    {"required_facts": ["x" * 1001]},
    {"required_facts": [f"fact {i}" for i in range(9)]},
    {"required_facts": ["extra"], "answer_requirements": [
        {"id": str(i), "description": str(i)} for i in range(8)]},
    {"answer_requirements": [{"id": "same", "description": "one"},
                             {"id": "same", "description": "two"}]},
    {"required_facts": ["legacy"], "answer_requirements": [
        {"id": "scope", "description": "Scoped fact", "paper_ids": [str(uuid4())]}]},
    {"answer_requirements": [{"id": str(i), "description": str(i)} for i in range(9)]},
])
def test_invalid_provider_plan_is_terminal_and_does_not_save(tmp_path, bad):
    client, services, requests = plan_client(tmp_path, [{"question": "Neutral question", **bad}])
    with client:
        paper = register_paper(services)
        topic = client.post("/api/v1/research/topics", json={
            "title": "Invalid contract", "goal": "Neutral goal", "paper_ids": [str(paper.id)],
        }).json()
        topic = client.put(f"/api/v1/research/topics/{topic['id']}/plan", json={
            "revision": topic["plan_revision"], "tasks": [{"question": "Keep this saved plan"}],
        }).json()
        response = client.post(f"/api/v1/research/topics/{topic['id']}/plans", json={})
        job = wait_for(client, response.json()["job"]["id"])
        assert job["state"] == "FAILED", job
        assert job["error_code"] == "PLAN_OUTPUT_INVALID"
        assert job["stop_reason"] == "PLAN_OUTPUT_INVALID"
        assert len(requests) == job["usage"]["model_calls"] == 1
        saved = client.get(f"/api/v1/research/topics/{topic['id']}").json()
        assert saved["plan"] == topic["plan"]
        assert saved["plan_revision"] == topic["plan_revision"]
        (tmp_path / "contract-witness.json").write_text(json.dumps({
            "synthetic_offline": True, "input": bad, "job": job, "saved_topic": saved,
        }, indent=2))


@pytest.mark.parametrize("count,finish_reason", [(9, "stop"), (1, "length")])
def test_provider_overflow_or_truncation_is_bounded(tmp_path, count, finish_reason):
    client, services, requests = plan_client(
        tmp_path, [{"question": str(i)} for i in range(count)], finish_reason=finish_reason,
    )
    with client:
        paper = register_paper(services)
        topic = client.post("/api/v1/research/topics", json={
            "title": "Overflow", "goal": "Neutral goal", "paper_ids": [str(paper.id)],
        }).json()
        response = client.post(f"/api/v1/research/topics/{topic['id']}/plans", json={})
        job = wait_for(client, response.json()["job"]["id"])
        assert job["state"] == "FAILED"
        assert job["error_code"] == "PLAN_OUTPUT_INVALID"
        assert len(requests) == (2 if finish_reason == "length" else 1)


def test_truncated_plan_keeps_existing_one_recovery(tmp_path):
    client, services, requests = plan_client(
        tmp_path, [{"question": "Describe the selected design", "required_facts": ["Method details"]}],
        finish_reason=["length", "stop"],
    )
    with client:
        paper = register_paper(services)
        topic = client.post("/api/v1/research/topics", json={
            "title": "Recovered plan", "goal": "Describe the design", "paper_ids": [str(paper.id)],
        }).json()
        response = client.post(f"/api/v1/research/topics/{topic['id']}/plans", json={})
        job = wait_for(client, response.json()["job"]["id"])
        assert job["state"] == "COMPLETED", job
        assert len(requests) == job["usage"]["model_calls"] == job["usage"]["http_requests"] == 2
        assert job["usage"]["output_recoveries"] == 1
        saved = client.get(f"/api/v1/research/topics/{topic['id']}").json()
        assert saved["plan"]["tasks"][0]["answer_requirements"][0]["description"] == "Method details"


@pytest.mark.parametrize("legacy", [False, True])
def test_eight_requirements_are_preserved_at_limit(tmp_path, legacy):
    descriptions = [f"Neutral requirement {i}" for i in range(8)]
    task = {"question": "Neutral question", "required_facts": ["SAMPLE_COUNT"]}
    if legacy:
        task["required_facts"] += descriptions
    else:
        task["answer_requirements"] = [
            {"id": str(i), "description": text} for i, text in enumerate(descriptions)
        ]
    client, services, requests = plan_client(tmp_path, [task])
    with client:
        paper = register_paper(services)
        topic = client.post("/api/v1/research/topics", json={
            "title": "At limit", "goal": "Neutral goal", "paper_ids": [str(paper.id)],
        }).json()
        response = client.post(f"/api/v1/research/topics/{topic['id']}/plans", json={})
        job = wait_for(client, response.json()["job"]["id"])
        assert job["state"] == "COMPLETED", job
        saved = client.get(f"/api/v1/research/topics/{topic['id']}").json()
        actual = saved["plan"]["tasks"][0]
        assert [r["description"] for r in actual["answer_requirements"]] == descriptions
        assert actual["required_facts"] == ["SAMPLE_COUNT"]
        assert all(r["paper_ids"] == [] for r in actual["answer_requirements"])
        assert len(requests) == 1
