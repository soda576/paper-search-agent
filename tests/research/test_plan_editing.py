"""Plan edits use actual routes and isolated persistence, without external calls."""

from uuid import UUID, uuid4

from paper_search.research.models import PlanTaskState
from paper_search.research.planner import PlanDraft, TaskDraft
from tests.research.test_research_api import ScriptedModel, build_client, register_paper, wait_for


def create_topic(client, services):
    paper = register_paper(services)
    response = client.post(
        "/api/v1/research/topics",
        json={"title": "Editable plan", "goal": "Old goal", "paper_ids": [str(paper.id)]},
    )
    assert response.status_code == 201
    return response.json()


def test_legacy_save_preserves_requirements_and_ignores_execution_state(tmp_path):
    client, services = build_client(tmp_path)
    with client:
        topic = create_topic(client, services)
        url = f"/api/v1/research/topics/{topic['id']}/plan"
        first = client.put(
            url,
            json={
                "revision": 1,
                "tasks": [
                    {
                        "id": str(uuid4()),
                        "question": "Datasets and sample counts?",
                        "required_fields": ["DATASET"],
                        "required_facts": ["SAMPLE_COUNT"],
                    }
                ],
            },
        )
        task = first.json()["plan"]["tasks"][0]
        second = client.put(
            url,
            json={
                "revision": 2,
                "goal": "New goal",
                "tasks": [
                    {
                        "id": task["id"],
                        "question": task["question"],
                        "purpose": "edited",
                        "selected": True,
                        "state": "ANSWERED",
                    }
                ],
            },
        )
        assert second.status_code == 200
        saved = client.get(f"/api/v1/research/topics/{topic['id']}").json()
        assert saved["plan"]["tasks"][0]["required_fields"] == ["DATASET"]
        assert saved["plan"]["tasks"][0]["required_facts"] == ["SAMPLE_COUNT"]
        assert saved["plan"]["tasks"][0]["state"] == PlanTaskState.PENDING
        assert saved["goal"] == "New goal"
        conflict = client.put(url, json={"revision": 2, "goal": "stale", "tasks": [task]})
        assert conflict.status_code == 409
        assert services["repository"].topic(UUID(topic["id"])).goal == "New goal"


def test_changed_question_invalidates_previous_requirements(tmp_path):
    client, services = build_client(tmp_path)
    with client:
        topic = create_topic(client, services)
        url = f"/api/v1/research/topics/{topic['id']}/plan"
        first = client.put(
            url,
            json={
                "revision": 1,
                "tasks": [{"question": "Sample counts?", "required_facts": ["SAMPLE_COUNT"]}],
            },
        )
        task = first.json()["plan"]["tasks"][0]
        changed = client.put(url, json={"revision": 2, "tasks": [{**task, "question": "Method?"}]})
        assert changed.status_code == 200
        assert changed.json()["plan"]["tasks"][0]["required_facts"] == []


def test_generate_uses_edited_goal_and_revision(tmp_path):
    model = ScriptedModel([PlanDraft(tasks=[TaskDraft(question="A new question")])])
    client, services = build_client(tmp_path, model=model)
    with client:
        topic = create_topic(client, services)
        response = client.post(
            f"/api/v1/research/topics/{topic['id']}/plans",
            json={"revision": 1, "goal": "Updated research goal"},
        )
        assert response.status_code == 202
        job = wait_for(client, response.json()["job"]["id"])
        assert job["state"] == "COMPLETED"
        assert "Updated research goal" in model.calls[0][0]["content"]
        saved = client.get(f"/api/v1/research/topics/{topic['id']}").json()
        assert saved["goal"] == "Updated research goal"
        assert saved["plan_revision"] == 2
        conflict = client.post(
            f"/api/v1/research/topics/{topic['id']}/plans", json={"revision": 1, "goal": "stale"}
        )
        assert conflict.status_code == 409
