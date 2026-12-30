"""One requirement list survives the plan, model, evidence and report boundaries."""

from uuid import uuid4

import pytest

from paper_search.research.completion import CompletionReview
from paper_search.research.controller import DecisionDraft
from paper_search.research.evidence import citation_from_passage
from paper_search.research.models import Claim, PlanTask, ResearchAction
from paper_search.research.planner import PlanDraft
from tests.research import fakes
from tests.research.test_evidence_handoff import state_for
from tests.research.test_plan_editing import create_topic
from tests.research.test_repair_regressions import indexed_scope
from tests.research.test_research_api import ScriptedModel, build_client, wait_for


def requirement(id="models", paper_ids=()):
    return {
        "id": id,
        "description": "Identify the construction model",
        "paper_ids": [str(p) for p in paper_ids],
        "search_query": "construct training datasets",
    }


def test_requirements_roundtrip_and_question_invalidation(tmp_path):
    client, services = build_client(tmp_path)
    with client:
        topic = create_topic(client, services)
        url = f"/api/v1/research/topics/{topic['id']}/plan"
        task = {
            "question": "Which model?",
            "answer_requirements": [requirement()],
            "answer_constraints": ["Do not confuse construction with collection"],
        }
        saved = client.put(url, json={"revision": 1, "tasks": [task]}).json()
        assert saved["plan"]["tasks"][0].get("answer_requirements") == [requirement()]
        old = saved["plan"]["tasks"][0]
        legacy = client.put(
            url, json={"revision": 2, "tasks": [{"id": old["id"], "question": old["question"]}]}
        )
        assert legacy.json()["plan"]["tasks"][0]["answer_constraints"] == task["answer_constraints"]
        changed = client.put(url, json={"revision": 3, "tasks": [{**old, "question": "Method?"}]})
        assert changed.json()["plan"]["tasks"][0]["answer_requirements"] == []
        assert changed.json()["plan"]["tasks"][0]["answer_constraints"] == []


@pytest.mark.parametrize("requirements", [[requirement(), requirement()], [requirement(paper_ids=[uuid4()])]])
def test_invalid_requirement_identity_or_scope_rejected(tmp_path, requirements):
    client, services = build_client(tmp_path)
    with client:
        topic = create_topic(client, services)
        response = client.put(
            f"/api/v1/research/topics/{topic['id']}/plan",
            json={"revision": 1, "tasks": [{"question": "Model?", "answer_requirements": requirements}]},
        )
        assert response.status_code == 422


def test_planner_keeps_requirements_in_existing_call(tmp_path):
    model = ScriptedModel(
        [
            PlanDraft.model_validate(
                {
                    "tasks": [
                        {
                            "question": "Model?",
                            "answer_requirements": [requirement()],
                            "answer_constraints": ["Do not confuse roles"],
                        }
                    ]
                }
            )
        ]
    )
    client, services = build_client(tmp_path, model=model)
    with client:
        topic = create_topic(client, services)
        response = client.post(f"/api/v1/research/topics/{topic['id']}/plans")
        assert wait_for(client, response.json()["job"]["id"])["state"] == "COMPLETED"
        saved = client.get(f"/api/v1/research/topics/{topic['id']}").json()
        assert saved["plan"]["tasks"][0].get("answer_requirements") == [requirement()]
        assert len(model.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "checks",
    [
        [],
        [{"requirement_id": "models", "complete": True, "supported": True, "claim_ids": ["unknown"]}],
        [{"requirement_id": "models", "complete": True, "supported": False, "claim_ids": []}],
    ],
)
async def test_global_complete_cannot_skip_requirement_support(tmp_path, checks):
    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    passage = (await services["index"].retrieve("grounding", scope, fakes.job_context())).passages[0]
    citation = citation_from_passage(passage, quoted_span=fakes.A_PAGE1_METHOD)
    claim = Claim(text="The model is unspecified", citation_ids=[citation.id])
    task = PlanTask.model_validate({"question": "Which model?", "answer_requirements": [requirement()]})
    model.outputs = [
        CompletionReview.model_validate(
            {"complete": True, "claim_ids": [str(claim.id)], "requirements": checks}
        )
    ]
    review = await services["tools"]._review_completion(
        task.question, [claim], [citation], model, fakes.job_context(), task,
        state_for(repo, paper, ready, scope, task.question)
    )
    assert not review.complete
    assert review.missing_evidence or review.verification_errors


@pytest.mark.asyncio
async def test_first_decision_populates_old_plan_without_extra_call(tmp_path):
    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    state = state_for(repo, paper, ready, scope, "Which model?")
    task = state.plan.tasks[0]
    model.outputs = [
        DecisionDraft.model_validate(
            {
                "action": ResearchAction.RETRIEVE_PASSAGES,
                "args": {"query": "models"},
                "answer_requirements": [requirement(paper_ids=[paper.id])],
                "answer_constraints": ["Do not confuse construction with collection"],
            }
        )
    ]
    await services["controller"]._decide(state, task, fakes.job_context(state.job_id))
    assert task.model_dump(mode="json").get("answer_requirements") == [requirement(paper_ids=[paper.id])]
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_constraints_and_resolved_gaps_use_latest_review_in_report(tmp_path):

    from paper_search.research.qa import AnswerDraft

    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    state = state_for(repo, paper, ready, scope, "Explain method and result")
    state.plan.tasks[0] = PlanTask.model_validate(
        {
            "question": "Explain method and result",
            "answer_requirements": [
                {"id": "method", "description": "Explain method"},
                {"id": "result", "description": "Explain result"},
            ],
            "answer_constraints": ["Do not investigate interview collectors"],
        }
    )
    task = state.plan.tasks[0]
    original = model.generate

    async def generate(messages, schema, ctx, **kwargs):
        prompt = messages[-1]["content"]
        if schema is AnswerDraft:
            assert "Do not investigate interview collectors" in prompt
            from paper_search.research.evidence import quote_is_substring
            i = next(source["passage"] for _, source in fakes.quote_catalog(prompt).values()
                     if quote_is_substring(fakes.A_PAGE1_METHOD, source["text"]))
            model.outputs.append(
                AnswerDraft(
                    claims=[
                        {
                            "text": "The module optimizes evidence grounding",
                            "citations": [{"passage": i, "quote": fakes.A_PAGE1_METHOD}],
                        }
                    ],
                    missing_evidence=["Interview collector unknown"],
                )
            )
        else:
            # The second requirement really remains unsupported; the unsolicited gap must disappear.
            import json

            evidence = json.loads(prompt.split("Evidence:\n", 1)[1])
            model.outputs.append(
                CompletionReview.model_validate(
                    {
                        "complete": False,
                        "requirements": [
                            {
                                "requirement_id": "method",
                                "complete": True,
                                "supported": True,
                                "claim_ids": [evidence[0]["id"]],
                                "items": [{"subject": "module", "target": "evidence grounding"}],
                                "witnesses": [{"item_index": 0, "claim_id": evidence[0]["id"],
                                               "answer_quote": evidence[0]["text"], "relation": "optimizes"}],
                            },
                            {
                                "requirement_id": "result",
                                "complete": False,
                                "missing_evidence": ["Benchmark result missing"],
                            },
                        ],
                    }
                )
            )
        return await original(messages, schema, ctx, **kwargs)

    model.generate = generate
    outcome = await services["tools"].execute(
        ResearchActionDecision(task), state, fakes.job_context(state.job_id)
    )
    assert outcome.status == "PARTIAL"
    assert outcome.missing_evidence == ["result: Benchmark result missing"]
    assert "Interview collector unknown" not in " ".join(outcome.missing_evidence)
    report = await services["reports"].write_report(state, fakes.job_context(state.job_id), review=False)
    assert "Interview collector" not in report.markdown
    assert "Benchmark result missing" in report.markdown


def ResearchActionDecision(task):
    from paper_search.research.models import ResearchDecision

    return ResearchDecision(action=ResearchAction.ANSWER_QUESTION, task_id=task.id)


@pytest.mark.asyncio
async def test_report_uses_latest_requirement_review_instead_of_old_comparison_gap(tmp_path):
    from paper_search.research.models import ComparisonRead, EvidenceAnswer

    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    state = state_for(repo, paper, ready, scope, "Explain each requested fact")
    task = state.plan.tasks[0]
    task.answer_requirements = PlanTask.model_validate(
        {"question": task.question, "answer_requirements": [{"id": "scale", "description": "Identify scale"}]}
    ).answer_requirements
    comparison = ComparisonRead(
        topic_id=state.topic_id, task_id=task.id, scope=scope, missing_evidence=["OLD scale gap"]
    )
    repo.save_comparison(comparison)
    state.comparison_ids = [comparison.id]
    passage = (await services["index"].retrieve("grounding", scope, fakes.job_context())).passages[0]
    citation = citation_from_passage(passage, quoted_span=fakes.A_PAGE1_METHOD)
    claim = Claim(text="Method evidence", citation_ids=[citation.id])
    repo.save_answer(
        state.job_id,
        EvidenceAnswer(
            question_id=task.id,
            status="PARTIAL",
            claims=[claim],
            citations=[citation],
            missing_evidence=["scale: Current missing scale"],
        ),
    )
    state.task_completion_reviews[str(task.id)] = {
        "complete": False,
        "missing_evidence": ["scale: Current missing scale"],
    }
    state.task_missing_evidence[str(task.id)] = ["scale: Current missing scale"]
    report = await services["reports"].write_report(state, fakes.job_context(state.job_id), review=False)
    assert "OLD scale gap" not in report.markdown
    assert "Current missing scale" in report.markdown


@pytest.mark.asyncio
async def test_actual_provider_decode_accepts_each_supported_requirement(tmp_path):
    import json

    import httpx

    from paper_search.research.providers import OpenAICompatibleResearchModel

    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    task = PlanTask.model_validate(
        {
            "question": "Explain each fact",
            "answer_requirements": [
                {"id": "method", "description": "Explain method", "paper_ids": [str(paper.id)]}
            ],
        }
    )
    passage = (await services["index"].retrieve("grounding", scope, fakes.job_context())).passages[0]
    citation = citation_from_passage(passage, quoted_span=fakes.A_PAGE1_METHOD)
    claim = Claim(text="The module optimizes evidence grounding", citation_ids=[citation.id])
    payload = {
        "complete": True,
        "claim_ids": [str(claim.id)],
        "requirements": [
            {"requirement_id": "method", "complete": True, "supported": True, "claim_ids": [str(claim.id)],
             "items": [{"subject": "module", "target": "evidence grounding"}],
             "witnesses": [{"item_index": 0, "claim_id": str(claim.id),
                            "answer_quote": claim.text, "relation": "optimizes"}]}
        ],
    }

    def handle(request):
        body = json.loads(request.content)
        prompt = body["messages"][-1]["content"]
        context = json.loads(prompt.split("Locked source context:\n", 1)[1].split("\nEvidence:", 1)[0])
        payload["claim_reviews"] = [{"claim_id": str(claim.id), "supported": True,
                                     "context_chunk_ids": [p["chunk_id"] for p in context]}]
        assert "Explain method" in prompt
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(payload)}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 7},
            },
        )

    model = OpenAICompatibleResearchModel(
        "https://offline.invalid",
        "fixture",
        None,
        transport=httpx.MockTransport(handle),
        max_output_tokens=256,
    )
    state = state_for(repo, paper, ready, scope, task.question)
    ctx = fakes.job_context(state.job_id)
    review = await services["tools"]._review_completion(
        task.question, [claim], [citation], model, ctx, task, state,
    )
    assert review.complete
    assert review.requirements[0].supported
    assert review.requirements[0].claim_ids == [str(claim.id)]
    assert ctx.ledger.snapshot().model_calls == 1
    assert ctx.ledger.snapshot().http_requests == 1
