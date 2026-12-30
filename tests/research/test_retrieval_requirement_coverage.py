import pytest

from paper_search.research.models import PlanTask, ResearchAction, ResearchDecision
from tests.research import fakes
from tests.research.test_evidence_handoff import state_for
from tests.research.test_repair_regressions import indexed_scope


@pytest.mark.asyncio
async def test_explicit_query_reaches_requirement_cache_and_generator(tmp_path):
    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    state = state_for(repo, paper, ready, scope, "Explain method and benchmark")
    state.plan.tasks[0] = PlanTask.model_validate(
        {
            "question": "Explain method and benchmark",
            "answer_requirements": [
                {
                    "id": "method",
                    "description": "Explain evidence grounding",
                    "search_query": "evidence grounding",
                },
                {"id": "result", "description": "Identify the benchmark", "search_query": "NQ benchmark"},
            ],
        }
    )
    task = state.plan.tasks[0]
    outcome = await services["tools"].execute(
        ResearchDecision(
            action=ResearchAction.RETRIEVE_PASSAGES,
            task_id=task.id,
            args={"query": task.question, "requirement_ids": ["method", "result"]},
        ),
        state,
        fakes.job_context(state.job_id),
    )
    assert set(state.model_dump().get("task_requirement_passage_ids", {}).get(str(task.id), {})) == {
        "method",
        "result",
    }
    trace = [e for e in repo.events(state.job_id) if e.payload.get("action") == "RETRIEVAL_TRACE"]
    assert {e.payload["requirement_id"] for e in trace} == {"method", "result"}
    assert all(e.payload.get("candidates") for e in trace)
    assert all(e.payload["query"] == task.question for e in trace)
    assert [e.payload["reused_result"] for e in trace] == [False, True]
    cached = services["tools"]._cached_retrieval(state, task)
    assert len(cached.passages) <= 16
    expanded = services["index"].expand_context(cached, 8)
    ids = {r for p in expanded.passages for r in p.model_dump().get("requirement_ids", [])}
    assert ids == {"method", "result"}
    assert outcome.data["passages"]


@pytest.mark.asyncio
async def test_unknown_requirement_is_rejected_and_scope_is_preserved(tmp_path):
    from paper_search.research.tools import ToolArgumentError

    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    state = state_for(repo, paper, ready, scope, "method")
    with pytest.raises(ToolArgumentError):
        await services["tools"].execute(
            ResearchDecision(
                action=ResearchAction.RETRIEVE_PASSAGES,
                task_id=state.plan.tasks[0].id,
                args={"query": "method", "requirement_ids": ["unknown"]},
            ),
            state,
            fakes.job_context(state.job_id),
        )


@pytest.mark.asyncio
async def test_neighbors_cannot_displace_another_requirement_seed(tmp_path):
    services, repo, _, _, _, scope = await indexed_scope(tmp_path)
    result = await services["index"].retrieve("evidence NQ", scope, fakes.job_context())
    result.passages[0] = result.passages[0].model_copy(update={"requirement_ids": ["first"]})
    result.passages[-1] = result.passages[-1].model_copy(update={"requirement_ids": ["second"]})
    # A two-slot context must contain both independent seeds, regardless of neighbors.
    selected = services["index"].expand_context(result, 2)
    assert {p.chunk.id for p in selected.passages} == {
        result.passages[0].chunk.id,
        result.passages[-1].chunk.id,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["model", "http", "tokens"])
async def test_internal_queries_use_actual_provider_billing(tmp_path, limit):
    import httpx

    from paper_search.research.budget import BudgetExhausted
    from paper_search.research.models import ResearchBudget
    from paper_search.research.providers import OpenAICompatibleEmbeddingProvider

    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    state = state_for(repo, paper, ready, scope, "Explain method and result")
    task = PlanTask.model_validate(
        {
            "question": "Explain method and result",
            "answer_requirements": [
                {"id": "method", "description": "method", "search_query": "grounding"},
                {"id": "result", "description": "result", "search_query": "benchmark"},
            ],
        }
    )
    state.plan.tasks = [task]
    sent = []

    def handle(request):
        sent.append(request)
        return httpx.Response(
            200,
            json={
                "data": [{"index": 0, "embedding": [1.0] + [0.0] * 63}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 0},
            },
        )

    services["index"].embeddings = OpenAICompatibleEmbeddingProvider(
        "https://offline.invalid", "fixture", None, dimension=64, transport=httpx.MockTransport(handle)
    )
    budget = ResearchBudget(
        max_model_calls=1 if limit == "model" else 30,
        max_http_requests=1 if limit == "http" else 40,
        max_model_tokens=7 if limit == "tokens" else 120000,
    )
    from paper_search.research.budget import BudgetLedger

    ctx = fakes.job_context(state.job_id, ledger=BudgetLedger(budget))
    with pytest.raises(BudgetExhausted):
        await services["tools"]._requirement_retrieval(
            state, task, None, scope, ctx, missing_only=True,
        )
    assert len(sent) == 1
    assert ctx.ledger.snapshot().model_calls == 1
    assert ctx.ledger.snapshot().http_requests == 1
    assert ctx.ledger.snapshot().input_tokens == 7
    assert str(task.id) in repo.load_state(state.job_id).task_passage_ids


@pytest.mark.asyncio
async def test_long_page_neighbors_do_not_displace_unique_other_requirement(tmp_path):
    from paper_search.research.models import DocumentScope, RetrievalResult, RetrievalStatus, RetrievedPassage

    services, repo, _, paper, _, _ = await indexed_scope(tmp_path)
    payload = fakes.write_pdf(
        [["Grounding seed. " + ("neutral detail " * 220)], ["Unique benchmark evidence."]]
    )
    imported = services["documents"].import_pdf(paper.id, payload, "long.pdf")
    ready = await services["documents"].ingest(imported.id, fakes.job_context(), services["index"])
    scope = [DocumentScope(document_id=ready.id, index_id=ready.active_index_id)]
    chunks = repo.chunks_for_index(ready.active_index_id)
    first = next(c for c in chunks if c.page == 1)
    second = next(c for c in chunks if c.page == 2)
    assert repo.neighboring_chunks(first)
    seeds = [
        RetrievedPassage(
            chunk=c, paper_id=paper.id, document_id=ready.id, fusion_score=1, requirement_ids=[r]
        )
        for c, r in [(first, "method"), (second, "result")]
    ]
    result = RetrievalResult(
        query="neutral", scope=scope, passages=seeds, status=RetrievalStatus.EVIDENCE_FOUND
    )
    selected = services["index"].expand_context(result, 2)
    assert {p.chunk.id for p in selected.passages} == {first.id, second.id}


@pytest.mark.asyncio
async def test_agent_gap_query_is_not_replaced_after_requirements_have_candidates(tmp_path):
    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    state = state_for(repo, paper, ready, scope, "Explain method")
    task = PlanTask.model_validate(
        {
            "question": "Explain method",
            "answer_requirements": [
                {"id": "method", "description": "Explain method", "search_query": "evidence grounding"}
            ],
        }
    )
    state.plan.tasks = [task]
    ctx = fakes.job_context(state.job_id)
    await services["tools"]._requirement_retrieval(state, task, task.question, scope, ctx)
    await services["tools"]._requirement_retrieval(state, task, "specific new gap query", scope, ctx)
    traces = [e.payload for e in repo.events(state.job_id) if e.payload.get("action") == "RETRIEVAL_TRACE"]
    assert traces[-1]["query"] == "specific new gap query"
