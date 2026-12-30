"""Output-format recovery must not starve semantic research corrections."""

import json
import re
from dataclasses import replace

import httpx
import pytest

from paper_search.research.budget import BudgetExhausted, BudgetLedger
from paper_search.research.controller import DecisionDraft
from paper_search.research.models import ResearchBudget
from paper_search.research.providers import OpenAICompatibleResearchModel
from paper_search.research.qa import AnswerDraft
from tests.research import fakes
from tests.research.test_repair_regressions import indexed_scope


def response(content, *, length=False):
    return httpx.Response(200, json={
        "choices": [{"finish_reason": "length" if length else "stop", "message": {"content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20},
    })


@pytest.mark.asyncio
async def test_format_recovery_keeps_the_semantic_correction_allowance():
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return response("{" if len(requests) % 2 else '{"claims":[]}', length=len(requests) % 2 == 1)

    model = OpenAICompatibleResearchModel("https://fixture.test", "mock", None,
                                         transport=httpx.MockTransport(respond), max_output_tokens=512)
    ctx = fakes.job_context(ledger=BudgetLedger(ResearchBudget(max_corrections=1)))
    for _ in range(2):
        await model.generate([{"role": "user", "content": "q"}], AnswerDraft, ctx)
    correction = ctx.ledger.reserve_correction()
    ctx.ledger.settle(correction)
    assert ctx.ledger.snapshot().corrections == 1
    assert ctx.ledger.snapshot().output_recoveries == 2
    assert ctx.ledger.snapshot().model_calls == ctx.ledger.snapshot().http_requests == 4
    assert ctx.ledger.snapshot().input_tokens == 40
    assert ctx.ledger.snapshot().output_tokens == 80


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["model", "http"])
async def test_format_recovery_still_cannot_exceed_model_or_http_budget(boundary):
    requests = []

    def respond(request):
        requests.append(request)
        return response("{", length=True)

    model = OpenAICompatibleResearchModel("https://fixture.test", "mock", None,
                                         transport=httpx.MockTransport(respond), max_output_tokens=512)
    budget = ResearchBudget(**{f"max_{boundary}_calls" if boundary == "model" else "max_http_requests": 1})
    ctx = fakes.job_context(ledger=BudgetLedger(budget))
    with pytest.raises(BudgetExhausted):
        await model.generate([{"role": "user", "content": "q"}], AnswerDraft, ctx)
    assert len(requests) == 1
    assert ctx.ledger.snapshot().output_recoveries == 0
    assert ctx.ledger.snapshot().corrections == 0


@pytest.mark.asyncio
async def test_official_deepseek_uses_bounded_thinking_by_call_purpose():
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return response('{"action":"STOP"}' if len(requests) == 1 else '{"claims":[]}')

    ctx = fakes.job_context()
    official = OpenAICompatibleResearchModel("https://api.deepseek.com", "deepseek-v4-flash", None,
                                            transport=httpx.MockTransport(respond))
    await official.generate([{"role": "user", "content": "decide"}], DecisionDraft, ctx)
    await official.generate([{"role": "user", "content": "extract"}], AnswerDraft,
                            replace(ctx, structured_generation=True))
    compatible = OpenAICompatibleResearchModel("https://fixture.test", "deepseek-v4-flash", None,
                                              transport=httpx.MockTransport(respond))
    await compatible.generate([{"role": "user", "content": "extract"}], AnswerDraft,
                              replace(ctx, structured_generation=True))
    assert requests[0]["reasoning_effort"] == "low"
    assert requests[1]["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in requests[2] and "thinking" not in requests[2]
    assert all(r["model"] == "deepseek-v4-flash" for r in requests)


@pytest.mark.asyncio
async def test_qa_marks_its_real_provider_call_as_structured_extraction(tmp_path):
    services, _, _, _, _, scope = await indexed_scope(tmp_path)
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        content = body["messages"][-1]["content"]
        blocks = re.findall(r"\[(\d+)\] paper=[^ ]+ page=\d+\n(.*?)(?=\n\n\[|\n\nAnswer with)", content, re.S)
        position = next(int(i) for i, text in blocks if "evidence grounding" in text)
        return response(json.dumps({"claims": [{"text": "Grounded retrieval.", "citations": [{
            "passage": position, "quote": fakes.A_PAGE1_METHOD,
        }]}]}))

    services["qa"].model = OpenAICompatibleResearchModel(
        "https://api.deepseek.com", "deepseek-v4-flash", None, transport=httpx.MockTransport(respond),
    )
    answer = await services["qa"].answer("How does retrieval work?", scope, fakes.job_context())
    assert answer.status == "ANSWERED" and answer.citations
    assert requests[0]["thinking"] == {"type": "disabled"}
