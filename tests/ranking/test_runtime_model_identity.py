import json
from dataclasses import replace

import httpx
import pytest

from paper_search.evaluation.p15_compact import P15Configuration
from paper_search.ranking.p15_final_ranker import (
    apply_p23_runtime_output_strategy,
    build_p15_final_ranker,
)
from tests.ranking.test_p15_final_ranker import _candidates, _intent


@pytest.mark.asyncio
@pytest.mark.parametrize("base_url,returned,completed", [
    ("https://api.deepseek.com", "deepseek-flash", True),
    ("https://api.deepseek.com/v1", "deepseek-flash", True),
    ("https://api.deepseek.com", "deepseek-v4-pro", False),
    ("https://fake.test/v1", "deepseek-flash", False),
    ("https://fake.test/v1", "deepseek-v4-flash", True),
])
async def test_runtime_ranker_preserves_actual_identity_and_frozen_default(
    base_url, returned, completed
):
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        candidates = json.loads(body["messages"][1]["content"])["candidates"]
        assert len(candidates) == 20
        return httpx.Response(200, json={
            "model": returned,
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                "r": [[candidate["candidate_id"], 100 - i] for i, candidate in enumerate(candidates)]
            })}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        })

    ranker = build_p15_final_ranker(base_url=base_url, api_key="offline-fixture")
    ranker.client = replace(ranker.client, transport=httpx.MockTransport(respond))
    outcome = apply_p23_runtime_output_strategy(
        await ranker.rank(_intent(), _candidates(100), case_id="runtime-official-id")
    )

    assert len(requests) == 1
    assert requests[0]["model"] == "deepseek-v4-flash"
    assert P15Configuration().model == "deepseek-v4-flash"
    assert (outcome.trace["status"] == "completed") == completed
    assert len(outcome.formal_candidates) == 20
    assert len(outcome.additional_candidates) == 80
    if completed:
        assert outcome.trace["model_trace"]["actual_model"] == returned
        assert all(p.ranking_score is not None for p in outcome.formal_candidates)
    else:
        assert outcome.trace["failure_code"] == "P15_SELECTOR_MODEL_MISMATCH"
