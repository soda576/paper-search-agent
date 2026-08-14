import json
from uuid import uuid4

import httpx
import pytest

from paper_search.agents.supervisor import (
    AgentSearchState,
    BoundedSupervisor,
    CriterionCoverage,
    OpenAICompatibleSupervisorProvider,
    SupervisorAction,
)
from paper_search.planning.models import (
    CriterionKind,
    GeneratedQuery,
    ParsedSearchIntent,
    QueryLanguage,
    QueryPurpose,
    VerificationCriterion,
)
from paper_search.verification.models import CriterionVerdict


def make_intent() -> ParsedSearchIntent:
    query = "Find 2026 Neurocomputing papers about multimodal emotion recognition"
    return ParsedSearchIntent(
        original_query=query,
        topics=("multimodal emotion recognition",),
        venues=("Neurocomputing",),
        year_from=2026,
        year_to=2026,
        verification_criteria=(
            VerificationCriterion(
                criterion_id="c0",
                kind=CriterionKind.YEAR,
                value="2026:2026",
            ),
            VerificationCriterion(
                criterion_id="c1",
                kind=CriterionKind.VENUE,
                value="Neurocomputing",
            ),
            VerificationCriterion(
                criterion_id="c2",
                kind=CriterionKind.TOPIC,
                value="multimodal emotion recognition",
            ),
        ),
        generated_queries=(
            GeneratedQuery(
                query_id="q0",
                text=query,
                language=QueryLanguage.EN,
                purpose=QueryPurpose.PRIMARY,
            ),
        ),
    )


@pytest.mark.asyncio
async def test_supervisor_returns_valid_search_decision() -> None:
    requests: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "action": "SEARCH",
                                    "target_criterion_ids": ["c2"],
                                    "query": "multimodal emotion recognition",
                                    "query_purpose": "TOPIC",
                                    "seed_ids": [],
                                    "candidate_ids": [],
                                    "reason": "topic coverage is missing",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 35},
            },
        )

    provider = OpenAICompatibleSupervisorProvider(
        base_url="https://example.test/v1",
        api_key="secret",
        model="qwen3.7-max",
        transport=httpx.MockTransport(handler),
    )
    state = AgentSearchState(
        intent=make_intent(),
        coverage=(
            CriterionCoverage(
                criterion_id="c0",
                verdict=CriterionVerdict.SUPPORT,
                supporting_candidate_count=3,
            ),
            CriterionCoverage(
                criterion_id="c1",
                verdict=CriterionVerdict.SUPPORT,
                supporting_candidate_count=2,
            ),
            CriterionCoverage(
                criterion_id="c2",
                verdict=CriterionVerdict.UNKNOWN,
            ),
        ),
        searched_queries=("multimodal affective computing",),
        max_model_tokens=2_000,
    )

    result = await provider.decide(state, max_output_tokens=500)

    assert result.decision.action is SupervisorAction.SEARCH
    assert result.decision.target_criterion_ids == ("c2",)
    assert result.total_tokens == 155
    assert requests[0]["enable_thinking"] is False
    assert requests[0]["response_format"] == {"type": "json_object"}
    assert "secret" not in repr(provider)


@pytest.mark.asyncio
async def test_supervisor_retries_one_invalid_model_response() -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        content = (
            "not-json"
            if attempts == 1
            else json.dumps(
                {
                    "action": "SEARCH",
                    "target_criterion_ids": ["c2"],
                    "query": "multimodal emotion recognition",
                    "query_purpose": "TOPIC",
                    "seed_ids": [],
                    "candidate_ids": [],
                    "reason": "topic coverage is missing",
                }
            )
        )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    supervisor = BoundedSupervisor(
        OpenAICompatibleSupervisorProvider(
            base_url="https://example.test/v1",
            api_key="secret",
            model="deepseek-v4-pro",
            transport=httpx.MockTransport(handler),
        )
    )

    result = await supervisor.decide(
        AgentSearchState(
            intent=make_intent(),
            max_model_tokens=2_000,
        )
    )

    assert attempts == 2
    assert result.decision.action is SupervisorAction.SEARCH
    assert result.total_tokens == 30


@pytest.mark.asyncio
async def test_supervisor_normalizes_deepseek_search_instruction_and_criterion_value() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "action": "SEARCH",
                                    "reason": "Search missing topic evidence",
                                    "target_criterion_ids": [
                                        "multimodal emotion recognition"
                                    ],
                                    "search_instruction": (
                                        "multimodal emotion recognition Neurocomputing"
                                    ),
                                    "candidate_ids": None,
                                    "unverified_candidate_ids": None,
                                }
                            )
                        }
                    }
                ]
            },
        )

    provider = OpenAICompatibleSupervisorProvider(
        base_url="https://example.test/v1",
        api_key="secret",
        model="deepseek-v4-pro",
        transport=httpx.MockTransport(handler),
    )

    result = await provider.decide(
        AgentSearchState(intent=make_intent(), max_model_tokens=4_000),
        max_output_tokens=2_000,
    )

    assert result.decision.action is SupervisorAction.SEARCH
    assert result.decision.target_criterion_ids == ("c2",)
    assert result.decision.query == (
        "multimodal emotion recognition Neurocomputing"
    )


@pytest.mark.asyncio
async def test_supervisor_rejects_unknown_candidate_id() -> None:
    known_id = uuid4()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "action": "EXPAND",
                                    "target_criterion_ids": [],
                                    "query": None,
                                    "query_purpose": None,
                                    "seed_ids": [str(uuid4())],
                                    "candidate_ids": [],
                                    "reason": "expand a strong seed",
                                }
                            )
                        }
                    }
                ]
            },
        )

    supervisor = BoundedSupervisor(
        OpenAICompatibleSupervisorProvider(
            base_url="https://example.test/v1",
            api_key="secret",
            model="qwen3.7-max",
            transport=httpx.MockTransport(handler),
        )
    )

    result = await supervisor.decide(
        AgentSearchState(
            intent=make_intent(),
            candidate_ids=(known_id,),
            max_model_tokens=2_000,
        )
    )

    assert result.decision.action is SupervisorAction.SEARCH
    assert "SUPERVISOR_OUTPUT_INVALID" in result.decision.reason


@pytest.mark.asyncio
async def test_supervisor_falls_back_to_verify_unverified_candidates() -> None:
    candidate_id = uuid4()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429)

    supervisor = BoundedSupervisor(
        OpenAICompatibleSupervisorProvider(
            base_url="https://example.test/v1",
            api_key="secret",
            model="qwen3.7-max",
            transport=httpx.MockTransport(handler),
        )
    )

    result = await supervisor.decide(
        AgentSearchState(
            intent=make_intent(),
            candidate_ids=(candidate_id,),
            unverified_candidate_ids=(candidate_id,),
            max_model_tokens=2_000,
        )
    )

    assert result.decision.action is SupervisorAction.VERIFY
    assert result.decision.candidate_ids == (candidate_id,)
    assert "SUPERVISOR_RATE_LIMITED" in result.decision.reason


@pytest.mark.asyncio
async def test_supervisor_continues_after_provider_failure_without_joint_match() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    supervisor = BoundedSupervisor(
        OpenAICompatibleSupervisorProvider(
            base_url="https://example.test/v1",
            api_key="secret",
            model="deepseek-v4-flash",
            transport=httpx.MockTransport(handler),
        )
    )

    result = await supervisor.decide(
        AgentSearchState(
            intent=make_intent(),
            max_model_tokens=2_000,
        )
    )

    assert result.decision.action is SupervisorAction.SEARCH
    assert "SUPERVISOR_REQUEST_FAILED" in result.decision.reason


@pytest.mark.asyncio
async def test_supervisor_failure_without_criteria_reuses_unsearched_query() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    supervisor = BoundedSupervisor(
        OpenAICompatibleSupervisorProvider(
            base_url="https://example.test/v1",
            api_key="secret",
            model="deepseek-v4-flash",
            transport=httpx.MockTransport(handler),
        )
    )
    intent = make_intent().model_copy(
        update={
            "verification_criteria": (),
            "generated_queries": (
                make_intent().generated_queries[0],
                GeneratedQuery(
                    query_id="q1",
                    text="multimodal emotion recognition",
                    language=QueryLanguage.EN,
                    purpose=QueryPurpose.TOPIC,
                ),
            ),
        }
    )

    result = await supervisor.decide(
        AgentSearchState(
            intent=intent,
            searched_queries=(intent.original_query,),
            max_model_tokens=2_000,
        )
    )

    assert result.decision.action is SupervisorAction.SEARCH
    assert result.decision.query == "multimodal emotion recognition"
    assert result.decision.query_purpose is QueryPurpose.TOPIC


@pytest.mark.asyncio
async def test_supervisor_stops_without_calling_provider_when_budget_is_exhausted() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("provider should not be called")

    supervisor = BoundedSupervisor(
        OpenAICompatibleSupervisorProvider(
            base_url="https://example.test/v1",
            api_key="secret",
            model="qwen3.7-max",
            transport=httpx.MockTransport(handler),
        )
    )

    result = await supervisor.decide(
        AgentSearchState(
            intent=make_intent(),
            round_count=4,
            max_rounds=4,
            max_model_tokens=2_000,
        )
    )

    assert result.decision.action is SupervisorAction.STOP
    assert result.decision.reason == "safe stop: budget exhausted"


@pytest.mark.asyncio
async def test_supervisor_requires_boundary_review_before_stopping_on_joint_match() -> None:
    candidate_id = uuid4()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "action": "STOP",
                                    "reason": "joint match found",
                                }
                            )
                        }
                    }
                ]
            },
        )

    supervisor = BoundedSupervisor(
        OpenAICompatibleSupervisorProvider(
            base_url="https://example.test/v1",
            api_key="secret",
            model="qwen3.7-max",
            transport=httpx.MockTransport(handler),
        )
    )

    result = await supervisor.decide(
        AgentSearchState(
            intent=make_intent(),
            candidate_ids=(candidate_id,),
            joint_match_candidate_ids=(candidate_id,),
            max_model_tokens=2_000,
        )
    )

    assert result.decision.action is SupervisorAction.VERIFY
    assert result.decision.candidate_ids == (candidate_id,)


@pytest.mark.asyncio
async def test_supervisor_continues_search_when_model_stops_without_joint_match() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "action": "STOP",
                                    "reason": "no clear match found",
                                }
                            )
                        }
                    }
                ]
            },
        )

    supervisor = BoundedSupervisor(
        OpenAICompatibleSupervisorProvider(
            base_url="https://example.test/v1",
            api_key="secret",
            model="deepseek-v4-pro",
            transport=httpx.MockTransport(handler),
        )
    )

    result = await supervisor.decide(
        AgentSearchState(
            intent=make_intent(),
            coverage=(
                CriterionCoverage(
                    criterion_id="c0",
                    verdict=CriterionVerdict.SUPPORT,
                    supporting_candidate_count=2,
                ),
                CriterionCoverage(
                    criterion_id="c1",
                    verdict=CriterionVerdict.UNKNOWN,
                ),
                CriterionCoverage(
                    criterion_id="c2",
                    verdict=CriterionVerdict.UNKNOWN,
                ),
            ),
            max_model_tokens=2_000,
        )
    )

    assert result.decision.action is SupervisorAction.SEARCH
    assert result.decision.target_criterion_ids == ("c1", "c2")
    assert "no joint match" in result.decision.reason
