import asyncio
import json

import httpx
import pytest

from paper_search.planning.models import (
    CriterionKind,
    GeneratedQuery,
    ParsedSearchIntent,
    QueryLanguage,
    QueryPurpose,
    VerificationCriterion,
)
from paper_search.verification.model_selector import BoundedModelSelector, SelectorLimits
from paper_search.verification.models import (
    CriterionJudgement,
    CriterionVerdict,
    RelevanceBand,
    VerificationResult,
)
from paper_search.verification.provider import (
    SELECTOR_RESPONSE_SCHEMA_V2,
    OpenAICompatibleSelectorProvider,
    SelectorBatchResult,
    SelectorProviderError,
)
from tests.ranking.test_pre_ranker import candidate


def intent() -> ParsedSearchIntent:
    query = "find graph attention methods"
    return ParsedSearchIntent(
        original_query=query,
        generated_queries=(
            GeneratedQuery(
                query_id="q0",
                text=query,
                language=QueryLanguage.EN,
                purpose=QueryPurpose.PRIMARY,
            ),
        ),
    )


def model_result(candidate_id, *, score: float = 0.9) -> VerificationResult:
    return VerificationResult(
        candidate_id=candidate_id,
        band=RelevanceBand.HIGH,
        score=score,
        reasons=("The abstract directly addresses the query",),
    )


@pytest.mark.asyncio
async def test_selector_enforces_wall_clock_timeout() -> None:
    async def handler(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.05)
        return httpx.Response(200, json={"choices": []})

    provider = OpenAICompatibleSelectorProvider(
        base_url="https://selector.example",
        api_key="secret",
        model="selector",
        timeout_seconds=0.01,
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(SelectorProviderError) as raised:
        await provider.select(intent(), [candidate()], max_output_tokens=100)

    assert raised.value.code == "SELECTOR_TIMEOUT"
    assert raised.value.elapsed_ms >= 1


def test_selector_extracts_condition_relevant_abstract_sentences() -> None:
    paper = candidate(
        abstract=(
            "We introduce a generic architecture. "
            "The method performs multimodal emotion recognition on MELD. "
            "Experiments use audio visual and text modalities."
        )
    )
    constrained = intent().model_copy(
        update={
            "verification_criteria": (
                VerificationCriterion(
                    criterion_id="c0",
                    kind=CriterionKind.DATASET,
                    value="MELD",
                ),
            ),
        }
    )
    provider = OpenAICompatibleSelectorProvider(
        base_url="https://model.example/v1",
        api_key="model-secret",
        model="open-model",
    )

    payload = provider._selector_input(constrained, [paper])

    assert payload["candidates"][0]["evidence_snippets"] == (
        "The method performs multimodal emotion recognition on MELD.",
    )


@pytest.mark.asyncio
async def test_openai_compatible_provider_parses_structured_results_and_usage() -> None:
    paper = candidate()

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer model-secret"
        payload = json.loads(request.content)
        assert payload["model"] == "open-model"
        assert payload["enable_thinking"] is False
        assert payload["response_format"] == {"type": "json_object"}
        assert "Evaluate every supplied criterion independently" in payload["messages"][0]["content"]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "```json\n"
                            + json.dumps(
                                {
                                    "results": [
                                        {
                                            **model_result(paper.id).model_dump(mode="json"),
                                            "reasons": "Directly relevant",
                                            "judgements": [
                                                {
                                                    "criterion_id": "c1",
                                                    "kind": "topic",
                                                    "value": "graph attention",
                                                    "verdict": "not-supported",
                                                    "reason": "No evidence",
                                                    "evidence_level": "abstract",
                                                }
                                            ],
                                        }
                                    ]
                                }
                            )
                            + "\n```"
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30},
            },
            )

    provider = OpenAICompatibleSelectorProvider(
        base_url="https://model.example/v1",
        api_key="model-secret",
        model="open-model",
        transport=httpx.MockTransport(handler),
    )

    result = await provider.select(intent(), [paper], max_output_tokens=500)

    assert result.results[0].candidate_id == paper.id
    assert result.results[0].reasons == ("Directly relevant",)
    assert result.results[0].judgements == ()
    assert result.prompt_tokens == 120
    assert result.completion_tokens == 30
    assert result.total_tokens == 150
    assert "model-secret" not in repr(provider)


@pytest.mark.asyncio
async def test_provider_reconstructs_compact_judgements_from_canonical_criteria() -> None:
    paper = candidate()
    constrained = intent().model_copy(
        update={
            "verification_criteria": (
                VerificationCriterion(
                    criterion_id="c0",
                    kind=CriterionKind.TOPIC,
                    value="graph attention",
                ),
            ),
        }
    )
    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        prompt = payload["messages"][0]["content"]
        assert "Do not repeat criterion kind or value" in prompt
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "results": [
                                        {
                                            "candidate_id": str(paper.id),
                                            "band": "HIGH",
                                            "score": 0.9,
                                            "judgements": [
                                                {
                                                    "criterion_id": "c0",
                                                    "verdict": "SUPPORT",
                                                    "reason": "Direct abstract evidence",
                                                    "evidence_level": "ABSTRACT",
                                                }
                                            ],
                                            "reasons": ["Directly relevant"],
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ],
                "model": "deepseek-v4-flash",
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    provider = OpenAICompatibleSelectorProvider(
        base_url="https://model.example/v1",
        api_key="model-secret",
        model="deepseek-v4-flash",
        transport=httpx.MockTransport(handler),
    )

    result = await provider.select(constrained, [paper], max_output_tokens=500)

    judgement = result.results[0].judgements[0]
    assert judgement.criterion_id == "c0"
    assert judgement.kind is CriterionKind.TOPIC
    assert judgement.value == "graph attention"


@pytest.mark.asyncio
async def test_provider_v2_uses_compact_schema_without_duplicated_snippets() -> None:
    paper = candidate(abstract="A short abstract about graph attention.")
    constrained = intent().model_copy(
        update={
            "verification_criteria": (
                VerificationCriterion(
                    criterion_id="c0",
                    kind=CriterionKind.TOPIC,
                    value="graph attention",
                ),
            ),
        }
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["enable_thinking"] is False
        assert "Do not emit reasons" in payload["messages"][0]["content"]
        assert "evidence_snippets" not in payload["messages"][1]["content"]
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"results": [{
                    "candidate_id": str(paper.id), "band": "HIGH", "score": 0.9,
                    "judgements": [{
                        "criterion_id": "c0",
                        "verdict": "SUPPORT",
                        "evidence_level": "ABSTRACT",
                    }],
                }]})}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 9},
            },
        )

    provider = OpenAICompatibleSelectorProvider(
        base_url="https://model.example/v1", api_key="model-secret", model="open-model",
        response_schema_version=SELECTOR_RESPONSE_SCHEMA_V2,
        transport=httpx.MockTransport(handler),
    )
    result = await provider.select(constrained, [paper], max_output_tokens=4_000)

    assert result.results[0].reasons == ("compact v2 selector result",)
    assert result.results[0].judgements[0].reason == "compact v2 support from abstract"


@pytest.mark.asyncio
async def test_provider_rejects_non_json_output_without_exposing_response() -> None:
    async def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "not-json"}}],
                "usage": {"prompt_tokens": 80, "completion_tokens": 20},
            },
        )

    provider = OpenAICompatibleSelectorProvider(
        base_url="https://model.example/v1",
        api_key="model-secret",
        model="open-model",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(SelectorProviderError, match="SELECTOR_OUTPUT_INVALID") as error:
        await provider.select(intent(), [candidate()], max_output_tokens=500)

    assert "not-json" not in str(error.value)
    assert "model-secret" not in str(error.value)
    assert error.value.prompt_tokens == 80
    assert error.value.completion_tokens == 20


@pytest.mark.asyncio
async def test_provider_distinguishes_length_truncation_from_invalid_json() -> None:
    async def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": "{\"results\":["},
                    }
                ],
                "usage": {"prompt_tokens": 900, "completion_tokens": 1600},
            },
        )

    provider = OpenAICompatibleSelectorProvider(
        base_url="https://model.example/v1",
        api_key="model-secret",
        model="open-model",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(SelectorProviderError, match="SELECTOR_OUTPUT_TRUNCATED") as error:
        await provider.select(intent(), [candidate()], max_output_tokens=1600)

    assert error.value.prompt_tokens == 900
    assert error.value.completion_tokens == 1600


@pytest.mark.parametrize(
    ("status_code", "provider_code", "expected"),
    [
        (403, "AllocationQuota.FreeTierOnly", "SELECTOR_FREE_QUOTA_EXHAUSTED"),
        (403, "Arrearage", "SELECTOR_BILLING_UNAVAILABLE"),
        (429, "Throttling.RateQuota", "SELECTOR_RATE_LIMITED"),
        (429, "Throttling.AllocationQuota", "SELECTOR_TOKEN_RATE_LIMITED"),
        (401, None, "SELECTOR_AUTH_FAILED"),
    ],
)
@pytest.mark.asyncio
async def test_provider_classifies_http_errors_without_exposing_response(
    status_code: int,
    provider_code: str | None,
    expected: str,
) -> None:
    async def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            json={
                "code": provider_code,
                "message": "sensitive provider detail model-secret",
            },
        )

    provider = OpenAICompatibleSelectorProvider(
        base_url="https://model.example/v1",
        api_key="model-secret",
        model="open-model",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(SelectorProviderError, match=expected) as error:
        await provider.select(intent(), [candidate()], max_output_tokens=500)

    assert error.value.code == expected
    assert "sensitive provider detail" not in str(error.value)
    assert "model-secret" not in str(error.value)


class RecordingProvider:
    name = "recording"
    model = "fixture-model"

    def __init__(self) -> None:
        self.batches: list[list] = []

    async def select(self, _, candidates, *, max_output_tokens: int) -> SelectorBatchResult:
        self.batches.append(list(candidates))
        return SelectorBatchResult(
            results=tuple(model_result(item.id) for item in candidates),
            prompt_tokens=100,
            completion_tokens=min(100, max_output_tokens),
            elapsed_ms=5,
        )


class FlakyRequestProvider(RecordingProvider):
    def __init__(self) -> None:
        super().__init__()
        self.attempts = 0

    async def select(self, query, candidates, *, max_output_tokens: int):
        self.attempts += 1
        if self.attempts == 1:
            raise SelectorProviderError("SELECTOR_REQUEST_FAILED")
        return await super().select(
            query,
            candidates,
            max_output_tokens=max_output_tokens,
        )


@pytest.mark.asyncio
async def test_selector_retries_a_transient_request_failure() -> None:
    provider = FlakyRequestProvider()
    selector = BoundedModelSelector(provider)

    outcome = await selector.select(intent(), [candidate()])

    assert provider.attempts == 2
    assert outcome.trace.fallback_count == 0


@pytest.mark.asyncio
async def test_selector_caps_model_work_at_eight_candidates_and_two_batches() -> None:
    papers = [
        candidate(candidate_id=f"00000000-0000-0000-0000-{index:012d}")
        for index in range(1, 26)
    ]
    provider = RecordingProvider()
    selector = BoundedModelSelector(provider, limits=SelectorLimits())

    outcome = await selector.select(intent(), papers)

    assert [len(batch) for batch in provider.batches] == [4, 4]
    assert len(outcome.results) == 8
    assert outcome.trace.candidate_count == 8
    assert outcome.trace.batch_count == 2
    assert outcome.trace.total_tokens == 400
    assert outcome.trace.fallback_count == 0


class BatchTwoTransientProvider(RecordingProvider):
    def __init__(self) -> None:
        super().__init__()
        self.failed_batch_two = False

    async def select(self, query, candidates, *, max_output_tokens: int):
        self.batches.append(list(candidates))
        if candidates[0].id.int == 6 and not self.failed_batch_two:
            self.failed_batch_two = True
            raise SelectorProviderError("SELECTOR_OUTPUT_TRUNCATED")
        return SelectorBatchResult(
            results=tuple(model_result(item.id) for item in candidates),
            prompt_tokens=100,
            completion_tokens=100,
            elapsed_ms=5,
        )


@pytest.mark.asyncio
async def test_selector_retries_only_the_failed_v2_batch() -> None:
    papers = [
        candidate(candidate_id=f"00000000-0000-0000-0000-{index:012d}")
        for index in range(1, 21)
    ]
    provider = BatchTwoTransientProvider()
    selector = BoundedModelSelector(
        provider,
        limits=SelectorLimits(
            max_candidates=20,
            batch_size=5,
            max_batches=4,
            max_batch_output_tokens=4_000,
            max_attempts_per_batch=2,
            max_total_tokens=120_000,
        ),
    )

    outcome = await selector.select(intent(), papers)

    assert len(provider.batches) == 5
    assert provider.batches[1] == provider.batches[2]
    assert provider.batches.count(provider.batches[0]) == 1
    assert outcome.trace.fallback_count == 0
    assert len(outcome.results) == 20


@pytest.mark.asyncio
async def test_selector_cannot_override_hard_venue_contradiction() -> None:
    constrained = intent().model_copy(
        update={
            "venues": ("Neurocomputing",),
            "verification_criteria": (
                VerificationCriterion(
                    criterion_id="c0",
                    kind=CriterionKind.VENUE,
                    value="Neurocomputing",
                ),
            ),
        }
    )
    selector = BoundedModelSelector(RecordingProvider())

    outcome = await selector.select(
        constrained,
        [candidate(venue="Pattern Recognition")],
    )

    result = next(iter(outcome.results.values()))
    assert result.band is RelevanceBand.EXCLUDED
    assert outcome.trace.fallback_reasons == (
        "SELECTOR_CANDIDATE_VALIDATION_FAILED",
    )


@pytest.mark.asyncio
async def test_selector_skips_batches_that_cannot_fit_the_token_budget() -> None:
    papers = [
        candidate(
            candidate_id=f"00000000-0000-0000-0000-{index:012d}",
            abstract="evidence " * 300,
        )
        for index in range(1, 21)
    ]
    provider = RecordingProvider()
    selector = BoundedModelSelector(provider, limits=SelectorLimits(max_total_tokens=100))

    outcome = await selector.select(intent(), papers)

    assert provider.batches == []
    assert outcome.trace.total_tokens == 0
    assert outcome.trace.fallback_count == 8
    assert outcome.trace.fallback_reasons == ("MODEL_TOKEN_BUDGET",)


class OverBudgetProvider(RecordingProvider):
    async def select(self, query, candidates, *, max_output_tokens: int) -> SelectorBatchResult:
        result = await super().select(query, candidates, max_output_tokens=max_output_tokens)
        return result.model_copy(
            update={"prompt_tokens": 4800, "completion_tokens": 1300}
        )


@pytest.mark.asyncio
async def test_actual_token_overrun_falls_back_and_is_visible_in_trace() -> None:
    papers = [candidate()]
    selector = BoundedModelSelector(
        OverBudgetProvider(),
        limits=SelectorLimits(max_total_tokens=6_000),
    )

    outcome = await selector.select(intent(), papers)

    assert outcome.trace.total_tokens == 6100
    assert outcome.trace.fallback_count == 1
    assert outcome.trace.fallback_reasons == ("MODEL_TOKEN_BUDGET_EXCEEDED",)


class UnknownIdProvider(RecordingProvider):
    async def select(self, query, candidates, *, max_output_tokens: int) -> SelectorBatchResult:
        result = await super().select(query, candidates, max_output_tokens=max_output_tokens)
        unknown = model_result("00000000-0000-0000-0000-999999999999")
        return result.model_copy(update={"results": (unknown, *result.results[1:])})


@pytest.mark.asyncio
async def test_unknown_model_candidate_id_falls_back_for_the_batch() -> None:
    papers = [candidate(), candidate(candidate_id="00000000-0000-0000-0000-000000000002")]
    selector = BoundedModelSelector(UnknownIdProvider())

    outcome = await selector.select(intent(), papers)

    assert outcome.trace.status == "partial_fallback"
    assert outcome.trace.fallback_count == 2
    assert outcome.trace.fallback_reasons == ("SELECTOR_VALIDATION_FAILED",)
    assert set(outcome.results) == {paper.id for paper in papers}
    assert outcome.trace.total_tokens == 400


class FlakyCandidateIdProvider(RecordingProvider):
    def __init__(self) -> None:
        super().__init__()
        self.attempts = 0

    async def select(self, query, candidates, *, max_output_tokens: int):
        self.attempts += 1
        response = await super().select(
            query,
            candidates,
            max_output_tokens=max_output_tokens,
        )
        if self.attempts == 1:
            unknown = model_result(
                "00000000-0000-0000-0000-999999999999"
            )
            return response.model_copy(update={"results": (unknown,)})
        return response


@pytest.mark.asyncio
async def test_selector_retries_a_batch_with_invalid_candidate_ids() -> None:
    provider = FlakyCandidateIdProvider()
    selector = BoundedModelSelector(provider)

    outcome = await selector.select(intent(), [candidate()])

    assert provider.attempts == 2
    assert outcome.trace.fallback_count == 0


class ExcludingProvider(RecordingProvider):
    async def select(self, query, candidates, *, max_output_tokens: int) -> SelectorBatchResult:
        result = await super().select(query, candidates, max_output_tokens=max_output_tokens)
        excluded = result.results[0].model_copy(
            update={"band": RelevanceBand.EXCLUDED, "score": 0.0}
        )
        return result.model_copy(update={"results": (excluded, *result.results[1:])})


@pytest.mark.asyncio
async def test_model_exclusion_is_preserved_for_final_select_drop() -> None:
    paper = candidate()
    selector = BoundedModelSelector(ExcludingProvider())

    outcome = await selector.select(intent(), [paper])

    assert outcome.results[paper.id].band is RelevanceBand.EXCLUDED
    assert outcome.trace.fallback_count == 0


class UnsupportedAbstractProvider(RecordingProvider):
    async def select(self, query, candidates, *, max_output_tokens: int) -> SelectorBatchResult:
        result = await super().select(query, candidates, max_output_tokens=max_output_tokens)
        invalid = result.results[0].model_copy(
            update={
                "judgements": (
                    CriterionJudgement(
                        criterion_id="query",
                        kind="METHOD",
                        value="graph attention",
                        verdict=CriterionVerdict.SUPPORT,
                        reason="The abstract supports it",
                        evidence_level="ABSTRACT",
                    ),
                )
            }
        )
        return result.model_copy(update={"results": (invalid, *result.results[1:])})


@pytest.mark.asyncio
async def test_missing_abstract_cannot_receive_model_abstract_support() -> None:
    paper = candidate(abstract=None)
    selector = BoundedModelSelector(UnsupportedAbstractProvider())

    outcome = await selector.select(intent(), [paper])

    assert outcome.trace.fallback_count == 1
    assert outcome.trace.fallback_reasons == (
        "SELECTOR_CANDIDATE_VALIDATION_FAILED",
    )
    assert all(
        judgement.verdict is not CriterionVerdict.SUPPORT
        for judgement in outcome.results[paper.id].judgements
    )


@pytest.mark.asyncio
async def test_invalid_candidate_does_not_discard_valid_candidate_in_same_batch() -> None:
    missing = candidate(abstract=None)
    valid = candidate(candidate_id="00000000-0000-0000-0000-000000000002")
    selector = BoundedModelSelector(UnsupportedAbstractProvider())

    outcome = await selector.select(intent(), [missing, valid])

    assert outcome.trace.fallback_count == 1
    assert outcome.results[valid.id].score == 0.9
    assert outcome.results[missing.id].score != 0.9
