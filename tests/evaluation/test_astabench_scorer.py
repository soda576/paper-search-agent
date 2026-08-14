from types import ModuleType

import pytest

from paper_search.evaluation.astabench_scorer import (
    _replace_pinned_scorer_models,
    load_astabench_scorer_config,
)


def test_loads_terra_responses_scorer_with_low_reasoning_default() -> None:
    config = load_astabench_scorer_config(
        {"ASTA_SCORER_MODEL": "gpt-5.6-terra"}
    )

    assert config is not None
    assert config.model_name == "openai/gpt-5.6-terra"
    assert config.reasoning_effort == "low"
    assert config.responses_api is True
    assert config.timeout_seconds == 240


def test_rejects_invalid_scorer_reasoning_effort() -> None:
    with pytest.raises(ValueError, match="ASTA_SCORER_REASONING_EFFORT"):
        load_astabench_scorer_config(
            {
                "ASTA_SCORER_MODEL": "gpt-5.6-terra",
                "ASTA_SCORER_REASONING_EFFORT": "ultra",
            }
        )


def test_replaces_models_exposed_by_pinned_astabench() -> None:
    old_model = object()
    new_model = object()
    relevance = ModuleType("relevance")
    relevance.grader_model = old_model
    paper_finder_utils = ModuleType("paper_finder_utils")
    paper_finder_utils.parse_result_model = old_model

    _replace_pinned_scorer_models(
        relevance,
        paper_finder_utils,
        new_model,
    )

    assert relevance.grader_model is new_model
    assert paper_finder_utils.parse_result_model is new_model


def test_rejects_invalid_scorer_timeout() -> None:
    with pytest.raises(ValueError, match="ASTA_SCORER_TIMEOUT_SECONDS"):
        load_astabench_scorer_config(
            {
                "ASTA_SCORER_MODEL": "gpt-5.6-terra",
                "ASTA_SCORER_TIMEOUT_SECONDS": "0",
            }
        )
