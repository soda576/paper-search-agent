import os
from collections.abc import Mapping
from dataclasses import dataclass
from types import ModuleType

_REASONING_EFFORTS = {"low", "medium", "high"}
_BOOLEAN_VALUES = {"false": False, "true": True}


@dataclass(frozen=True)
class AstaScorerConfig:
    model_name: str
    reasoning_effort: str
    responses_api: bool
    timeout_seconds: int


def load_astabench_scorer_config(
    environ: Mapping[str, str] | None = None,
) -> AstaScorerConfig | None:
    values = os.environ if environ is None else environ
    raw_model_name = values.get("ASTA_SCORER_MODEL", "").strip()
    if not raw_model_name:
        return None
    model_name = (
        raw_model_name
        if "/" in raw_model_name
        else f"openai/{raw_model_name}"
    )
    if not model_name.startswith("openai/"):
        raise ValueError("ASTA_SCORER_MODEL must use the openai provider")

    reasoning_effort = values.get(
        "ASTA_SCORER_REASONING_EFFORT",
        "low",
    ).strip()
    if reasoning_effort not in _REASONING_EFFORTS:
        raise ValueError(
            "ASTA_SCORER_REASONING_EFFORT must be one of "
            f"{sorted(_REASONING_EFFORTS)}"
        )

    raw_responses_api = values.get(
        "ASTA_SCORER_RESPONSES_API",
        "true",
    ).strip().lower()
    if raw_responses_api not in _BOOLEAN_VALUES:
        raise ValueError("ASTA_SCORER_RESPONSES_API must be true or false")

    raw_timeout_seconds = values.get(
        "ASTA_SCORER_TIMEOUT_SECONDS",
        "240",
    ).strip()
    try:
        timeout_seconds = int(raw_timeout_seconds)
    except ValueError as error:
        raise ValueError(
            "ASTA_SCORER_TIMEOUT_SECONDS must be a positive integer"
        ) from error
    if timeout_seconds <= 0:
        raise ValueError(
            "ASTA_SCORER_TIMEOUT_SECONDS must be a positive integer"
        )

    return AstaScorerConfig(
        model_name=model_name,
        reasoning_effort=reasoning_effort,
        responses_api=_BOOLEAN_VALUES[raw_responses_api],
        timeout_seconds=timeout_seconds,
    )


def configure_astabench_scorer() -> AstaScorerConfig | None:
    config = load_astabench_scorer_config()
    if config is None:
        return None

    from astabench.evals.paper_finder import paper_finder_utils, relevance
    from inspect_ai.model import GenerateConfig, get_model

    model = get_model(
        config.model_name,
        config=GenerateConfig(
            reasoning_effort=config.reasoning_effort,
            timeout=config.timeout_seconds,
        ),
        responses_api=config.responses_api,
    )
    _replace_pinned_scorer_models(
        relevance,
        paper_finder_utils,
        model,
    )
    return config


def _replace_pinned_scorer_models(
    relevance_module: ModuleType,
    paper_finder_utils_module: ModuleType,
    model: object,
) -> None:
    if not hasattr(relevance_module, "grader_model"):
        raise RuntimeError(
            "The pinned AstaBench scorer no longer exposes grader_model"
        )
    relevance_module.grader_model = model
    if hasattr(paper_finder_utils_module, "parse_result_model"):
        paper_finder_utils_module.parse_result_model = model
