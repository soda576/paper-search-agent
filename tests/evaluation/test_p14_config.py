from paper_search.config import Settings
from paper_search.evaluation.p14_config import (
    P14_FLASH_MODEL,
    P14JudgeConfiguration,
    p14_flash_settings,
)
from paper_search.verification.provider import SELECTOR_RESPONSE_SCHEMA_V2


def test_p14_configuration_is_all_flash_and_fingerprinted() -> None:
    configuration = P14JudgeConfiguration.frozen()

    assert {
        configuration.selector_model,
        configuration.supervisor_model,
        configuration.crawler_model,
        configuration.selector_review_model,
    } == {P14_FLASH_MODEL}
    assert len(configuration.prompt_sha256) == 64
    assert len(configuration.fingerprint) == 64
    assert configuration.selector_request_timeout_seconds == 240.0
    assert configuration.max_elapsed_ms == 600_000
    assert configuration.schema_version == "p14-e4-judge-v2"
    assert configuration.selector_response_schema_version == SELECTOR_RESPONSE_SCHEMA_V2
    assert configuration.selector_batch_size == 5
    assert configuration.selector_max_batches == 4
    assert configuration.selector_max_batch_output_tokens == 4_000
    assert configuration.selector_max_attempts_per_batch == 2


def test_p14_configuration_fingerprint_changes_with_output_policy() -> None:
    configuration = P14JudgeConfiguration.frozen()

    assert configuration.fingerprint != configuration.model_copy(
        update={"confidence_threshold": 0.5}
    ).fingerprint


def test_p14_flash_settings_override_role_models_only() -> None:
    settings = Settings(
        selector_model="other-selector",
        supervisor_model="other-supervisor",
        crawler_model="other-crawler",
        selector_review_model="other-reviewer",
        selector_base_url="https://model.example/v1",
    )

    frozen = p14_flash_settings(settings)

    assert frozen.selector_base_url == settings.selector_base_url
    assert {
        frozen.selector_model,
        frozen.supervisor_model,
        frozen.crawler_model,
        frozen.selector_review_model,
    } == {P14_FLASH_MODEL}
