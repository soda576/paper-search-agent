from pathlib import Path

from paper_search.config import Settings
from paper_search.models import RuntimeConfigUpdate
from paper_search.runtime_config import RuntimeConfigStore


def test_runtime_config_writes_private_env_file_and_returns_only_status(
    tmp_path: Path,
    monkeypatch,
) -> None:
    path = tmp_path / "runtime.env"
    monkeypatch.setenv("PAPER_SEARCH_KEY_FILE", str(path))
    store = RuntimeConfigStore(path)

    status = store.update(
        RuntimeConfigUpdate(
            selector_base_url="https://api.deepseek.com",
            selector_api_key="deepseek-secret",
            selector_model="deepseek-v4-flash",
            openalex_api_key="openalex-secret",
        )
    )

    assert status.model_provider_configured is True
    assert status.openalex_configured is True
    assert status.restart_required is True
    assert "secret" not in status.model_dump_json()
    assert path.stat().st_mode & 0o777 == 0o600
    assert Settings.for_runtime().selector_api_key == "deepseek-secret"
    assert Settings.for_runtime().supervisor_model == "deepseek-v4-flash"


def test_runtime_config_blank_fields_preserve_existing_values(
    tmp_path: Path,
    monkeypatch,
) -> None:
    path = tmp_path / "runtime.env"
    path.write_text("OPENALEX_API_KEY=existing-secret\n", encoding="utf-8")
    monkeypatch.setenv("PAPER_SEARCH_KEY_FILE", str(path))
    store = RuntimeConfigStore(path)

    store.update(RuntimeConfigUpdate(openalex_api_key="", ncbi_api_key="ncbi-secret"))

    settings = Settings.for_runtime()
    assert settings.openalex_api_key == "existing-secret"
    assert settings.ncbi_api_key == "ncbi-secret"


def test_runtime_config_deepseek_key_alone_applies_safe_defaults(
    tmp_path: Path,
    monkeypatch,
) -> None:
    path = tmp_path / "runtime.env"
    monkeypatch.setenv("PAPER_SEARCH_KEY_FILE", str(path))

    RuntimeConfigStore(path).update(RuntimeConfigUpdate(selector_api_key="model-secret"))

    settings = Settings.for_runtime()
    assert settings.selector_base_url == "https://api.deepseek.com"
    assert settings.selector_model == "deepseek-v4-flash"
    assert settings.supervisor_model == "deepseek-v4-flash"


def test_metadata_update_preserves_distinct_role_models(
    tmp_path: Path,
    monkeypatch,
) -> None:
    path = tmp_path / "runtime.env"
    path.write_text(
        "\n".join(
            (
                "SELECTOR_MODEL=selector-model",
                "SUPERVISOR_MODEL=supervisor-model",
                "CRAWLER_MODEL=crawler-model",
                "SELECTOR_REVIEW_MODEL=review-model",
            )
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("PAPER_SEARCH_KEY_FILE", str(path))

    RuntimeConfigStore(path).update(RuntimeConfigUpdate(openalex_api_key="openalex-secret"))

    settings = Settings.for_runtime()
    assert settings.supervisor_model == "supervisor-model"
    assert settings.crawler_model == "crawler-model"
    assert settings.selector_review_model == "review-model"
