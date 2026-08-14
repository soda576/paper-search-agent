from pathlib import Path

import pytest

from paper_search.config import Settings


def _write_key_file(path: Path) -> None:
    path.write_text(
        "\n".join(
            (
                "Openalex apikey:",
                "openalex-file-secret",
                "semantic-scholar apikey",
                "semantic-file-secret",
                "NCBI_API_KEY=ncbi-file-secret",
                "NCBI_EMAIL=researcher@example.com",
                "deepseek",
                "selector-file-secret",
                "base_url (OpenAI) https://model.example/v1",
                "Serper Key:",
                "serper-file-secret",
            )
        ),
        encoding="utf-8",
    )


def test_runtime_settings_load_legacy_key_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key_file = tmp_path / "api-key.txt"
    _write_key_file(key_file)
    monkeypatch.setenv("PAPER_SEARCH_KEY_FILE", str(key_file))

    settings = Settings.for_runtime()

    assert settings.openalex_api_key == "openalex-file-secret"
    assert settings.semantic_scholar_api_key == "semantic-file-secret"
    assert settings.ncbi_api_key == "ncbi-file-secret"
    assert settings.ncbi_email == "researcher@example.com"
    assert settings.serper_api_key == "serper-file-secret"
    assert settings.selector_api_key == "selector-file-secret"
    assert settings.selector_base_url == "https://model.example/v1"
    assert settings.supervisor_model == "deepseek-v4-flash"
    assert settings.crawler_model == "deepseek-v4-flash"
    assert settings.selector_model == "deepseek-v4-flash"
    assert settings.selector_review_model == "deepseek-v4-flash"


def test_runtime_environment_overrides_key_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key_file = tmp_path / "api-key.txt"
    _write_key_file(key_file)
    monkeypatch.setenv("PAPER_SEARCH_KEY_FILE", str(key_file))
    monkeypatch.setenv("SELECTOR_MODEL", "explicit-model")

    settings = Settings.for_runtime()

    assert settings.selector_model == "explicit-model"


def test_runtime_settings_discover_key_file_from_parent_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key_file = tmp_path / "api-key.txt"
    _write_key_file(key_file)
    worktree = tmp_path / "project" / ".worktrees" / "feature"
    worktree.mkdir(parents=True)
    monkeypatch.delenv("PAPER_SEARCH_KEY_FILE", raising=False)
    monkeypatch.chdir(worktree)

    settings = Settings.for_runtime()

    assert settings.selector_api_key == "selector-file-secret"


def test_runtime_settings_reject_missing_explicit_key_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = tmp_path / "missing.txt"
    monkeypatch.setenv("PAPER_SEARCH_KEY_FILE", str(missing))

    with pytest.raises(FileNotFoundError, match="PAPER_SEARCH_KEY_FILE"):
        Settings.for_runtime()
