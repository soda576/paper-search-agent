from importlib.metadata import version

import httpx
import pytest

from paper_search.config import Settings


def test_zero_configuration_settings_are_offline_safe() -> None:
    settings = Settings()

    assert settings.crossref_url == "https://api.crossref.org/works"
    assert settings.openalex_url == "https://api.openalex.org/works"
    assert settings.source_candidate_limit == 50
    assert settings.top_k == 10
    assert settings.data_dir.name == "data"
    assert settings.user_agent == "IntelligentPaperSearch/0.1"
    assert not hasattr(settings, "max_pdf_bytes")
    assert not hasattr(settings, "max_pdf_pages")
    assert version("intelligent-paper-search") == "0.1.0"


@pytest.mark.asyncio
async def test_httpx_constructs_and_closes_with_a_socks_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socksio

    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:7897")

    async with httpx.AsyncClient() as client:
        assert client.is_closed is False

    assert client.is_closed is True
    assert socksio is not None
