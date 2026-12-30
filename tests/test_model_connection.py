import json

import httpx
import pytest

from paper_search.model_connection import test_model_connection as run_probe


def _capture_transport(captured: dict, status_code: int = 200):
    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = request.read()
        captured["auth"] = request.headers.get("Authorization")
        return httpx.Response(status_code, json={"choices": []})

    return httpx.MockTransport(handler)


@pytest.mark.asyncio
async def test_probe_request_omits_max_tokens_for_new_openai_models() -> None:
    captured: dict = {}
    result = await run_probe(
        "https://api.openai.com/v1",
        "gpt-5.2",
        "probe-secret",
        transport=_capture_transport(captured),
    )

    assert result.ok is True
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    body = captured["body"].decode()
    assert "max_tokens" not in body
    assert "max_completion_tokens" not in body
    assert '"model"' in body


@pytest.mark.asyncio
async def test_probe_never_echoes_the_api_key() -> None:
    captured: dict = {}
    result = await run_probe(
        "https://model.example/v1",
        "m",
        "silent-key",
        transport=_capture_transport(captured, status_code=401),
    )

    assert result.ok is False
    assert result.error_code == "INVALID_API_KEY"
    assert result.detail is not None and "silent-key" not in result.detail
    assert "silent-key" not in json.dumps(result.__dict__)
    assert captured["auth"] == "Bearer silent-key"


@pytest.mark.asyncio
async def test_probe_without_key_omits_auth_header() -> None:
    captured: dict = {}
    result = await run_probe(
        "http://127.0.0.1:11434/v1",
        "qwen3:14b",
        None,
        transport=_capture_transport(captured),
    )

    assert result.ok is True
    assert captured["auth"] is None


@pytest.mark.asyncio
async def test_probe_distinguishes_requested_and_returned_model() -> None:
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"model": "deepseek-flash"}))
    result = await run_probe("https://api.deepseek.com", "deepseek-v4-flash", None, transport=transport)
    assert result.ok and result.model == "deepseek-v4-flash"
    assert result.returned_model == "deepseek-flash"
    wrong = await run_probe("https://model.example/v1", "other", None, transport=transport)
    assert not wrong.ok and wrong.error_code == "MODEL_MISMATCH"
    assert wrong.returned_model == "deepseek-flash"


@pytest.mark.asyncio
async def test_probe_rejects_html_and_does_not_show_provider_echoed_key() -> None:
    bad = httpx.MockTransport(lambda req: httpx.Response(200, text="<html>Login</html>"))
    assert not (await run_probe("https://model.example", "m", None, transport=bad)).ok
    echo = httpx.MockTransport(
        lambda req: httpx.Response(401, json={"error": {"message": "Invalid my-test-key"}})
    )
    result = await run_probe("https://model.example", "m", "my-test-key", transport=echo)
    assert "my-test-key" not in str(result)
