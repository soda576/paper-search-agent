"""One-shot connectivity probe for OpenAI-compatible chat endpoints."""

import time
from dataclasses import dataclass

import httpx

from paper_search.providers import response_model_matches

_ERROR_DETAILS: dict[int, str] = {
    401: "API Key 无效或没有访问权限",
    403: "API Key 无效或没有访问权限",
    404: "模型名称或接口地址不存在",
    422: "服务端拒绝了请求参数",
    429: "请求过于频繁或账户额度不足",
}


@dataclass(frozen=True)
class ModelConnectionResult:
    ok: bool
    latency_ms: int | None = None
    model: str | None = None
    returned_model: str | None = None
    error_code: str | None = None
    detail: str | None = None


def _provider_detail(response: httpx.Response) -> str | None:
    try:
        payload = response.json()
    except ValueError:
        return None
    message = None
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            message = error.get("message")
        message = message or payload.get("message")
    if isinstance(message, str) and message.strip():
        return message.strip()[:200]
    return None


async def test_model_connection(
    base_url: str,
    model: str,
    api_key: str | None,
    *,
    timeout_seconds: float = 12.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ModelConnectionResult:
    """Send a minimal chat completion so users can verify keys before saving.

    The API key is only used for the outgoing request; it is never logged or
    echoed back in the returned result.
    """
    endpoint = base_url.strip().rstrip("/") + "/chat/completions"
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "ping"}],
        "stream": False,
    }
    started = time.perf_counter()
    try:
        async with httpx.AsyncClient(
            timeout=timeout_seconds,
            transport=transport,
            follow_redirects=False,
        ) as client:
            response = await client.post(endpoint, json=payload, headers=headers)
    except httpx.TimeoutException:
        return ModelConnectionResult(
            ok=False,
            model=model,
            error_code="TIMEOUT",
            detail=f"服务在 {timeout_seconds:.0f} 秒内没有响应",
        )
    except (httpx.HTTPError, httpx.InvalidURL):
        return ModelConnectionResult(
            ok=False,
            model=model,
            error_code="UNREACHABLE",
            detail="无法连接到服务端，请检查接口地址。",
        )
    latency_ms = int((time.perf_counter() - started) * 1000)
    if response.status_code == 200:
        try:
            data = response.json()
        except ValueError:
            data = None
        if not isinstance(data, dict) or "error" in data:
            return ModelConnectionResult(ok=False, latency_ms=latency_ms, model=model,
                                         error_code="INVALID_RESPONSE", detail="未收到有效的对话接口响应")
        actual = data.get("model")
        if not isinstance(actual, str) or not actual or (api_key and api_key in actual):
            actual = None
        if actual and not response_model_matches(model, actual, base_url):
            return ModelConnectionResult(ok=False, latency_ms=latency_ms, model=model,
                                         returned_model=actual[:120], error_code="MODEL_MISMATCH",
                                         detail="返回的模型与填写的名称不一致")
        return ModelConnectionResult(ok=True, latency_ms=latency_ms, model=model, returned_model=actual)
    detail = _provider_detail(response)
    if detail and api_key:
        detail = detail.replace(api_key, "•••")
    return ModelConnectionResult(
        ok=False,
        latency_ms=latency_ms,
        model=model,
        error_code=(
            "INVALID_API_KEY"
            if response.status_code in (401, 403)
            else "MODEL_OR_ENDPOINT_NOT_FOUND"
            if response.status_code == 404
            else "RATE_LIMITED"
            if response.status_code == 429
            else f"HTTP_{response.status_code}"
        ),
        detail=detail
        or _ERROR_DETAILS.get(response.status_code)
        or "服务端返回了无法处理的响应",
    )
