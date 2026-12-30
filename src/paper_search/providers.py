"""Shared presets for OpenAI-compatible model providers used by the settings API."""

from dataclasses import dataclass
from urllib.parse import urlsplit


@dataclass(frozen=True)
class ModelProviderPreset:
    id: str
    label: str
    description: str
    base_url: str
    models: tuple[str, ...]
    glyph: str
    color: str
    requires_api_key: bool = True
    local: bool = False


MODEL_PROVIDERS: tuple[ModelProviderPreset, ...] = (
    ModelProviderPreset(
        id="deepseek",
        label="DeepSeek",
        description="官方 · V3 / R1 系列",
        base_url="https://api.deepseek.com",
        models=("deepseek-v4-flash", "deepseek-chat", "deepseek-reasoner"),
        glyph="深",
        color="#4D6BFE",
    ),
    ModelProviderPreset(
        id="zhipu",
        label="智谱 GLM",
        description="GLM 系列 · 国内直连",
        base_url="https://open.bigmodel.cn/api/paas/v4",
        models=("glm-4.7", "glm-4.7-air", "glm-4.6"),
        glyph="Z",
        color="#3859FF",
    ),
    ModelProviderPreset(
        id="openai",
        label="OpenAI",
        description="GPT 系列 · 需国际网络",
        base_url="https://api.openai.com/v1",
        models=("gpt-5.2", "gpt-5-mini", "gpt-4.1"),
        glyph="O",
        color="#10A37F",
    ),
    ModelProviderPreset(
        id="kimi",
        label="Kimi",
        description="月之暗面 · 长文本",
        base_url="https://api.moonshot.cn/v1",
        models=("kimi-k2-0905-preview", "moonshot-v1-128k"),
        glyph="K",
        color="#1B1B1F",
    ),
    ModelProviderPreset(
        id="qwen",
        label="通义千问",
        description="Qwen 系列 · 阿里云百炼",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        models=("qwen-max", "qwen-plus", "qwen3-235b-a22b"),
        glyph="通",
        color="#615CED",
    ),
    ModelProviderPreset(
        id="siliconflow",
        label="硅基流动",
        description="聚合平台 · 一个 Key 多模型",
        base_url="https://api.siliconflow.cn/v1",
        models=("Qwen/Qwen3-235B-A22B", "deepseek-ai/DeepSeek-V3.2", "Zhipu/GLM-4.6"),
        glyph="硅",
        color="#FF6A3D",
    ),
    ModelProviderPreset(
        id="ollama",
        label="Ollama",
        description="本机推理 · 零费用 · 数据不出机",
        base_url="http://127.0.0.1:11434/v1",
        models=(),
        glyph="◈",
        color="#2A2F36",
        requires_api_key=False,
        local=True,
    ),
    ModelProviderPreset(
        id="custom",
        label="自定义接口",
        description="vLLM / LM Studio / 中转站",
        base_url="",
        models=(),
        glyph="＋",
        color="#8A94A6",
    ),
)

_PROVIDERS_BY_ID = {preset.id: preset for preset in MODEL_PROVIDERS}


def find_provider(provider_id: str | None) -> ModelProviderPreset | None:
    if not provider_id:
        return None
    return _PROVIDERS_BY_ID.get(provider_id.strip().lower())


def detect_provider_id(base_url: str | None) -> str | None:
    """Best-effort provider detection from a configured base URL."""
    if not base_url:
        return None
    normalized = base_url.strip().rstrip("/").lower()
    for preset in MODEL_PROVIDERS:
        if preset.base_url and normalized == preset.base_url.rstrip("/").lower():
            return preset.id
    return None


def response_model_matches(requested: str, actual: object, base_url: str) -> bool:
    """Match the exact ID or DeepSeek's documented legacy Flash alias only."""
    return actual == requested or (
        requested == "deepseek-v4-flash"
        and actual == "deepseek-flash"
        and urlsplit(base_url).hostname == "api.deepseek.com"
    )
