export interface ModelProviderPreset {
  id: string;
  label: string;
  description: string;
  base_url: string;
  models: string[];
  requires_api_key: boolean;
  local: boolean;
  glyph: string;
  color: string;
}

export const PROVIDER_CATALOG: ModelProviderPreset[] = [
  {
    id: "deepseek",
    label: "DeepSeek",
    description: "官方 · V3 / R1 系列",
    base_url: "https://api.deepseek.com",
    models: ["deepseek-v4-flash", "deepseek-chat", "deepseek-reasoner"],
    requires_api_key: true,
    local: false,
    glyph: "深",
    color: "#4D6BFE"
  },
  {
    id: "zhipu",
    label: "智谱 GLM",
    description: "GLM 系列 · 国内直连",
    base_url: "https://open.bigmodel.cn/api/paas/v4",
    models: ["glm-4.7", "glm-4.7-air", "glm-4.6"],
    requires_api_key: true,
    local: false,
    glyph: "Z",
    color: "#3859FF"
  },
  {
    id: "openai",
    label: "OpenAI",
    description: "GPT 系列 · 需国际网络",
    base_url: "https://api.openai.com/v1",
    models: ["gpt-5.2", "gpt-5-mini", "gpt-4.1"],
    requires_api_key: true,
    local: false,
    glyph: "O",
    color: "#10A37F"
  },
  {
    id: "kimi",
    label: "Kimi",
    description: "月之暗面 · 长文本",
    base_url: "https://api.moonshot.cn/v1",
    models: ["kimi-k2-0905-preview", "moonshot-v1-128k"],
    requires_api_key: true,
    local: false,
    glyph: "K",
    color: "#1B1B1F"
  },
  {
    id: "qwen",
    label: "通义千问",
    description: "Qwen 系列 · 阿里云百炼",
    base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1",
    models: ["qwen-max", "qwen-plus", "qwen3-235b-a22b"],
    requires_api_key: true,
    local: false,
    glyph: "通",
    color: "#615CED"
  },
  {
    id: "siliconflow",
    label: "硅基流动",
    description: "聚合平台 · 一个 Key 多模型",
    base_url: "https://api.siliconflow.cn/v1",
    models: ["Qwen/Qwen3-235B-A22B", "deepseek-ai/DeepSeek-V3.2", "Zhipu/GLM-4.6"],
    requires_api_key: true,
    local: false,
    glyph: "硅",
    color: "#FF6A3D"
  },
  {
    id: "ollama",
    label: "Ollama",
    description: "本机推理 · 零费用 · 数据不出机",
    base_url: "http://127.0.0.1:11434/v1",
    models: [],
    requires_api_key: false,
    local: true,
    glyph: "◈",
    color: "#2A2F36"
  },
  {
    id: "custom",
    label: "自定义接口",
    description: "vLLM / LM Studio / 中转站",
    base_url: "",
    models: [],
    requires_api_key: true,
    local: false,
    glyph: "＋",
    color: "#8A94A6"
  }
];
