import { useEffect, useState } from "react";
import type { FormEvent } from "react";

import {
  getRuntimeSettings,
  testModelConnection,
  updateRuntimeSettings,
  type ConnectionTestResult,
  type ModelProvider,
  type RuntimeConfigStatus,
  type RuntimeConfigUpdate
} from "./api";
import { PROVIDER_CATALOG } from "./providers";
import {
  applyAccentPreference,
  applyThemePreference,
  loadAccentPreference,
  loadThemePreference,
  saveAccentPreference,
  saveThemePreference,
  type AccentPreference,
  type ThemePreference
} from "./theme";

type SettingsPane = "model" | "sources" | "appearance" | "data";

interface SettingsPanelProps {
  open: boolean;
  initialPane?: SettingsPane;
  themePreference: ThemePreference;
  accentPreference: AccentPreference;
  onThemeChange: (preference: ThemePreference) => void;
  onAccentChange: (preference: AccentPreference) => void;
  onClose: () => void;
  onSaved: () => void;
}

const emptySources = {
  openalex_api_key: "",
  semantic_scholar_api_key: "",
  ncbi_api_key: "",
  ncbi_email: "",
  serper_api_key: ""
};

const providerCatalogFallback = PROVIDER_CATALOG as ModelProvider[];

function SideIcon({ name }: { name: SettingsPane }) {
  const common = {
    viewBox: "0 0 24 24",
    "aria-hidden": true as const,
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.6,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const
  };
  if (name === "model") {
    return (
      <svg {...common}>
        <rect x="4" y="4" width="16" height="16" rx="3" />
        <path d="M9 9h6v6H9z" />
      </svg>
    );
  }
  if (name === "sources") {
    return (
      <svg {...common}>
        <circle cx="12" cy="12" r="9" />
        <path d="M3 12h18M12 3a15 15 0 0 1 0 18 15 15 0 0 1 0-18Z" />
      </svg>
    );
  }
  if (name === "appearance") {
    return (
      <svg {...common}>
        <circle cx="12" cy="12" r="9" />
        <path d="M12 3a9 9 0 0 0 0 18Z" />
      </svg>
    );
  }
  return (
    <svg {...common}>
      <ellipse cx="12" cy="5.5" rx="8" ry="3" />
      <path d="M4 5.5V18c0 1.7 3.6 3 8 3s8-1.3 8-3V5.5M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3" />
    </svg>
  );
}

export function SettingsPanel({
  open,
  initialPane = "model",
  themePreference,
  accentPreference,
  onThemeChange,
  onAccentChange,
  onClose,
  onSaved
}: SettingsPanelProps) {
  const [pane, setPane] = useState<SettingsPane>(initialPane);
  const [status, setStatus] = useState<RuntimeConfigStatus | null>(null);
  const [loadState, setLoadState] = useState<"loading" | "idle" | "saving" | "saved" | "error">("loading");
  const [providerId, setProviderId] = useState("deepseek");
  const [baseUrl, setBaseUrl] = useState("");
  const [model, setModel] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [sources, setSources] = useState(emptySources);
  const [test, setTest] = useState<{ status: "idle" | "running" | "ok" | "fail"; result: ConnectionTestResult | null }>({
    status: "idle",
    result: null
  });

  useEffect(() => {
    if (!open) return;
    setPane(initialPane);
    const controller = new AbortController();
    setLoadState("loading");
    getRuntimeSettings(controller.signal)
      .then((next) => {
        const catalog = next.providers.length ? next.providers : providerCatalogFallback;
        const active = catalog.find((provider) => provider.id === next.selector_provider) ?? catalog[0];
        setStatus(next);
        setProviderId(active.id);
        setBaseUrl(next.selector_base_url || active.base_url);
        setModel(next.selector_model || active.models[0] || "");
        setLoadState("idle");
      })
      .catch(() => setLoadState("error"));
    return () => controller.abort();
  }, [initialPane, open]);

  useEffect(() => {
    if (!open) return;
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [onClose, open]);

  if (!open) return null;

  const catalog = status?.providers.length ? status.providers : providerCatalogFallback;
  const activeProvider = catalog.find((provider) => provider.id === providerId) ?? catalog[0];
  const providerSaved = status?.model_provider_configured && status.selector_provider === providerId;
  const secretPlaceholder = (configured?: boolean) => (configured ? "已保存；留空保持不变" : "粘贴 API Key");
  const sourcesConfigured = [
    status?.openalex_configured,
    status?.semantic_scholar_configured,
    status?.ncbi_configured,
    status?.serper_configured
  ].filter(Boolean).length;

  function selectProvider(provider: ModelProvider) {
    setProviderId(provider.id);
    setBaseUrl(provider.base_url);
    setModel(provider.models[0] ?? "");
    setApiKey("");
    setTest({ status: "idle", result: null });
  }

  function updateSource(field: keyof typeof emptySources, value: string) {
    setSources((current) => ({ ...current, [field]: value }));
  }

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setLoadState("saving");
    const payload: RuntimeConfigUpdate = {
      selector_provider: providerId,
      selector_base_url: baseUrl,
      selector_model: model,
      ...(apiKey.trim() ? { selector_api_key: apiKey } : {}),
      ...sources
    };
    try {
      const next = await updateRuntimeSettings(payload);
      setStatus(next);
      setApiKey("");
      setSources(emptySources);
      setLoadState("saved");
      onSaved();
    } catch {
      setLoadState("error");
    }
  }

  async function runConnectionTest() {
    setTest({ status: "running", result: null });
    try {
      const result = await testModelConnection({
        base_url: baseUrl,
        model,
        ...(apiKey.trim() ? { api_key: apiKey } : {})
      });
      setTest({ status: result.ok ? "ok" : "fail", result });
    } catch {
      setTest({
        status: "fail",
        result: { ok: false, latency_ms: null, model, error_code: "REQUEST_FAILED", detail: "无法连接设置接口，请确认后端正在运行。" }
      });
    }
  }

  function changeTheme(preference: ThemePreference) {
    const resolved = saveThemePreference(preference);
    onThemeChange(preference);
    applyThemePreference(preference);
    return resolved;
  }

  function changeAccent(preference: AccentPreference) {
    saveAccentPreference(preference);
    onAccentChange(preference);
  }

  return (
    <div
      className="settings-backdrop"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <section className="settings-modal" role="dialog" aria-modal="true" aria-labelledby="settings-title">
        <aside className="modal-side">
          <div className="side-title">
            <strong id="settings-title">设置</strong>
          </div>
          <button className={pane === "model" ? "side-item active" : "side-item"} type="button" onClick={() => setPane("model")}>
            <SideIcon name="model" />
            模型服务
          </button>
          <button className={pane === "sources" ? "side-item active" : "side-item"} type="button" onClick={() => setPane("sources")}>
            <SideIcon name="sources" />
            学术数据源
            {sourcesConfigured ? <span className="side-count">{sourcesConfigured}</span> : null}
          </button>
          <button className={pane === "appearance" ? "side-item active" : "side-item"} type="button" onClick={() => setPane("appearance")}>
            <SideIcon name="appearance" />
            外观
          </button>
          <button className={pane === "data" ? "side-item active" : "side-item"} type="button" onClick={() => setPane("data")}>
            <SideIcon name="data" />
            数据与关于
          </button>
        </aside>

        <form className="modal-main" onSubmit={(event) => void save(event)}>
          {pane === "model" ? (
            <>
              <h3>模型服务</h3>
              <div className="provider-grid">
                {catalog.map((provider) => (
                  <button
                    key={provider.id}
                    type="button"
                    className={providerId === provider.id ? "provider-card selected" : "provider-card"}
                    onClick={() => selectProvider(provider)}
                  >
                    {providerSaved && status?.selector_provider === provider.id ? (
                      <span className="pro-badge">已连接</span>
                    ) : provider.local ? (
                      <span className="pro-badge local">本地</span>
                    ) : null}
                    <span className="provider-logo" aria-hidden="true">
                      {provider.glyph}
                    </span>
                    <strong>{provider.label}</strong>
                    <small>{provider.description}</small>
                  </button>
                ))}
              </div>

              <div className="field-group">
                <div className="field">
                  <div className="field-lab">
                    <label htmlFor="selector-api-key">API Key</label>
                  </div>
                  <div className="key-row">
                    <input
                      id="selector-api-key"
                      type="password"
                      value={apiKey}
                      placeholder={
                        activeProvider?.requires_api_key === false
                          ? "本地模型通常无需 Key，可留空"
                          : secretPlaceholder(providerSaved)
                      }
                      onChange={(event) => setApiKey(event.target.value)}
                      autoComplete="new-password"
                      spellCheck={false}
                    />
                    {providerSaved ? <span className="key-saved">已保存</span> : null}
                  </div>
                </div>
                <div className="field-row2">
                  <div className="field">
                    <div className="field-lab">
                      <label htmlFor="selector-base-url">接口地址 Base URL</label>
                    </div>
                    <input
                      id="selector-base-url"
                      value={baseUrl}
                      placeholder="https://your-endpoint/v1"
                      onChange={(event) => setBaseUrl(event.target.value)}
                      autoComplete="url"
                      spellCheck={false}
                    />
                  </div>
                  <div className="field">
                    <div className="field-lab">
                      <label htmlFor="selector-model">模型</label>
                    </div>
                    <input
                      id="selector-model"
                      value={model}
                      list="provider-model-options"
                      placeholder={activeProvider?.local ? "如 qwen3:14b（Ollama 自动发现）" : "模型名称"}
                      onChange={(event) => setModel(event.target.value)}
                      spellCheck={false}
                    />
                    <datalist id="provider-model-options">
                      {(activeProvider?.models ?? []).map((option) => (
                        <option key={option} value={option} />
                      ))}
                    </datalist>
                  </div>
                </div>
              </div>

              <div className="modal-actions">
                <div className="test-cluster">
                  <button className="btn ghost" type="button" onClick={() => void runConnectionTest()} disabled={test.status === "running"}>
                    {test.status === "running" ? "测试中…" : test.status === "idle" ? "测试连接" : "重新测试"}
                  </button>
                  {test.status !== "idle" ? (
                    <span className={`test-status ${test.status === "fail" ? "fail" : ""}`} aria-live="polite">
                      {test.status === "ok" && test.result
                        ? `✓ 连接成功 · 延迟 ${test.result.latency_ms ?? 0}ms · ${test.result.model ?? model} 可用`
                        : test.status === "fail" && test.result
                          ? `✗ ${test.result.error_code ?? "FAILED"}${test.result.detail ? `：${test.result.detail}` : ""}`
                          : "正在发送一次最小对话请求…"}
                    </span>
                  ) : null}
                </div>
                <div className="modal-actions-right">
                  <button className="btn ghost" type="button" onClick={onClose}>
                    取消
                  </button>
                  <button className="btn primary" type="submit" disabled={loadState === "loading" || loadState === "saving"}>
                    {loadState === "saving" ? "保存中…" : "保存并应用"}
                  </button>
                </div>
              </div>
              {loadState !== "idle" ? (
                <p className={`save-feedback ${loadState === "error" ? "error" : ""}`} aria-live="polite">
                  {loadState === "saved"
                    ? "已保存。后端重载中…"
                    : loadState === "error"
                      ? "保存失败，请确认后端仍在运行。"
                      : "正在读取本地配置…"}
                </p>
              ) : null}
            </>
          ) : null}

          {pane === "sources" ? (
            <>
              <h3>学术数据源</h3>
              <div className="source-list">
                <div className="source-item">
                  <span className="source-logo" aria-hidden="true">OA</span>
                  <div className="source-info">
                    <strong>OpenAlex</strong>
                    <small>推荐 · 论文与引用元数据召回</small>
                  </div>
                  <input
                    type="password"
                    value={sources.openalex_api_key}
                    placeholder={secretPlaceholder(status?.openalex_configured)}
                    onChange={(event) => updateSource("openalex_api_key", event.target.value)}
                    autoComplete="new-password"
                    aria-label="OpenAlex API Key"
                  />
                </div>
                <div className="source-item">
                  <span className="source-logo" aria-hidden="true">S2</span>
                  <div className="source-info">
                    <strong>Semantic Scholar</strong>
                    <small>推荐 · 检索与一跳引用扩展</small>
                  </div>
                  <input
                    type="password"
                    value={sources.semantic_scholar_api_key}
                    placeholder={secretPlaceholder(status?.semantic_scholar_configured)}
                    onChange={(event) => updateSource("semantic_scholar_api_key", event.target.value)}
                    autoComplete="new-password"
                    aria-label="Semantic Scholar API Key"
                  />
                </div>
                <div className="source-item">
                  <span className="source-logo" aria-hidden="true">NC</span>
                  <div className="source-info">
                    <strong>PubMed (NCBI)</strong>
                    <small>可选 · 提高限速，建议同时填联系邮箱</small>
                  </div>
                  <input
                    type="password"
                    value={sources.ncbi_api_key}
                    placeholder={secretPlaceholder(status?.ncbi_configured)}
                    onChange={(event) => updateSource("ncbi_api_key", event.target.value)}
                    autoComplete="new-password"
                    aria-label="NCBI API Key"
                  />
                </div>
                <div className="source-item">
                  <span className="source-logo" aria-hidden="true">@</span>
                  <div className="source-info">
                    <strong>NCBI 联系邮箱</strong>
                    <small>可选 · 与 NCBI Key 搭配使用</small>
                  </div>
                  <input
                    type="email"
                    value={sources.ncbi_email}
                    placeholder="name@example.com"
                    onChange={(event) => updateSource("ncbi_email", event.target.value)}
                    autoComplete="email"
                    aria-label="NCBI 联系邮箱"
                  />
                </div>
                <div className="source-item">
                  <span className="source-logo" aria-hidden="true">SP</span>
                  <div className="source-info">
                    <strong>Serper</strong>
                    <small>可选 · Google Scholar / 网页补充召回</small>
                  </div>
                  <input
                    type="password"
                    value={sources.serper_api_key}
                    placeholder={secretPlaceholder(status?.serper_configured)}
                    onChange={(event) => updateSource("serper_api_key", event.target.value)}
                    autoComplete="new-password"
                    aria-label="Serper API Key"
                  />
                </div>
                <div className="source-item">
                  <span className="source-logo" aria-hidden="true">CX</span>
                  <div className="source-info">
                    <strong>Crossref / arXiv</strong>
                    <small>无需 Key · 当前用法下直接可用</small>
                  </div>
                  <span className="key-saved">无需配置</span>
                </div>
              </div>
              <div className="modal-actions">
                <span className="test-status ok">
                  {sourcesConfigured ? `✓ ${sourcesConfigured} 个数据源已配置` : "尚未配置可选数据源；基础检索仍然可用"}
                </span>
                <div className="modal-actions-right">
                  <button className="btn primary" type="submit" disabled={loadState === "saving"}>
                    {loadState === "saving" ? "保存中…" : "保存"}
                  </button>
                </div>
              </div>
            </>
          ) : null}

          {pane === "appearance" ? (
            <>
              <h3>外观</h3>
              <div className="field-group">
                <div className="field">
                  <div className="field-lab">
                    <label>主题</label>
                  </div>
                  <div className="theme-cards">
                    <button
                      type="button"
                      className={themePreference === "light" ? "theme-card selected" : "theme-card"}
                      onClick={() => changeTheme("light")}
                    >
                      <span className="theme-preview light" aria-hidden="true" />
                      <strong>浅色 · 米纸</strong>
                    </button>
                    <button
                      type="button"
                      className={themePreference === "dark" ? "theme-card selected" : "theme-card"}
                      onClick={() => changeTheme("dark")}
                    >
                      <span className="theme-preview dark" aria-hidden="true" />
                      <strong>深色 · 夜读</strong>
                    </button>
                    <button
                      type="button"
                      className={themePreference === "auto" ? "theme-card selected" : "theme-card"}
                      onClick={() => changeTheme("auto")}
                    >
                      <span className="theme-preview auto" aria-hidden="true" />
                      <strong>跟随系统</strong>
                    </button>
                  </div>
                </div>
                <div className="field">
                  <div className="field-lab">
                    <label>强调色</label>
                  </div>
                  <div className="swatches">
                    {(
                      [
                        ["cinnabar", "朱砂红"],
                        ["indigo", "墨水蓝"],
                        ["teal", "学术青"],
                        ["amber", "批注赭石"]
                      ] as Array<[AccentPreference, string]>
                    ).map(([value, label]) => (
                      <button
                        key={value}
                        type="button"
                        className={`swatch sw-${value} ${accentPreference === value ? "selected" : ""}`}
                        title={label}
                        aria-label={`强调色：${label}`}
                        onClick={() => changeAccent(value)}
                      />
                    ))}
                  </div>
                </div>
              </div>
            </>
          ) : null}

          {pane === "data" ? (
            <>
              <h3>数据与关于</h3>
              <div className="data-rows">
                <div className="data-row">
                  <div className="data-info">
                    <strong>本地数据库</strong>
                    <small>data/searches.sqlite3</small>
                  </div>
                </div>
                <div className="data-row">
                  <div className="data-info">
                    <strong>配置文件</strong>
                    <small>data/runtime.env</small>
                  </div>
                </div>
                <div className="data-row">
                  <div className="data-info">
                    <strong>版本</strong>
                    <small>v0.2.0</small>
                  </div>
                  <span className="key-saved">本地版</span>
                </div>
              </div>
            </>
          ) : null}
        </form>
      </section>
    </div>
  );
}
