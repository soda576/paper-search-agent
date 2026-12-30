import { CheckCircle2, ChevronRight, CircleAlert, Eye, EyeOff, LoaderCircle, X } from "lucide-react";
import { Avatar, avatarNames } from "./Avatar";
import { ChoiceMenu } from "./ChoiceMenu";
import { useEffect, useRef, useState } from "react";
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
  avatar: number;
  onAvatarChange: (index: number) => void | Promise<void>;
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
  open, avatar, onAvatarChange,
  initialPane = "model",
  themePreference,
  accentPreference,
  onThemeChange,
  onAccentChange,
  onClose,
  onSaved
}: SettingsPanelProps) {
  const settingsTitle = useRef<HTMLHeadingElement>(null);
  const [avatarState, setAvatarState] = useState<"ready" | "saving" | "error">("ready");
  const [pane, setPane] = useState<SettingsPane>(initialPane);
  const [status, setStatus] = useState<RuntimeConfigStatus | null>(null);
  const [loadState, setLoadState] = useState<"loading" | "idle" | "saving" | "saved" | "error">("loading");
  const [providerId, setProviderId] = useState("deepseek");
  const [baseUrl, setBaseUrl] = useState("");
  const [model, setModel] = useState("");
  const [revealKey, setRevealKey] = useState(false);
  const probe = useRef(0);
  const [apiKey, setApiKey] = useState("");
  const [sources, setSources] = useState(emptySources);
  // Embedding service is configured separately from the chat model: it may live
  // on another endpoint with its own key and dimension.
  const [embedding, setEmbedding] = useState({
    base_url: "",
    model: "",
    dimension: ""
  });
  const [embeddingKey, setEmbeddingKey] = useState("");
  const [test, setTest] = useState<{ status: "idle" | "running" | "ok" | "fail"; result: ConnectionTestResult | null }>({
    status: "idle",
    result: null
  });

  useEffect(() => {
    if (!open) return;
    setPane(initialPane);
    setApiKey("");
    setEmbeddingKey("");
    setSources(emptySources);
    const controller = new AbortController();
    setLoadState("loading");
    getRuntimeSettings(controller.signal)
      .then((next) => {
        if (controller.signal.aborted) return;
        const catalog = next.providers.length ? next.providers : providerCatalogFallback;
        const active = catalog.find((provider) => provider.id === next.selector_provider) ?? catalog[0];
        setStatus(next);
        setProviderId(active.id);
        setBaseUrl(next.selector_base_url || active.base_url);
        setModel(next.selector_model || active.models[0] || "");
        setEmbedding({
          base_url: next.research_embedding_base_url ?? "",
          model: next.research_embedding_model ?? "",
          dimension: next.research_embedding_dimension ? String(next.research_embedding_dimension) : ""
        });
        setLoadState("idle");
      })
      .catch(() => { if (!controller.signal.aborted) setLoadState("error"); });
    return () => controller.abort();
  }, [initialPane, open]);

  useEffect(() => {
    if (!open) return;
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !event.defaultPrevented) onClose();
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [onClose, open]);

  useEffect(() => {
    if (open) settingsTitle.current?.focus();
  }, [open]);

  useEffect(() => {
    probe.current++;
    setTest({status:"idle", result:null});
  }, [open, providerId, baseUrl, model, apiKey]);
  useEffect(() => { setRevealKey(false); }, [open, pane, providerId]);

  if (!open) return null;

  const catalog = status?.providers.length ? status.providers : providerCatalogFallback;
  const activeProvider = catalog.find((provider) => provider.id === providerId) ?? catalog[0];
  const sameUrl = (a: string, b: string) => a.trim().replace(/\/+$/, "") === b.trim().replace(/\/+$/, "");
  const providerSaved = status?.model_provider_configured && status.selector_provider === providerId &&
    sameUrl(baseUrl, status.selector_base_url ?? "");
  const validModel = Boolean(baseUrl.trim() && model.trim());
  const waiting = loadState === "loading" || loadState === "saving";
  const secretPlaceholder = (configured?: boolean) => (configured ? "已保存；留空保持不变" : "粘贴 API Key");
  const sourcesConfigured = [
    status?.openalex_configured,
    status?.semantic_scholar_configured,
    status?.ncbi_configured,
    status?.serper_configured
  ].filter(Boolean).length;

  function selectProvider(provider: ModelProvider) {
    setProviderId(provider.id);
    const saved = provider.id === status?.selector_provider;
    setBaseUrl(saved && status.selector_base_url || provider.base_url);
    setModel(saved && status.selector_model || provider.models[0] || "");
    setApiKey("");
    setTest({ status: "idle", result: null });
  }

  function updateSource(field: keyof typeof emptySources, value: string) {
    setSources((current) => ({ ...current, [field]: value }));
  }

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (waiting || (pane === "model" && !validModel)) return;
    setLoadState("saving");
    const payload: RuntimeConfigUpdate = {
      ...(pane === "sources" ? sources : {
      selector_provider: providerId,
      selector_base_url: baseUrl.trim(),
      selector_model: model.trim(),
      ...(apiKey.trim() ? { selector_api_key: apiKey.trim() } : {}),
      ...(embedding.base_url.trim() ? { research_embedding_base_url: embedding.base_url.trim() } : {}),
      ...(embedding.model.trim() ? { research_embedding_model: embedding.model.trim() } : {}),
      // A local service such as Ollama needs no key, so send the field only
      // when the user actually typed something.
      ...(embeddingKey.trim() ? { research_embedding_api_key: embeddingKey.trim() } : {}),
      ...(embedding.dimension.trim() && Number(embedding.dimension) > 0
        ? { research_embedding_dimension: Number(embedding.dimension) }
        : {})
      })
    };
    try {
      const next = await updateRuntimeSettings(payload);
      setStatus(next);
      setApiKey("");
      setEmbeddingKey("");
      setSources(emptySources);
      setLoadState("saved");
      onSaved();
    } catch {
      setLoadState("error");
    }
  }

  async function runConnectionTest() {
    if (!validModel || waiting) return;
    const id = ++probe.current;
    setTest({ status: "running", result: null });
    try {
      const result = await testModelConnection({
        base_url: baseUrl.trim(),
        model: model.trim(),
        ...(apiKey.trim() ? { api_key: apiKey.trim() } : {})
      });
      if (probe.current !== id) return;
      setTest({ status: result.ok ? "ok" : "fail", result });
    } catch {
      if (probe.current !== id) return;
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
    <section className="settings-page" aria-labelledby="settings-title">
      <nav className="modal-side" aria-label="设置分类">
        <div className="side-title">
          <h1 id="settings-title" ref={settingsTitle} tabIndex={-1}>设置</h1>
        </div>
          <button className={pane === "model" ? "side-item active" : "side-item"} type="button" aria-current={pane === "model" ? "page" : undefined} onClick={() => setPane("model")}>
            <SideIcon name="model" />
            模型服务
          </button>
          <button className={pane === "sources" ? "side-item active" : "side-item"} type="button" aria-current={pane === "sources" ? "page" : undefined} onClick={() => setPane("sources")}>
            <SideIcon name="sources" />
            学术数据源
            {sourcesConfigured ? <span className="side-count">{sourcesConfigured}</span> : null}
          </button>
          <button className={pane === "appearance" ? "side-item active" : "side-item"} type="button" aria-current={pane === "appearance" ? "page" : undefined} onClick={() => setPane("appearance")}>
            <SideIcon name="appearance" />
            外观
          </button>
          <button className={pane === "data" ? "side-item active" : "side-item"} type="button" aria-current={pane === "data" ? "page" : undefined} onClick={() => setPane("data")}>
            <SideIcon name="data" />
            数据与关于
          </button>
      </nav>
      <div className="settings-content">
        <button className="settings-back" type="button" onClick={onClose} aria-label="返回工作区" title="关闭设置 (Esc)"><X size={19}/></button>
        <form className="modal-main" data-pane={pane} onSubmit={(event) => void save(event)}>
          {pane === "model" ? (
            <>
              <h2>模型服务</h2>
              <div className="model-fields">
                <div className="model-row provider-choice">
                  <span>服务商</span>
                  <ChoiceMenu label="模型服务商" value={providerId} disabled={waiting}
                    options={catalog.map((p) => ({ value: p.id, label: p.label }))}
                    onChange={(id) => selectProvider(catalog.find((p) => p.id === id)!)} />
                </div>
                <div className="model-row">
                  <label htmlFor="selector-base-url">接口地址</label>
                  <input id="selector-base-url" aria-label="接口地址 Base URL"
                    value={baseUrl} placeholder="https://api.example.com/v1"
                    onChange={e => setBaseUrl(e.target.value)} autoComplete="off" spellCheck={false}/>
                </div>
                <div className="model-row">
                  <label htmlFor="selector-model">模型</label>
                  <div className="model-input">
                    <input id="selector-model" value={model} placeholder={activeProvider.local ? "如 qwen3:14b" : "模型名称"}
                      onChange={e => setModel(e.target.value)} autoComplete="off" spellCheck={false}/>
                    {activeProvider.models.length > 1 && <ChoiceMenu label="预设模型" value={model}
                      options={activeProvider.models.map((name) => ({ value: name, label: name }))}
                      onChange={setModel} />}
                  </div>
                </div>
                <div className="model-row">
                  <label htmlFor="selector-api-key">API Key</label>
                  <div className="model-input">
                    <input id="selector-api-key" type={revealKey ? "text" : "password"} value={apiKey}
                      placeholder={!activeProvider.requires_api_key ? "选填" : providerSaved ? "留空保留原密钥" : "粘贴 API Key"}
                      onChange={e => setApiKey(e.target.value)} autoComplete="new-password" spellCheck={false}/>
                    {apiKey ? <button type="button" aria-label={revealKey ? "隐藏密钥" : "显示密钥"}
                      onClick={()=>setRevealKey(!revealKey)}>{revealKey ? <EyeOff/> : <Eye/>}</button>
                      : providerSaved ? <small><CheckCircle2/>已保存</small> : null}
                  </div>
                </div>
              </div>
              <details className="embedding-details">
                <summary><ChevronRight size={15}/><span>向量模型</span>
                  <small>{status?.research_embedding_configured ? status.research_embedding_model : "选填"}</small>
                </summary>
                <div className="field-row2">
                  <div className="field">
                    <div className="field-lab">
                      <label htmlFor="embedding-base-url">向量接口地址</label>
                    </div>
                    <input
                      id="embedding-base-url"
                      value={embedding.base_url}
                      placeholder="http://127.0.0.1:11434/v1（Ollama）"
                      onChange={(event) =>
                        setEmbedding((current) => ({ ...current, base_url: event.target.value }))
                      }
                      autoComplete="url"
                      spellCheck={false}
                    />
                  </div>
                  <div className="field">
                    <div className="field-lab">
                      <label htmlFor="embedding-model">向量模型名称</label>
                    </div>
                    <input
                      id="embedding-model"
                      value={embedding.model}
                      placeholder="如 qwen3-embedding:0.6b"
                      onChange={(event) =>
                        setEmbedding((current) => ({ ...current, model: event.target.value }))
                      }
                      spellCheck={false}
                    />
                  </div>
                </div>
                <div className="field-row2">
                  <div className="field">
                    <div className="field-lab">
                      <label htmlFor="embedding-dimension">向量维度</label>
                    </div>
                    <input
                      id="embedding-dimension"
                      type="number"
                      min={1}
                      value={embedding.dimension}
                      placeholder="留空则按模型默认推断"
                      onChange={(event) =>
                        setEmbedding((current) => ({ ...current, dimension: event.target.value }))
                      }
                      spellCheck={false}
                    />
                  </div>
                  <div className="field">
                    <div className="field-lab">
                      <label htmlFor="embedding-api-key">向量 API Key</label>
                    </div>
                    <div className="key-row">
                      <input
                        id="embedding-api-key"
                        type="password"
                        value={embeddingKey}
                        placeholder={
                          status?.research_embedding_configured
                            ? "已保存"
                            : "选填"
                        }
                        onChange={(event) => setEmbeddingKey(event.target.value)}
                        autoComplete="new-password"
                        spellCheck={false}
                      />
                      {status?.research_embedding_configured ? (
                        <span className="key-saved">已保存</span>
                      ) : null}
                    </div>
                  </div>
                </div>
              </details>
              {test.result && <div className="probe-verdict" data-ok={test.result.ok} role="status">
                {test.result.ok ? <CheckCircle2/> : <CircleAlert/>}
                <span>{test.result.ok ? "连接成功" : test.result.detail || "连接失败"}
                  {test.result.returned_model && <span>返回模型 {test.result.returned_model}</span>}
                </span>
                {test.result.latency_ms != null && <small>{test.result.latency_ms} ms</small>}
              </div>}
              <div className="modal-actions">
                <button className="btn ghost probe-button" type="button" onClick={() => void runConnectionTest()}
                  disabled={!validModel || waiting || test.status === "running"}>
                  {test.status === "running" ? <><LoaderCircle size={16}/>测试中…</> : test.result ? "重新测试" : "测试连接"}
                </button>
                <div className="modal-actions-right">
                  <button className="btn ghost" type="button" onClick={onClose}>
                    取消
                  </button>
                  <button className="btn primary" type="submit" disabled={waiting || !validModel}>
                    {loadState === "saving" ? "保存中…" : "保存并应用"}
                  </button>
                </div>
              </div>
              {loadState !== "idle" ? (
                <p className={`save-feedback ${loadState === "error" ? "error" : ""}`} aria-live="polite">
                  {loadState === "saved"
                    ? "设置已保存"
                    : loadState === "error"
                      ? "保存失败，请确认后端仍在运行。"
                      : "正在读取本地配置…"}
                </p>
              ) : null}
            </>
          ) : null}

          {pane === "sources" ? (
            <>
              <h2>学术数据源</h2>
              <div className="source-list">
                <div className="source-item">
                  <span className="source-logo" aria-hidden="true">OA</span>
                  <div className="source-info">
                    <strong>OpenAlex</strong>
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
                  </div>
                  <span className="key-saved">无需配置</span>
                </div>
              </div>
              <div className="modal-actions">
                <span className="test-status ok">
                  {sourcesConfigured ? `✓ ${sourcesConfigured} 个数据源已配置` : "未配置可选数据源"}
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
              <h2>外观</h2>
              <div className="avatar-field"><strong>个人头像</strong><div className="avatar-options">
                {avatarNames.map((name, index) => <button type="button" key={name} aria-label={name} title={name}
                  aria-pressed={avatar === index} disabled={avatarState === "saving"} onClick={async () => {
                    setAvatarState("saving");
                    try { await onAvatarChange(index); setAvatarState("ready"); }
                    catch { setAvatarState("error"); }
                  }}><Avatar index={index} /><span>{name}</span></button>)}
              </div>{avatarState === "error" && <small role="alert">头像保存失败，请重试。</small>}</div>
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
                      <strong>浅色</strong>
                    </button>
                    <button
                      type="button"
                      className={themePreference === "dark" ? "theme-card selected" : "theme-card"}
                      onClick={() => changeTheme("dark")}
                    >
                      <span className="theme-preview dark" aria-hidden="true" />
                      <strong>深色</strong>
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
                        ["amber", "批注赭石"],
                        ["violet", "紫藤"]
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
              <h2>数据与关于</h2>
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
                </div>
              </div>
            </>
          ) : null}
        </form>
      </div>
    </section>
  );
}
