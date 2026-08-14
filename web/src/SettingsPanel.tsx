import { useEffect, useState } from "react";
import type { FormEvent } from "react";

import {
  getRuntimeSettings,
  updateRuntimeSettings,
  type RuntimeConfigStatus,
  type RuntimeConfigUpdate
} from "./api";

interface SettingsPanelProps {
  open: boolean;
  onClose: () => void;
  onSaved: () => void;
}

const initialForm: RuntimeConfigUpdate = {
  selector_base_url: "",
  selector_api_key: "",
  selector_model: "",
  openalex_api_key: "",
  semantic_scholar_api_key: "",
  ncbi_api_key: "",
  ncbi_email: "",
  serper_api_key: ""
};

function ConfigBadge({ configured }: { configured: boolean }) {
  return <span className={`config-badge ${configured ? "configured" : ""}`}>{configured ? "已配置" : "未配置"}</span>;
}

export function SettingsPanel({ open, onClose, onSaved }: SettingsPanelProps) {
  const [status, setStatus] = useState<RuntimeConfigStatus | null>(null);
  const [form, setForm] = useState<RuntimeConfigUpdate>(initialForm);
  const [state, setState] = useState<"idle" | "loading" | "saving" | "saved" | "error">("idle");

  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    setState("loading");
    getRuntimeSettings(controller.signal)
      .then((next) => {
        setStatus(next);
        setState("idle");
      })
      .catch(() => setState("error"));
    return () => controller.abort();
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [onClose, open]);

  if (!open) return null;

  function updateField(field: keyof RuntimeConfigUpdate, value: string) {
    setForm((current) => ({ ...current, [field]: value }));
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setState("saving");
    try {
      const next = await updateRuntimeSettings(form);
      setStatus(next);
      setForm((current) => ({
        ...current,
        selector_api_key: "",
        openalex_api_key: "",
        semantic_scholar_api_key: "",
        ncbi_api_key: "",
        serper_api_key: ""
      }));
      setState("saved");
      onSaved();
    } catch {
      setState("error");
    }
  }

  const secretPlaceholder = (configured?: boolean) => configured ? "已保存；留空保持不变" : "粘贴 API Key";

  return (
    <div className="settings-backdrop" role="presentation" onMouseDown={(event) => {
      if (event.target === event.currentTarget) onClose();
    }}>
      <section className="settings-panel" role="dialog" aria-modal="true" aria-labelledby="settings-title">
        <header className="settings-heading">
          <div>
            <span className="eyebrow">LOCAL CONFIGURATION</span>
            <h2 id="settings-title">运行设置</h2>
            <p>凭证只保存在本机，不会显示、写入数据库或进入 Git。</p>
          </div>
          <button className="settings-close" type="button" onClick={onClose} aria-label="关闭设置">×</button>
        </header>

        <form onSubmit={(event) => void submit(event)}>
          <fieldset disabled={state === "loading" || state === "saving"}>
            <div className="settings-group-heading">
              <div><strong>模型服务</strong><small>完整 Agent 链路与中文摘要</small></div>
              <ConfigBadge configured={status?.model_provider_configured ?? false} />
            </div>
            <label>API Base URL<input value={form.selector_base_url} placeholder="https://api.deepseek.com（默认）" onChange={(event) => updateField("selector_base_url", event.target.value)} autoComplete="url" /></label>
            <label>DeepSeek API Key<input type="password" value={form.selector_api_key} placeholder={secretPlaceholder(status?.model_provider_configured)} onChange={(event) => updateField("selector_api_key", event.target.value)} autoComplete="new-password" /></label>
            <label>模型名称<input value={form.selector_model} placeholder="deepseek-v4-flash（默认）" onChange={(event) => updateField("selector_model", event.target.value)} /></label>

            <div className="settings-divider" />
            <div className="settings-group-heading">
              <div><strong>学术数据源</strong><small>一次保存所有可选增强凭证</small></div>
            </div>
            <div className="settings-provider-grid">
              <label>OpenAlex API Key <ConfigBadge configured={status?.openalex_configured ?? false} /><input type="password" value={form.openalex_api_key} placeholder={secretPlaceholder(status?.openalex_configured)} onChange={(event) => updateField("openalex_api_key", event.target.value)} autoComplete="new-password" /></label>
              <label>Semantic Scholar API Key <ConfigBadge configured={status?.semantic_scholar_configured ?? false} /><input type="password" value={form.semantic_scholar_api_key} placeholder={secretPlaceholder(status?.semantic_scholar_configured)} onChange={(event) => updateField("semantic_scholar_api_key", event.target.value)} autoComplete="new-password" /></label>
              <label>NCBI API Key <ConfigBadge configured={status?.ncbi_configured ?? false} /><input type="password" value={form.ncbi_api_key} placeholder={secretPlaceholder(status?.ncbi_configured)} onChange={(event) => updateField("ncbi_api_key", event.target.value)} autoComplete="new-password" /></label>
              <label>NCBI 联系邮箱 <ConfigBadge configured={status?.ncbi_email_configured ?? false} /><input type="email" value={form.ncbi_email} placeholder="name@example.com" onChange={(event) => updateField("ncbi_email", event.target.value)} autoComplete="email" /></label>
              <label>Serper API Key <ConfigBadge configured={status?.serper_configured ?? false} /><input type="password" value={form.serper_api_key} placeholder={secretPlaceholder(status?.serper_configured)} onChange={(event) => updateField("serper_api_key", event.target.value)} autoComplete="new-password" /></label>
            </div>
          </fieldset>

          <footer className="settings-actions">
            <p className={state === "error" ? "settings-error" : ""} aria-live="polite">
              {state === "saved" ? "已安全保存；统一 CLI 会自动重载 API。" : state === "error" ? "保存失败，请确认后端仍在运行。" : "空白 Key 会保留已有配置。"}
            </p>
            <button type="submit" disabled={state === "loading" || state === "saving"}>{state === "saving" ? "保存中…" : "保存全部设置"}</button>
          </footer>
        </form>
      </section>
    </div>
  );
}
