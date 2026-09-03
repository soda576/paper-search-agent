// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { SettingsPanel } from "./SettingsPanel";
import type { RuntimeConfigStatus } from "./api";

const getRuntimeSettings = vi.fn();
const updateRuntimeSettings = vi.fn();
const testModelConnection = vi.fn();

vi.mock("./api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("./api")>()),
  getRuntimeSettings: (...args: unknown[]) => getRuntimeSettings(...args),
  updateRuntimeSettings: (...args: unknown[]) => updateRuntimeSettings(...args),
  testModelConnection: (...args: unknown[]) => testModelConnection(...args)
}));

const configuredStatus: RuntimeConfigStatus = {
  model_provider_configured: true,
  openalex_configured: false,
  semantic_scholar_configured: false,
  ncbi_configured: false,
  ncbi_email_configured: false,
  serper_configured: false,
  restart_required: false,
  selector_provider: "deepseek",
  selector_base_url: "https://api.deepseek.com",
  selector_model: "deepseek-v4-flash",
  providers: [
    {
      id: "deepseek",
      label: "DeepSeek",
      description: "官方 · V3 / R1 系列",
      base_url: "https://api.deepseek.com",
      models: ["deepseek-v4-flash", "deepseek-chat"],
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
      models: ["glm-4.7", "glm-4.7-air"],
      requires_api_key: true,
      local: false,
      glyph: "Z",
      color: "#3859FF"
    },
    {
      id: "ollama",
      label: "Ollama",
      description: "本机推理 · 零费用",
      base_url: "http://127.0.0.1:11434/v1",
      models: [],
      requires_api_key: false,
      local: true,
      glyph: "◈",
      color: "#2A2F36"
    }
  ]
};

function renderPanel() {
  return render(
    <SettingsPanel
      open={true}
      themePreference="auto"
      accentPreference="teal"
      onThemeChange={() => undefined}
      onAccentChange={() => undefined}
      onClose={() => undefined}
      onSaved={() => undefined}
    />
  );
}

beforeEach(() => {
  getRuntimeSettings.mockReset();
  updateRuntimeSettings.mockReset();
  testModelConnection.mockReset();
  getRuntimeSettings.mockResolvedValue(configuredStatus);
});

afterEach(() => {
  cleanup();
});

describe("SettingsPanel interactions", () => {
  it("fills base url and model from the saved provider on load", async () => {
    renderPanel();

    const baseUrl = await waitFor(() =>
      screen.getByLabelText("接口地址 Base URL")
    ) as HTMLInputElement;
    const model = screen.getByLabelText("模型", { selector: "input" }) as HTMLInputElement;
    expect(baseUrl.value).toBe("https://api.deepseek.com");
    expect(model.value).toBe("deepseek-v4-flash");
  });

  it("switching provider prefills its base url and model list", async () => {
    const { container } = renderPanel();

    const baseUrl = await waitFor(() =>
      screen.getByLabelText("接口地址 Base URL")
    ) as HTMLInputElement;
    fireEvent.click(screen.getByRole("button", { name: /智谱 GLM/ }));

    await waitFor(() => expect(baseUrl.value).toBe("https://open.bigmodel.cn/api/paas/v4"));
    const model = screen.getByLabelText("模型", { selector: "input" }) as HTMLInputElement;
    expect(model.value).toBe("glm-4.7");
    const options = container.querySelectorAll("#provider-model-options option");
    expect(options.length).toBeGreaterThanOrEqual(2);
  });

  it("ollama flow marks the key as optional", async () => {
    renderPanel();

    const keyInput = (await waitFor(() =>
      screen.getByLabelText("API Key")
    )) as HTMLInputElement;
    fireEvent.click(screen.getByRole("button", { name: /Ollama/ }));

    await waitFor(() =>
      expect((keyInput as HTMLInputElement).placeholder).toContain("本地模型")
    );
  });

  it("test connection sends only the typed key and renders the verdict", async () => {
    testModelConnection.mockResolvedValue({
      ok: true,
      latency_ms: 312,
      model: "deepseek-v4-flash",
      error_code: null,
      detail: null
    });
    renderPanel();

    const keyInput = (await waitFor(() =>
      screen.getByLabelText("API Key")
    )) as HTMLInputElement;
    fireEvent.change(keyInput, { target: { value: "typed-key" } });
    fireEvent.click(screen.getByRole("button", { name: "测试连接" }));

    await waitFor(() =>
      expect(screen.getByText(/连接成功/)).toBeTruthy()
    );
    expect(testModelConnection).toHaveBeenCalledWith(
      expect.objectContaining({ api_key: "typed-key" })
    );
  });

  it("saving with an empty key omits selector_api_key so stored values survive", async () => {
    updateRuntimeSettings.mockResolvedValue(configuredStatus);
    renderPanel();

    const save = (await waitFor(() =>
      screen.getByRole("button", { name: "保存并应用" })
    )) as HTMLButtonElement;
    expect(save).toBeTruthy();
    fireEvent.click(save);

    await waitFor(() => expect(updateRuntimeSettings).toHaveBeenCalledTimes(1));
    const payload = updateRuntimeSettings.mock.calls[0][0] as Record<string, unknown>;
    expect(payload.selector_api_key).toBeUndefined();
    expect(payload.selector_provider).toBe("deepseek");
  });
});
