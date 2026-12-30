import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { SettingsPanel } from "./SettingsPanel";

describe("SettingsPanel", () => {
  it("renders provider presets and local-only configuration form", () => {
    const html = renderToStaticMarkup(
      <SettingsPanel avatar={0} onAvatarChange={() => undefined}
        open={true}
        themePreference="auto"
        accentPreference="teal"
        onThemeChange={() => undefined}
        onAccentChange={() => undefined}
        onClose={() => undefined}
        onSaved={() => undefined}
      />
    );

    expect(html).toContain("保存并应用");
    expect(html).toContain("DeepSeek");
    expect(html).not.toContain("智谱 GLM");
    expect(html).toContain("模型服务商");
    expect(html).toContain("测试连接");
    expect(html).toContain('type="password"');
    expect(html).not.toContain("secret");
  });

  it("renders nothing when closed", () => {
    const html = renderToStaticMarkup(
      <SettingsPanel avatar={0} onAvatarChange={() => undefined}
        open={false}
        themePreference="auto"
        accentPreference="teal"
        onThemeChange={() => undefined}
        onAccentChange={() => undefined}
        onClose={() => undefined}
        onSaved={() => undefined}
      />
    );

    expect(html).not.toContain("模型服务");
  });
});
