import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { SettingsPanel } from "./SettingsPanel";

describe("SettingsPanel", () => {
  it("renders one local configuration form without exposing stored values", () => {
    const html = renderToStaticMarkup(
      <SettingsPanel open={true} onClose={() => undefined} onSaved={() => undefined} />
    );

    expect(html).toContain("保存全部设置");
    expect(html).toContain("DeepSeek API Key");
    expect(html).toContain("OpenAlex API Key");
    expect(html).toContain('type="password"');
    expect(html).not.toContain("secret");
  });
});
