import { expect, test } from "@playwright/test";

test("settings panel opens, switches provider presets, and closes safely", async ({ page }) => {
  const consoleIssues: string[] = [];
  page.on("console", (message) => {
    if (["error", "warning"].includes(message.type())) consoleIssues.push(message.text());
  });

  await page.goto("/");
  await expect(page.getByRole("textbox", { name: "研究问题或论文条件" })).toBeEmpty();

  await page.getByRole("button", { name: "打开运行设置" }).click();
  const settings = page.getByRole("region", { name: "设置", exact: true });
  await expect(settings.getByRole("heading", { name: "模型服务" })).toBeVisible();

  await expect(page.getByRole("textbox", { name: "研究问题或论文条件" })).toHaveCount(0);

  // 已保存配置应回填到表单
  const baseUrl = settings.getByLabel("接口地址 Base URL", { exact: true });
  await expect(baseUrl).toHaveValue(/https?:\/\//);

  // 切换服务商预设应自动带出 Base URL 与模型
  await settings.getByRole("combobox", { name: "模型服务商" }).click();
  await settings.getByRole("option", { name: /Ollama/ }).click();
  await expect(baseUrl).toHaveValue("http://127.0.0.1:11434/v1");
  await expect(settings.getByLabel("API Key", { exact: true })).toHaveAttribute(
    "placeholder",
    "选填"
  );

  await settings.getByRole("combobox", { name: "模型服务商" }).click();
  await settings.getByRole("option", { name: /智谱 GLM/ }).click();
  await expect(baseUrl).toHaveValue("https://open.bigmodel.cn/api/paas/v4");
  await expect(settings.getByLabel("模型", { exact: true })).toHaveValue("glm-4.7");

  // 侧栏 pane 切换
  await settings.getByRole("button", { name: /外观/ }).click();
  await expect(settings.getByText("强调色", { exact: true })).toBeVisible();
  await settings.getByRole("button", { name: /学术数据源/ }).click();
  await expect(settings.getByText("Crossref / arXiv")).toBeVisible();

  // Escape 关闭不保存
  await page.keyboard.press("Escape");
  await expect(settings).toHaveCount(0);

  expect(consoleIssues).toEqual([]);
});
