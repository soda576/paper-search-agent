import { expect, test } from "@playwright/test";

test("settings panel opens, switches provider presets, and closes safely", async ({ page }) => {
  const consoleIssues: string[] = [];
  page.on("console", (message) => {
    if (["error", "warning"].includes(message.type())) consoleIssues.push(message.text());
  });

  await page.goto("/");
  await expect(page.getByText("后端已连接", { exact: true })).toBeVisible();

  await page.getByRole("button", { name: "打开运行设置" }).click();
  const dialog = page.getByRole("dialog", { name: "设置" });
  await expect(dialog.getByRole("heading", { name: "模型服务" })).toBeVisible();

  // 已保存配置应回填到表单
  const baseUrl = dialog.getByLabel("接口地址 Base URL");
  await expect(baseUrl).toHaveValue(/https?:\/\//);

  // 切换服务商预设应自动带出 Base URL 与模型
  await dialog.getByRole("button", { name: /Ollama/ }).click();
  await expect(baseUrl).toHaveValue("http://127.0.0.1:11434/v1");
  await expect(dialog.getByLabel("API Key")).toHaveAttribute("placeholder", /本地模型/);

  await dialog.getByRole("button", { name: /智谱 GLM/ }).click();
  await expect(baseUrl).toHaveValue("https://open.bigmodel.cn/api/paas/v4");
  await expect(dialog.getByLabel("模型", { selector: "input" })).toHaveValue("glm-4.7");

  // 侧栏 pane 切换
  await dialog.getByRole("button", { name: /外观/ }).click();
  await expect(dialog.getByText("强调色", { exact: true })).toBeVisible();
  await dialog.getByRole("button", { name: /学术数据源/ }).click();
  await expect(dialog.getByText("Crossref / arXiv")).toBeVisible();

  // Escape 关闭不保存
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog", { name: "设置" })).toHaveCount(0);

  expect(consoleIssues).toEqual([]);
});
