import { expect, test } from "@playwright/test";

test("search, summarize, restore, and persist a library folder", async ({ page }) => {
  const consoleIssues: string[] = [];
  let summaryPosts = 0;
  page.on("console", (message) => {
    if (["error", "warning"].includes(message.type())) consoleIssues.push(message.text());
  });
  page.on("request", (request) => {
    if (request.method() === "POST" && request.url().endsWith("/summaries")) summaryPosts += 1;
  });

  await page.goto("/");
  await expect(page.getByText("后端已连接", { exact: true })).toBeVisible();

  await page.getByRole("button", { name: "开始检索", exact: true }).click();
  const results = page.locator(".results-panel");
  await expect(results.getByText("10 篇正式结果", { exact: true })).toBeVisible();
  await expect(results.locator("article")).toHaveCount(10);

  const progressToggle = page.getByRole("button", { name: /检索过程/ });
  await expect(progressToggle).toHaveAttribute("aria-expanded", "false");
  const sixthPaper = results.locator("article").nth(5);
  await expect(sixthPaper.getByText("尚未生成中文总结。", { exact: true })).toBeVisible();
  await expect(sixthPaper.getByText("正在基于论文摘要生成…", { exact: true })).toHaveCount(0);
  await sixthPaper.getByRole("button", { name: "生成摘要", exact: true }).click();
  await expect(sixthPaper.getByText(/该论文围绕图注意力方法展开研究/)).toBeVisible();

  const firstPaper = results.locator("article").first();
  await firstPaper.getByRole("button", { name: "加入知识库", exact: true }).click();
  await expect(firstPaper.getByRole("button", { name: "已入库", exact: true })).toBeVisible();

  await page.getByRole("button", { name: "知识库", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Graph attention 19", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "新建", exact: true }).click();
  await page.getByLabel("新文件夹名称").fill("面试收藏");
  await page.locator(".folder-create").getByRole("button", { name: "保存", exact: true }).click();
  await page.getByLabel("移动《Graph attention 19》").selectOption({ label: "面试收藏" });
  await page.reload();
  await page.getByRole("button", { name: "知识库", exact: true }).click();
  await page.getByRole("button", { name: "面试收藏 1", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Graph attention 19", exact: true })).toBeVisible();

  await page.getByRole("button", { name: "论文检索", exact: true }).click();
  await page.getByRole("button", { name: /最近检索/ }).click();
  const summaryPostsBeforeRestore = summaryPosts;
  await page.locator(".history-list button").first().click();
  await expect(results.getByText("10 篇正式结果", { exact: true })).toBeVisible();
  expect(summaryPosts).toBe(summaryPostsBeforeRestore);
  await expect(page.locator(".progress-panel")).toHaveCount(0);

  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.setViewportSize({ width: 390, height: 844 });
  const brandBox = await page.locator(".brand").boundingBox();
  expect(brandBox?.width).toBeGreaterThanOrEqual(44);
  expect(brandBox?.height).toBeGreaterThanOrEqual(44);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  expect(consoleIssues).toEqual([]);
});
