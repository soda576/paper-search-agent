// 第四轮 G：真实 UI 操作，生成与检索提供者均为离线 fixture。
// 真进程重启由 scripts/verify_restart.py 独立验证，不计入浏览器断言。
import { expect, test } from "@playwright/test";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { api, openTopic, seedResearchState, waitForJob } from "./research-fixtures.js";

test.use({ viewport: { width: 1600, height: 1000 } });
const evidence = process.env.G_EVIDENCE_DIR;
test.afterEach(async ({ page }, info) => {
  if (info.status !== info.expectedStatus) await shot(page, `failure-${info.line}`).catch(() => {});
});
const sideStatus = (page) => page.locator(".pane-side > .status");
const actionCards = (page) => page.locator(".timeline .action-card:not(.gap)");
const reportSources = (page) => page.locator("aside").filter({
  has: page.getByRole("heading", { name: "来源证据", exact: true, includeHidden: true })
}).locator(".citation-card");

async function shot(page, name) {
  if (!evidence) return;
  mkdirSync(evidence, { recursive: true });
  // 原生 PDF 插件下合成器截图可能阻塞，使用可见视口而非整页合成。
  const session = await page.context().newCDPSession(page);
  try {
    const image = await session.send("Page.captureScreenshot", {
      format: "png", fromSurface: false, captureBeyondViewport: false
    });
    writeFileSync(resolve(evidence, `${name}.png`), Buffer.from(image.data, "base64"));
  } finally {
    await session.detach();
  }
}

async function startFromUI(page, request) {
  const seeded = await seedResearchState(request);
  await openTopic(page, seeded.topic.id, "execution");
  const response = page.waitForResponse((r) =>
    r.request().method() === "POST" && r.url().endsWith(`/topics/${seeded.topic.id}/runs`));
  await page.getByRole("button", { name: "开始研究", exact: true }).click();
  const started = await response;
  expect(started.status()).toBe(202);
  // 只观察按钮产生的响应，不用后台查询替代可见状态。
  const job = (await started.json()).job;
  await expect(sideStatus(page)).toHaveText("执行中");
  return { ...seeded, jobId: job.id };
}

test.beforeEach(async ({ context }) => {
  await context.route("**/*", (route) => {
    const url = new URL(route.request().url());
    if (!["http:", "https:"].includes(url.protocol) || ["127.0.0.1", "localhost"].includes(url.hostname)) return route.continue();
    return route.abort("blockedbyclient");
  });
});

test("G 刷新 RUNNING 后自动恢复且出现严格新增可见事件", async ({ page, request }) => {
  const seeded = await startFromUI(page, request);
  await expect.poll(() => actionCards(page).count(), { timeout: 60000 }).toBeGreaterThan(0);
  await expect(sideStatus(page)).toHaveText("执行中");
  const beforeText = await actionCards(page).allTextContents();
  const beforeSeq = await actionCards(page).evaluateAll((els) => els.map((el) => el.getAttribute("data-event-seq")));
  await shot(page, "running-before-refresh");
  await page.reload();
  // 禁止重新导航：刷新必须自行恢复执行页。
  await expect(page.getByRole("heading", { name: "研究执行", exact: true })).toBeVisible();
  await page.getByText("任务详情", { exact: true }).click();
  await expect(page.getByText(`任务 ID：${seeded.jobId}`, { exact: true })).toBeVisible();
  await expect(sideStatus(page)).toHaveText("执行中");
  await expect.poll(() => actionCards(page).count(), { timeout: 60000 }).toBeGreaterThan(beforeText.length);
  const afterText = await actionCards(page).allTextContents();
  const afterSeq = await actionCards(page).evaluateAll((els) => els.map((el) => el.getAttribute("data-event-seq")));
  expect(afterSeq.every(Boolean)).toBe(true);
  expect(new Set(afterSeq).size).toBe(afterSeq.length);
  expect(afterSeq.some((seq) => !beforeSeq.includes(seq))).toBe(true);
  expect(afterText.some((text) => !beforeText.includes(text))).toBe(true);
  await shot(page, "running-after-refresh-new-event");
  if (evidence) writeFileSync(resolve(evidence, "reload-ui.json"), JSON.stringify({
    jobId: seeded.jobId, beforeState: "RUNNING", restoredState: "RUNNING", beforeText, afterText, beforeSeq, afterSeq
  }, null, 2));
  await page.getByRole("button", { name: "取消本次研究", exact: true }).first().click();
  await expect(sideStatus(page)).toHaveText("已取消");
});

test("G UI 按钮取消真实 RUNNING 任务", async ({ page, request }) => {
  const seeded = await startFromUI(page, request);
  await shot(page, "cancel-before-running");
  await page.getByRole("button", { name: "取消本次研究", exact: true }).first().click();
  await expect(sideStatus(page)).toHaveText("已取消");
  await page.getByText("任务详情", { exact: true }).click();
  await expect(page.getByText(`任务 ID：${seeded.jobId}`, { exact: true })).toBeVisible();
  await shot(page, "cancel-after-cancelled");
});

test("G UI 下载完整报告并保留完成任务恢复", async ({ page, request }) => {
  const seeded = await startFromUI(page, request);
  await expect(page.getByRole("button", { name: "查看研究报告", exact: true })).toBeVisible({ timeout: 90000 });
  await expect(sideStatus(page)).toHaveText(/已完成|部分完成/);
  await page.reload();
  await expect(page.getByRole("heading", { name: "研究执行", exact: true })).toBeVisible();
  await page.getByText("任务详情", { exact: true }).click();
  await expect(page.getByText(`任务 ID：${seeded.jobId}`, { exact: true })).toBeVisible();
  await expect.poll(() => actionCards(page).count()).toBeGreaterThan(0);
  await page.getByRole("button", { name: "查看研究报告", exact: true }).click();
  await expect(page.locator(".report-body #findings li").first()).toBeVisible();
  await expect(page.getByRole("alert")).toHaveCount(0);
  const claim = await page.locator(".report-body #findings li").first()
    .evaluate((item) => item.firstChild?.textContent?.trim());
  expect(claim).toBeTruthy();
  const sources = reportSources(page);
  const quote = (await sources.first().locator("blockquote").innerText()).replace(/\s+/g, " ").trim();
  for (const width of [1600, 390]) {
    await page.setViewportSize({ width, height: 1000 });
    const source = sources.first();
    const button = source.getByRole("button", { name: "打开原文", exact: true });
    await expect(button).toBeVisible();
    await source.scrollIntoViewIfNeeded();
    const buttonBox = await button.boundingBox();
    const quoteBox = await source.locator("blockquote").boundingBox();
    expect(buttonBox.width).toBeGreaterThanOrEqual(70);
    expect(buttonBox.height).toBeLessThanOrEqual(40);
    expect(quoteBox.width).toBeGreaterThanOrEqual(180);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    await expect(source).toContainText("[1]");
    await expect(source).toContainText(/第 \d+ 页/);
    await shot(page, `report-source-layout-${width}`);
  }
  await page.setViewportSize({ width: 1600, height: 1000 });
  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("link", { name: "导出 Markdown", exact: true }).click();
  const download = await downloadPromise;
  expect(await download.failure()).toBeNull();
  const output = evidence ? resolve(evidence, "report-download.md") : test.info().outputPath("report-download.md");
  await download.saveAs(output);
  const body = readFileSync(output, "utf8");
  expect(body).toContain(claim);
  expect(body.replace(/\s+/g, " ")).toContain(quote);
  expect(body).toMatch(/\[1\]/);
  await shot(page, "report-ui-download");
  // 以下 API 仅保存重启比对输入，不替代上面的 UI 下载与正文断言。
  const result = await (await api(request, "GET", `/jobs/${seeded.jobId}/result`)).json();
  const report = await (await api(request, "GET", `/reports/${result.result.report_id}`)).json();
  const events = await (await api(request, "GET", `/jobs/${seeded.jobId}/events`)).json();
  expect(report.claims.length).toBeGreaterThan(0);
  expect(report.citations.length).toBeGreaterThan(0);
  if (evidence) writeFileSync(resolve(evidence, "completed-task.json"), JSON.stringify({
    jobId: seeded.jobId, dataDir: process.env.BROWSER_FIXTURE_DATA_DIR,
    model: "browser-fixture-model", result, report, events, downloadedFile: output
  }, null, 2));
});

test("G fixture 精读经 UI 生成持久化答案并点击引用", async ({ page, request }) => {
  const seeded = await seedResearchState(request);
  await openTopic(page, seeded.topic.id, "reader");
  await page.getByLabel("对这篇论文提问").fill(seeded.question);
  await page.getByRole("button", { name: "提问", exact: true }).click();
  const cite = page.locator("button.cite").first();
  await expect(cite).toBeVisible({ timeout: 60000 });
  await shot(page, "fixture-citation-before");
  await cite.click();
  await expect(page.getByText("已定位到引用页 1", { exact: true })).toBeVisible();
  await expect(page.locator("iframe.pdf-frame")).toHaveAttribute("src", /#page=1&view=FitH/);
  await shot(page, "fixture-citation-after");
});

test("G 科学 PDF 历史产品报告点击引用定位", async ({ page }) => {
  test.skip(!process.env.G_SCIENTIFIC_DATA_DIR, "只在历史库副本上执行，不生成答案");
  await page.goto("/");
  await page.getByRole("button", { name: "研究成果", exact: true }).click();
  await page.locator(".topic-table").getByRole("button", { name: "真实研究 run-01-3793ba", exact: true }).click();
  await page.getByLabel("研究工具", { exact: true }).click();
  await page.getByRole("button", { name: "执行", exact: true }).click();
  await page.getByRole("button", { name: "查看研究报告", exact: true }).click();
  const sources = reportSources(page);
  await expect(sources.first()).toBeVisible();
  const citation = page.locator(".report-body .cite").filter({ hasText: /第 (?:[2-9]|1[0-9]) 页/ }).first();
  await citation.click();
  const row = sources.first();
  await expect(row).toContainText(/第 (?:[2-9]|1[0-9]) 页/);
  const text = await row.innerText();
  const targetPage = Number(text.match(/第 (\d+) 页/)[1]);
  await row.scrollIntoViewIfNeeded();
  await shot(page, "scientific-report-before-citation");
  await row.getByRole("button", { name: "打开原文", exact: true }).click();
  await expect(page.getByText(`已定位到引用页 ${targetPage}`, { exact: true })).toBeVisible();
  const frame = page.locator("iframe.pdf-frame");
  await expect(frame).toHaveAttribute("src", new RegExp(`#page=${targetPage}&view=FitH`));
  await expect(frame).toBeVisible();
  await frame.scrollIntoViewIfNeeded();
  // 给 Chromium 内置 PDF 插件完成可见绘制的机会；不是轮询后台状态。
  await page.waitForTimeout(2500);
  await shot(page, "scientific-pdf-after-citation");
  await expect(frame).toHaveAttribute("src", /navpanes=0/);
  if (evidence) writeFileSync(resolve(evidence, "scientific-ui.json"), JSON.stringify({
    source: "stage3-real-acceptance/product-data", generator: "历史 deepseek-v4-flash，未新调用",
    targetPage, citationText: text, frameSrc: await frame.getAttribute("src"),
    boundary: "历史正常产品报告重放；不是新模型质量或事实正确性验收"
  }, null, 2));
});

test("an unsupported question returns no claims at all", async ({ request }) => {
  const seeded = await seedResearchState(request);
  const conversation = await (await api(request, "POST", "/conversations", { scope: seeded.scope })).json();
  const asked = await api(request, "POST", `/conversations/${conversation.id}/questions`, {
    question: "量子计算在证据约束检索中的应用是什么？"
  });
  expect(asked.status()).toBe(200);
  const job = await waitForJob(request, (await asked.json()).job.id);
  const result = (await (await api(request, "GET", `/jobs/${job.id}/result`)).json()).result;
  expect(result.claims).toHaveLength(0);
  expect(result.citations).toHaveLength(0);
  expect(result.missing_evidence.length).toBeGreaterThan(0);
});
