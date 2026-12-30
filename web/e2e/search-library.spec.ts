import { expect, test } from "@playwright/test";
import { api, ensureFreshSearch, openTopic } from "./research-fixtures.js";

test("search, summarize, restore, and persist a library folder", async ({ page }) => {
  const consoleIssues: string[] = [];
  let summaryPosts = 0;
  let translationPosts = 0;
  page.on("console", (message) => {
    if (["error", "warning"].includes(message.type())) consoleIssues.push(message.text());
  });
  page.on("request", (request) => {
    if (request.method() === "POST" && request.url().endsWith("/summaries")) summaryPosts += 1;
    if (request.method() === "POST" && request.url().endsWith("/abstract-translation")) translationPosts += 1;
  });
  await page.route("**/api/v1/research/topics", (route) => route.fulfill({ json: [] }));
  const longVenue = "2026 IEEE International Conference on Interdisciplinary Approaches in Technology and Management for Social Innovation";
  await page.route("**/api/v1/searches/*/results", async (route) => {
    const response = await route.fetch();
    const results = await response.json();
    results.items[0].venue = longVenue;
    await route.fulfill({ response, json: results });
  });

  await page.emulateMedia({ colorScheme: "dark" });
  await page.goto("/");
  const composer = page.getByRole("textbox", { name: "研究问题或论文条件" });
  const send = page.getByRole("button", { name: "提交检索", exact: true });
  const mode = page.getByRole("group", { name: "检索方式" });
  await expect(send).toBeDisabled();
  await expect(page.locator("body")).toHaveCSS("background-color", "rgb(255, 255, 255)");

  await page.getByRole("button", { name: "研究成果", exact: true }).click();
  await expect(page.getByRole("button", { name: "新建专题" })).toBeVisible();
  const backToSearch = page.getByRole("button", { name: "前往论文检索" });
  await expect(backToSearch).toBeVisible();
  await expect(page.getByText(/围绕一个问题|先把检索结果保存到Paper Library/)).toHaveCount(0);
  await backToSearch.click();
  await composer.fill("graph attention");

  await send.click();
  await expect(page.getByRole("progressbar", { name: "检索进度" })).toBeVisible();
  const results = page.locator(".results-panel");
  await expect(results.getByText("20 篇论文", { exact: true })).toBeVisible();
  await expect(results.locator("article")).toHaveCount(20);
  const firstPaper = results.locator("article").first();
  await expect(firstPaper.locator(".paper-venue")).toHaveText(longVenue);
  expect((await firstPaper.boundingBox())?.height).toBeLessThan(185);
  const abstract = firstPaper.getByRole("button", { name: "摘要原文与来源", exact: true });
  await abstract.click();
  await expect(firstPaper.locator(".paper-details").getByText(longVenue, { exact: true })).toBeVisible();
  expect(translationPosts).toBe(0);
  await firstPaper.getByRole("button", { name: "翻译", exact: true }).click();
  await expect(firstPaper.getByRole("button", { name: "翻译中…" })).toBeVisible();
  await expect(firstPaper.getByRole("button", { name: "查看译文", exact: true })).toBeVisible();
  await expect(firstPaper.locator(".abstract-translation-body")).toHaveCount(0);
  await firstPaper.getByRole("button", { name: "查看译文", exact: true }).click();
  await expect(firstPaper.locator(".abstract-translation-body")).toContainText("示例译文");
  expect(translationPosts).toBe(1);
  await abstract.click();

  await expect(page.getByRole("progressbar", { name: "检索进度" })).toHaveCount(0);
  const sixthPaper = results.locator("article").nth(5);
  await expect(sixthPaper.getByText("尚未生成中文总结。", { exact: true })).toHaveCount(0);
  await expect(sixthPaper.getByText("生成摘要中…", { exact: true })).toHaveCount(0);
  await sixthPaper.getByRole("button", { name: "生成摘要", exact: true }).click();
  await expect(sixthPaper.getByText(/该论文围绕图注意力方法展开研究/)).toBeVisible();

  const saveTarget = results.locator("article").filter({
    has: page.getByRole("button", { name: "收藏论文", exact: true })
  }).first();
  const firstTitle = await saveTarget.getByRole("heading").innerText();
  await saveTarget.getByRole("button", { name: "收藏论文", exact: true }).click();
  await page.getByRole("group", { name: "选择书架" }).getByRole("button", { name: "未分类" }).click();
  await expect(results.locator("article").filter({
    has: page.getByRole("heading", { name: firstTitle, exact: true })
  }).getByRole("button", { name: "已加入 · 未分类", exact: true })).toBeVisible();

  const secondTitle = await saveTarget.getByRole("heading").innerText();
  const second = results.locator("article").filter({
    has: page.getByRole("heading", { name: secondTitle, exact: true })
  });
  await second.getByRole("button", { name: "收藏论文" }).click();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("group", { name: "选择书架" })).toHaveCount(0);
  await second.getByRole("button", { name: "收藏论文" }).click();
  await second.getByRole("button", { name: "新建分类" }).click();
  await second.getByRole("textbox", { name: "分类名称" }).fill("未分类");
  await expect(second.getByRole("button", { name: "创建并加入" })).toBeDisabled();
  await second.getByRole("textbox", { name: "分类名称" }).fill("语音与文本融合");
  await second.getByRole("button", { name: "创建并加入" }).click();
  await second.getByRole("button", { name: "已加入 · 语音与文本融合" }).click();
  await expect(page.locator(".shelf-detail-heading")).toContainText("语音与文本融合");
  await page.getByRole("navigation", { name: "Paper Library 书架" }).getByRole("button", { name: /未分类/ }).click();
  await expect(page.getByRole("heading", { name: firstTitle, exact: true })).toBeVisible();
  await page.getByRole("button", { name: "新建书架", exact: true }).click();
  await page.getByLabel("书架名称", { exact: true }).fill("面试收藏");
  await page.locator(".folder-create").getByRole("button", { name: "保存", exact: true }).click();
  await page.getByRole("combobox", { name: `移动《${firstTitle}》` }).click();
  await page.getByRole("option", { name: "面试收藏" }).click();
  await page.reload();
  await page.getByRole("button", { name: "论文库", exact: true }).click();
  await page.locator(".bookshelf").getByRole("button", { name: "面试收藏 1", exact: true }).click();
  await expect(page.getByRole("heading", { name: firstTitle, exact: true })).toBeVisible();

  await page.getByRole("button", { name: "论文检索", exact: true }).click();
  const summaryPostsBeforeRestore = summaryPosts;
  await page.locator(".history-list button").first().click();
  await expect(results.getByText("20 篇论文", { exact: true })).toBeVisible();
  expect(summaryPosts).toBe(summaryPostsBeforeRestore);
  await expect(page.locator(".progress-panel")).toHaveCount(0);

  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.setViewportSize({ width: 390, height: 844 });
  const brandBox = await page.locator(".workspace-sidebar-head").boundingBox();
  expect(brandBox?.width).toBeGreaterThanOrEqual(44);
  expect(brandBox?.height).toBeGreaterThanOrEqual(44);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  const searched = page.waitForResponse((response) =>
    response.request().method() === "POST" && response.url().endsWith("/api/v1/search-jobs")
  );
  await composer.fill("graph attention");
  await mode.getByRole("button", { name: "新主题", exact: true }).click();
  await send.click();
  expect((await (await searched).json()).cached).toBe(true);
  await expect(page.getByText("已载入近期检索结果", { exact: true })).toBeVisible();
  const refreshed = page.waitForResponse((response) =>
    response.request().method() === "POST" && response.url().endsWith("/api/v1/search-jobs")
  );
  await mode.getByRole("button", { name: "刷新", exact: true }).click();
  await send.click();
  const refreshResponse = await refreshed;
  expect(refreshResponse.request().postDataJSON().refresh).toBe(true);
  expect(refreshResponse.request().postDataJSON().query).toBe("graph attention");
  expect((await refreshResponse.json()).cached).toBe(false);
  await expect(results.getByText("20 篇论文", { exact: true })).toBeVisible();
  const deepRequest = page.waitForRequest((request) =>
    request.method() === "POST" && request.url().endsWith("/api/v1/search-jobs")
  );
  await composer.fill("graph attention");
  await mode.getByRole("button", { name: "新主题", exact: true }).click();
  await mode.getByRole("button", { name: "深入", exact: true }).click();
  await send.click();
  expect((await deepRequest).postDataJSON()).toMatchObject({ desktop_mode: "deep", query: "graph attention" });
  await expect(results.getByText("20 篇论文", { exact: true })).toBeVisible();
  expect(consoleIssues).toEqual([]);
});

test("collapses workbench navigation and appends a search condition to the previous turn", async ({ page }) => {
  await page.goto("/");
  const sidebar = page.getByRole("complementary", { name: "工作区侧栏" });
  const historyContent = sidebar.locator("#workspace-sidebar-content");
  const sidebarHeader = sidebar.locator(".workspace-sidebar-head");
  await expect(page.getByRole("heading", { name: "ScholarOwl" })).toBeVisible();
  await expect(page.locator(".topbar .sidebar-trigger")).toHaveCount(0);
  await sidebarHeader.getByRole("button", { name: "收起侧栏" }).click();
  await expect(historyContent).toBeHidden();
  await sidebarHeader.getByRole("button", { name: "展开侧栏" }).click();
  await expect(sidebar).toBeVisible();
  await expect(historyContent).toBeVisible();
  await expect(page.locator(".app-content")).toHaveCSS("background-color", "rgb(255, 255, 255)");
  const sidebarColor = await sidebar.evaluate((element) => getComputedStyle(element).backgroundColor);
  expect(sidebarColor).not.toBe("rgb(255, 255, 255)");
  await expect(page.locator(".session-bar")).toHaveCSS("height", "49px");
  await expect(page.locator(".workspace-frame")).toHaveCSS("border-top-left-radius", "0px");
  await page.getByRole("button", { name: "本机用户外观" }).click();
  await expect(page.getByRole("region", { name: "设置", exact: true })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("region", { name: "设置", exact: true })).toHaveCount(0);

  const query = page.getByRole("textbox", { name: "研究问题或论文条件" });
  const mode = page.getByRole("group", { name: "检索方式" });
  await expect(mode.getByRole("button", { name: "联网检索" })).toHaveAttribute("aria-pressed", "true");
  await query.fill("graph attention networks");
  await page.getByRole("button", { name: "提交检索", exact: true }).click();
  await expect(mode.getByRole("button", { name: "追加" })).toHaveAttribute("aria-pressed", "true");
  await expect(query).toHaveValue("");
  const bounds = await page.locator(".search-card").boundingBox();
  expect(bounds?.height).toBeGreaterThanOrEqual(83);
  expect(bounds?.height).toBeLessThan(120);
  expect(bounds?.width).toBeLessThanOrEqual(880);
  await expect(sidebar.getByRole("heading", { name: "检索记录" })).toBeVisible();
  await query.fill("发表于 2020 年以后");
  const request = page.waitForRequest((event) =>
    event.method() === "POST" && event.url().endsWith("/search-jobs")
  );
  await query.press("Enter");
  expect((await request).postDataJSON().query).toBe("graph attention networks\n追加条件：发表于 2020 年以后");
  await expect(page.getByRole("button", { name: /第 1 轮/ })).toBeEnabled();
  await expect(page.getByRole("region", { name: "检索对话" }).getByText("发表于 2020 年以后", { exact: true })).toBeVisible();
  await page.context().grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.getByRole("button", { name: "复制消息" }).last().click();
  expect(await page.evaluate(() => navigator.clipboard.readText())).toBe("发表于 2020 年以后");
  await page.getByRole("button", { name: "编辑消息" }).last().click();
  await expect(query).toHaveValue("发表于 2020 年以后");
  await query.fill("发表于 2022 年以后");
  const edited = page.waitForRequest((r) => r.method() === "POST" && r.url().endsWith("/search-jobs"));
  await query.press("Enter");
  expect((await edited).postDataJSON().query).toBe("graph attention networks\n追加条件：发表于 2022 年以后");
  await expect(page.locator(".search-turn > p")).toHaveText(["graph attention networks", "发表于 2022 年以后"]);
  await page.getByRole("button", { name: "编辑消息" }).first().click();
  await expect(mode.getByRole("button", {name:"追加"})).toBeDisabled();
  await query.fill("new paper topic");
  await mode.getByRole("button", { name: "新主题", exact: true }).click();
  const next = page.waitForRequest((event) =>
    event.method() === "POST" && event.url().endsWith("/search-jobs")
  );
  await page.getByRole("button", { name: "提交检索", exact: true }).click();
  expect((await next).postDataJSON().query).toBe("new paper topic");
});

test("selects a shelf paper in the side list and keeps it in the original topic", async ({ page, request }) => {
  const searchId = await ensureFreshSearch(request);
  const { items } = await (await request.get(`/api/v1/searches/${searchId}/results`)).json();
  const folderResponse = await request.post("/api/v1/library/folders", { data: { name: "选文验收" } });
  expect(folderResponse.ok()).toBeTruthy();
  const folder = await folderResponse.json();
  const candidate = items[0];
  const saved = await request.post("/api/v1/library/papers", { data: {
    search_id: searchId, paper_id: candidate.id, folder_id: folder.id
  } });
  expect(saved.ok()).toBeTruthy();
  const created = await api(request, "POST", "/topics", { title: "书架验收专题", goal: "", paper_ids: [], scope: [] });
  expect(created.ok()).toBeTruthy();
  const topic = await created.json();
  await openTopic(page, topic.id, "reader", "书架验收专题");
  await page.getByRole("button", { name: /从论文库选文/ }).click();
  await page.locator(".bookshelf").getByRole("button", { name: "选文验收 1" }).click();
  const cover = page.getByRole("button", { name: `摘要原文《${candidate.title}》` });
  await cover.click();
  await expect(page.locator(".abstract-original p")).toHaveText(candidate.abstract.replace(/\s+/g, " ").trim());
  expect((await page.locator(".paper-list-heading").boundingBox())?.y).toBeGreaterThan((await page.locator(".abstract-original").boundingBox())?.y ?? 0);
  await cover.dragTo(page.getByRole("complementary", { name: "已选论文" }));
  await expect(page.getByRole("status").filter({ hasText: "已选 1 篇" })).toBeVisible();
  await expect(page.locator(".basket-papers")).toContainText(candidate.title);
  await expect(page.getByRole("button", { name: "确认并返回研究" })).toBeEnabled();
  await page.getByRole("button", { name: "确认并返回研究" }).click();
  await expect(page.getByRole("heading", { name: "书架验收专题", exact: true })).toBeVisible();
  await expect(page.locator(".research-meta")).toContainText("1 篇论文");
  await page.reload();
  await expect(page.locator(".research-meta")).toContainText("1 篇论文");
  await expect(page.getByRole("heading", { name: "书架验收专题", exact: true })).toBeVisible();

  const another = await api(request, "POST", "/topics", {
    title: "直接加入验收", goal: "", paper_ids: [], scope: []
  });
  const { id } = await another.json();
  await page.getByRole("button", { name: "论文库", exact: true }).click();
  await page.locator(".bookshelf").getByRole("button", { name: "选文验收 1" }).click();
  await page.getByRole("button", { name: "＋ 选择论文" }).click();
  await page.getByRole("combobox", { name: "选文去向" }).click();
  await page.getByRole("option", { name: "直接加入验收" }).click();
  expect((await (await api(request, "GET", "/topics/" + id)).json()).paper_ids).toHaveLength(0);
  await page.getByRole("button", { name: "加入专题 →" }).click();
  await expect(page.getByRole("heading", { name: "直接加入验收", exact: true })).toBeVisible();
  await page.reload();
  const paperCount = page.locator(".study-top").getByRole("button", { name: "1 篇论文" });
  await expect(paperCount).toBeVisible();
  await paperCount.click();
  await expect(page.locator(".study-list")).toContainText(candidate.title);
  const updated = await (await api(request, "GET", "/topics/" + id)).json();
  const original = await (await api(request, "GET", "/topics/" + topic.id)).json();
  expect(updated.paper_ids).toEqual(original.paper_ids);
});

test("renames and removes history without changing the query or saved papers, remembers avatar", async ({ page, request }) => {
  const id = await ensureFreshSearch(request);
  const before = await (await request.get(`/api/v1/searches/${id}`)).json();
  const { items } = await (await request.get(`/api/v1/searches/${id}/results`)).json();
  expect((await request.post("/api/v1/library/papers", { data: { search_id: id, paper_id: items[0].id } })).ok()).toBeTruthy();
  await page.goto("/");
  const history = page.locator(".history-list");
  // History can contain two runs with identical queries. Target the exact run through its renamed entry.
  expect((await request.patch(`/api/v1/searches/${id}/history`, { data: { title: "待整理的检索" } })).ok()).toBeTruthy();
  await page.reload();
  const target = history.locator("li").filter({ hasText: "待整理的检索" });
  await target.getByRole("button", { name: /管理记录/ }).click();
  await target.getByRole("button", { name: "重命名" }).click();
  await target.getByRole("textbox", { name: "记录名称" }).fill("我的图注意力笔记");
  await target.getByRole("button", { name: "保存", exact: true }).click();
  const renamed = history.locator("li").filter({ hasText: "我的图注意力笔记" });
  await renamed.locator(".history-open").click();
  await expect(page.locator(".session-bar > span")).toHaveText("我的图注意力笔记");
  await expect(page.locator(".search-turn > p")).toHaveText(before.query);
  await page.getByRole("button", { name: "本机用户外观" }).click();
  await page.getByRole("button", { name: "紫色贝雷帽" }).click();
  await expect(page.getByRole("button", { name: "紫色贝雷帽" })).toHaveAttribute("aria-pressed", "true");
  await page.reload();
  await page.getByRole("button", { name: "本机用户外观" }).click();
  await expect(page.getByRole("button", { name: "紫色贝雷帽" })).toHaveAttribute("aria-pressed", "true");
  await page.keyboard.press("Escape");
  await renamed.getByRole("button", { name: /管理记录/ }).click();
  await renamed.getByRole("button", { name: "删除", exact: true }).click();
  await renamed.getByRole("button", { name: "确认删除" }).click();
  await expect(renamed).toHaveCount(0);
  await page.reload();
  await expect(history).toBeVisible();
  await expect(renamed).toHaveCount(0);
  expect((await (await request.get("/api/v1/library/papers")).json()).some((p: { paper: { id: string } }) => p.paper.id === items[0].id)).toBe(true);
});

test("centers ScholarOwl and anchors both composers near the bottom", async ({ page }) => {
  for (const size of [{ width: 1320, height: 860 }, { width: 980, height: 640 }, { width: 390, height: 844 }]) {
    await page.setViewportSize(size);
    await page.goto("/?window=mac");
    const form = page.locator(".search-card");
    await page.locator("#research-query").focus();
    await expect(form).toHaveCSS("outline-style", "none");
    await expect(form).toHaveCSS("border-top-color", "rgba(113, 163, 225, 0.46)");
    const bounds = (await form.boundingBox())!;
    const content = (await page.locator(".app-content").boundingBox())!;
    expect(Math.abs(bounds.x + bounds.width / 2 - content.x - content.width / 2)).toBeLessThan(2);
    const mark = (await page.locator(".owl-mark").boundingBox())!;
    expect(Math.abs(mark.x + mark.width / 2 - content.x - content.width / 2)).toBeLessThan(2);
    expect(mark.y + mark.height).toBeLessThan(bounds.y);
    expect(size.height - bounds.y - bounds.height).toBeCloseTo(28, 0);

    await page.locator("#research-query").fill("第一行\n第二行\n第三行\n第四行");
    const multiline = (await form.boundingBox())!;
    expect(size.height - multiline.y - multiline.height).toBeCloseTo(28, 0);
    await page.locator("#research-query").fill("graph attention");
    await page.getByRole("button", { name: "提交检索" }).click();
    await expect(page.locator(".results-count").first()).toContainText("篇论文");
    for (const position of [0, 600, 100000]) {
      await page.evaluate((y) => window.scrollTo(0, y), position);
      const box = (await form.boundingBox())!;
      const gap = size.height - (box.y + box.height);
      expect(gap).toBeCloseTo(20, 0);
    }
  }
});

test("deep search combines with online, follow-up and new topic without dropping context", async ({ page }) => {
  await page.goto("/?window=mac");
  const modes = page.getByRole("group", { name: "检索方式" });
  const online = modes.getByRole("button", { name: "联网检索" });
  const deep = modes.getByRole("button", { name: "深入" });
  const followup = modes.getByRole("button", { name: "追加" });
  const fresh = modes.getByRole("button", { name: "新主题" });
  const query = page.locator("#research-query");
  async function submit(text: string) {
    await query.fill(text);
    const request = page.waitForRequest(r => r.method() === "POST" && r.url().endsWith("/search-jobs"));
    await query.press("Enter");
    const data = (await request).postDataJSON();
    await expect(followup).toBeEnabled();
    return data;
  }

  await deep.click();
  await expect(online).toHaveAttribute("aria-pressed", "true");
  await online.click();
  await expect(deep).toHaveAttribute("aria-pressed", "true");
  expect(await submit("graph attention")).toMatchObject({ desktop_mode: "deep", query: "graph attention" });
  await expect(followup).toHaveAttribute("aria-pressed", "true");
  await expect(deep).toHaveAttribute("aria-pressed", "true");
  expect(await submit("2020 年以后")).toMatchObject({
    desktop_mode: "deep", query: "graph attention\n追加条件：2020 年以后"
  });
  await fresh.click();
  await expect(deep).toHaveAttribute("aria-pressed", "true");
  expect(await submit("graph neural networks")).toMatchObject({ desktop_mode: "deep", query: "graph neural networks" });
  await deep.click();
  await expect(followup).toHaveAttribute("aria-pressed", "true");
  expect(await submit("2022 年以后")).toMatchObject({
    desktop_mode: "balanced", query: "graph neural networks\n追加条件：2022 年以后"
  });
  await deep.click();
  await page.getByRole("button", { name: "新建对话" }).click();
  await expect(online).toHaveAttribute("aria-pressed", "true");
  await expect(deep).toHaveAttribute("aria-pressed", "false");
});

test("local-only search switches off online deep retrieval", async ({ page }) => {
  await page.route("**/api/v1/capabilities", async route => {
    const response = await route.fetch();
    await route.fulfill({ response, json: { ...await response.json(), local_search_available: true } });
  });
  await page.goto("/");
  const modes = page.getByRole("group", { name: "检索方式" });
  const deep = modes.getByRole("button", { name: "深入" });
  await deep.click();
  await modes.getByRole("button", { name: "本地" }).click();
  await expect(deep).toBeDisabled();
  await expect(deep).toHaveAttribute("aria-pressed", "false");
  await modes.getByRole("button", { name: "联网检索" }).click();
  await expect(deep).toBeEnabled();
  await expect(deep).toHaveAttribute("aria-pressed", "false");
});
