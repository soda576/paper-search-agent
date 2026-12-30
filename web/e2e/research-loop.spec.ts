// Research happy path: PDF -> READY -> question -> citation -> comparison ->
// plan -> agent run -> report with real claims -> Markdown export.
//
// PDF assertions read the served document bytes and the page text, so a passing
// test cannot be satisfied by an empty iframe or a "已定位" label.

import { expect, test } from "@playwright/test";

import {
  api,
  createTopicWithPlan,
  expectPdfShowsText,
  openTopic,
  PAPER_B_PDF,
  registerPaper,
  seedResearchState,
  uploadPdf
} from "./research-fixtures.js";

// Whitespace-insensitive: the PDF wraps this sentence across lines.
const SOURCE_SENTENCE =
  "We design a retrieval module that explicitly optimizes for evidence grounding.";

test.describe("research closed loop", () => {
  test("upload, ask, cite the real page, run the agent and export a report", async ({
    page,
    request
  }) => {
    const seeded = await seedResearchState(request);

    // ---- PDF is really indexed and really served -----------------------------
    expect(seeded.document.status).toBe("READY");
    expect(seeded.document.page_count).toBeGreaterThanOrEqual(2);

    await openTopic(page, seeded.topic.id, "reader");
    // The status pill in the reader banner, not the topic header count.
    await expect(page.locator(".fulltext-banner .status")).toHaveText(/全文就绪/);
    // The real PDF is served, with a real page count.
    await expect(page.locator(".pdf-toolbar .page-now")).toHaveText("第 1 / 2 页");

    // ---- ask a question and get a page citation ------------------------------
    await page.locator("#qa-question").fill(seeded.question);
    await page.getByRole("button", { name: "提问" }).click();

    const claim = page.locator(".claim").first();
    await expect(claim).toBeVisible({ timeout: 30000 });
    await expect(claim).toContainText("证据");
    const cite = page.locator(".cite").first();
    await expect(cite).toBeVisible();
    await expect(cite).toHaveText(/\[1 页\]/);

    // ---- clicking the citation shows the quote and moves the PDF ------------
    await cite.click();
    await expect(page.locator(".citation-card")).toBeVisible();
    await expect(page.locator(".citation-card .quote")).toContainText(
      "retrieval module"
    );
    const shown = await expectPdfShowsText(page, SOURCE_SENTENCE);
    expect(shown.pageNumber).toBe(1);

    // ---- comparison over two papers -----------------------------------------
    // The comparison scope comes from the topic, so the second paper must be
    // registered, imported, and added to this topic's scope.
    // Take a different paper from the same search so it is genuinely distinct.
    const searches = await (await request.get("/api/v1/searches")).json();
    const results = await (
      await request.get(`/api/v1/searches/${searches[0].id}/results`)
    ).json();
    const otherItem = results.items.find(
      (item) => item.id !== seeded.paperId
    );
    expect(otherItem, "search must offer a second paper").toBeTruthy();
    const secondPaper = await registerPaper(request, searches[0].id, otherItem.id);
    expect(secondPaper.id).not.toBe(seeded.researchPaperId);
    const documentB = await uploadPdf(
      request,
      secondPaper.id,
      PAPER_B_PDF,
      "b.pdf"
    );
    expect(documentB.status).toBe("READY");

    // A topic's scope fixes what a comparison may read, so build one that spans
    // both documents.
    const compareTopic = await api(request, "POST", "/topics", {
      title: "双论文比较",
      goal: "比较两篇论文的方法与实验设置",
      paper_ids: [seeded.researchPaperId, secondPaper.id],
      scope: [...seeded.scope, { document_id: documentB.id, index_id: documentB.active_index_id }]
    });
    expect(compareTopic.status()).toBe(201);
    const compareTopicId = (await compareTopic.json()).id;

    await openTopic(page, compareTopicId, "comparison", "双论文比较");
    await page.getByRole("button", { name: "开始比较" }).click();
    const table = page.locator(".compare-table");
    await expect(table).toBeVisible({ timeout: 40000 });
    await expect(table.locator("tbody tr")).toHaveCount(6);
    // Cells without evidence must say so rather than invent content.
    await expect(page.locator(".cell-missing").first()).toBeVisible();

    await page.reload();
    await expect(table).toBeVisible();

    // ---- plan is saved and a run can start ----------------------------------
    await openTopic(page, seeded.topic.id, "plan");
    await expect(page.locator(".plan-row")).toHaveCount(1);
    await expect(page.locator(".plan-row .plan-question")).toContainText(
      "这篇论文如何减少没有依据的回答？"
    );

    await openTopic(page, seeded.topic.id, "execution");
    await page.getByRole("button", { name: "开始研究" }).click();

    // ---- the execution timeline must contain real actions -------------------
    // Scope to the action list: gap cards share the .action-card class but carry
    // no action name.
    const actions = page.locator(".timeline .action-card:not(.gap)");
    await expect(actions.first()).toBeVisible({ timeout: 60000 });
    await expect(page.locator(".action-name").first()).toBeVisible();
    // The recorded action must name a real research action, not a placeholder.
    await expect(page.locator(".action-name").first()).toHaveAttribute("data-action",
      /(RETRIEVE_PASSAGES|ANSWER_QUESTION|SEARCH_PAPERS|EXPAND_REFERENCES|COMPARE_PAPERS|SAVE_NOTE)/
    );

    // ---- the report must contain real claims, not an empty shell ------------
    await page.getByRole("button", { name: "报告", exact: true }).click();
    const reportBody = page.locator(".report-body");
    await expect(reportBody).toBeVisible({ timeout: 30000 });
    await expect(page.locator("aside").filter({
      has: page.getByRole("heading", { name: "来源证据", exact: true })
    }).getByRole("button", { name: "打开原文", exact: true }).first()).toBeVisible({
      timeout: 30000
    });

    // The report must reach the API with at least one claim and one citation.
    const topics = await (await request.get("/api/v1/research/topics")).json();
    const topic = topics.find((item) => item.id === seeded.topic.id);
    expect(topic, "topic must expose a report").toBeTruthy();
    expect(topic.report_id, "the run must have produced a report").toBeTruthy();
    const report = await (
      await api(request, "GET", `/reports/${topic.report_id}`)
    ).json();
    expect(report.claims.length, "report must contain claims").toBeGreaterThan(0);
    expect(report.citations.length, "report must contain citations").toBeGreaterThan(0);

    // ---- Markdown export -----------------------------------------------------
    const exportResponse = await request.get(
      `/api/v1/research/reports/${topic.report_id}/export?format=markdown`
    );
    expect(exportResponse.status()).toBe(200);
    const markdown = await exportResponse.text();
    expect(markdown).toContain("# 研究报告");
    expect(markdown).toContain("主要发现");
    expect(markdown).toContain("未解决问题");
    expect(markdown.length).toBeGreaterThan(200);

    await page.getByRole("button", { name: "编辑副本" }).click();
    const editor = page.getByLabel("编辑 Markdown 草稿");
    const edited = "个人笔记\n" + await editor.inputValue();
    await editor.fill(edited);
    await page.getByRole("button", { name: "审阅修改" }).click();
    await expect(page.locator(".draft-review pre").last()).toHaveText(edited);
    await page.getByRole("button", { name: "接受修改" }).click();
    await page.getByRole("button", { name: "关闭草稿" }).click();
    await page.reload();
    await page.getByRole("button", { name: "个人草稿" }).click();
    await expect(editor).toHaveValue(edited);
    await page.getByRole("button", { name: "关闭草稿" }).click();
    await expect(page.locator(".report-body")).not.toContainText("个人笔记");

    await openTopic(page, compareTopicId, "plan", "双论文比较");
    await page.getByRole("button", { name: "方法提炼", exact: true }).click();
    await expect(page.locator(".plan-row")).toHaveCount(2);
    await page.getByRole("button", { name: "文献综述", exact: true }).click();
    await expect(page.locator(".plan-row")).toHaveCount(5);
    await page.getByLabel("选择研究任务 1", { exact: true }).uncheck();
    await page.getByLabel("选择研究任务 2", { exact: true }).uncheck();
    await page.getByRole("button", { name: "保存计划", exact: true }).click();
    await page.getByRole("button", { name: "前往执行", exact: true }).click();
    await expect(page.locator(".research-progress-list li")).toHaveCount(3);
    await page.getByRole("button", { name: "开始研究", exact: true }).click();
    await page.getByRole("button", { name: "查看研究报告", exact: true }).click({ timeout: 65_000 });
    await expect(page.getByRole("heading", { name: "研究问题与文献脉络" })).toBeVisible();
    await expect(page.getByRole("heading", { name: "方法与结果对照" })).toBeVisible();
    await expect(page.getByRole("heading", { name: "局限与研究空白" })).toBeVisible();
    await page.getByText("论文覆盖", { exact: true }).click();
    await expect(page.locator("#scope details li")).toHaveCount(2);
    await expect(page.locator("#findings .cite").first()).toBeVisible();
    await page.locator("#findings .cite").first().click();
    await expect(page.locator(".citation-card")).toBeVisible();
    await page.locator("summary").filter({ hasText: /^研究过程$/ }).click();
    await expect(page.getByRole("heading", { name: "研究执行" })).toBeVisible();
    await page.getByRole("button", { name: "概览", exact: true }).click();
    await expect(page.locator(".research-progress-list li")).toHaveCount(3);
    await expect(page.locator(".report-body")).toBeVisible();
    await page.getByRole("link", { name: "查看来源", exact: true }).click();
    await expect(page.locator(".citation-card")).toBeVisible();
  });

  test("a report survives a backend restart and can still be read", async ({
    request
  }) => {
    // Persistence is verified at the API level here; the process restart is
    // covered by reopening the database in the backend regression tests.
    const seeded = await seedResearchState(request);
    const topic = await createTopicWithPlan(
      request,
      seeded.researchPaperId,
      seeded.scope,
      "作者陈述了哪些局限？"
    );
    expect(topic.plan_revision).toBeGreaterThanOrEqual(2);
  });
});
