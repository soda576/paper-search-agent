import { expect, test } from "@playwright/test";
import { api, openTopic, seedResearchState, waitForJob } from "./research-fixtures.js";

test("manual add, delete, re-add, goal save, refresh and execute", async ({ page, request }) => {
  const seeded = await seedResearchState(request);
  const response = await api(request, "POST", "/topics", {
    title: "手动计划入口验收", goal: "原目标", paper_ids: [seeded.researchPaperId], scope: seeded.scope
  });
  const topic = await response.json();
  await openTopic(page, topic.id, "plan", topic.title);
  await page.getByLabel("添加子问题").fill("临时问题");
  await page.getByRole("button", { name: "添加", exact: true }).click();
  await page.getByLabel("删除研究任务 1").click();
  await page.getByLabel("添加子问题").fill("这篇论文如何减少没有依据的回答？");
  await page.getByRole("button", { name: "添加", exact: true }).click();
  await page.getByLabel("研究目标").fill("核对论文证据约束机制");
  await page.getByRole("button", { name: "保存计划", exact: true }).click();
  await expect(page.getByText(/计划已保存为版本/)).toBeVisible();
  const saved = await (await api(request, "GET", `/topics/${topic.id}`)).json();
  expect(saved.goal).toBe("核对论文证据约束机制");
  expect(saved.plan.tasks[0].id).toMatch(/^[0-9a-f-]{36}$/);
  await openTopic(page, topic.id, "plan", topic.title);
  await expect(page.getByLabel("研究目标")).toHaveValue(saved.goal);
  await expect(page.locator(".plan-row")).toHaveCount(1);
  await page.getByRole("button", { name: "执行", exact: true }).click();
  const startedResponse = page.waitForResponse((response) =>
    response.request().method() === "POST" && response.url().endsWith(`/topics/${topic.id}/runs`));
  await page.getByRole("button", { name: "开始研究", exact: true }).click();
  const started = await (await startedResponse).json();
  await expect(page.locator(".timeline .action-name").first()).toBeVisible({ timeout: 60000 });
  const finished = await waitForJob(request, started.job.id, 60000);
  expect(["COMPLETED", "PARTIAL"]).toContain(finished.state);
});


test("edited goal reaches the draft and its new revision can be saved", async ({ page, request }) => {
  const seeded = await seedResearchState(request);
  const response = await api(request, "POST", "/topics", {
    title: "目标生成入口验收", goal: "旧目标", paper_ids: [seeded.researchPaperId], scope: seeded.scope
  });
  const topic = await response.json();
  await openTopic(page, topic.id, "plan", topic.title);
  await page.getByLabel("研究目标").fill("这篇论文如何减少没有依据的回答？");
  await page.getByRole("button", { name: "生成计划草案", exact: true }).click();
  await expect(page.locator(".plan-question")).toHaveText("这篇论文如何减少没有依据的回答？", { timeout: 30000 });
  await expect(page.getByLabel("研究目标")).toHaveValue("这篇论文如何减少没有依据的回答？");
  await page.getByRole("button", { name: "保存计划", exact: true }).click();
  await expect(page.getByText(/计划已保存为版本/)).toBeVisible();
  await openTopic(page, topic.id, "plan", topic.title);
  await expect(page.getByLabel("研究目标")).toHaveValue("这篇论文如何减少没有依据的回答？");
  const saved = await (await api(request, "GET", `/topics/${topic.id}`)).json();
  expect(saved.plan_revision).toBe(3);
});
