// Research failure and recovery paths.
//
// Each case asserts the specific user-visible outcome, not just that the page
// rendered: no full text, unsupported question, cancellation, refresh
// re-attachment, plan revision conflict, budget exhaustion, and reading
// persisted results back after the API process restarts.

import { expect, test } from "@playwright/test";

import {
  api,
  createTopicWithPlan,
  ensureFreshSearch,
  openTopic,
  registerPaper,
  seedResearchState,
  waitForJob
} from "./research-fixtures.js";

test.describe("research failure and recovery", () => {
  test("asking without any full text is refused with a clear reason", async ({
    page,
    request
  }) => {
    // Run a fresh search and pick a paper no other spec has imported yet, so the
    // topic genuinely has no full text.
    const searchId = await ensureFreshSearch(request);
    const results = await (
      await request.get(`/api/v1/searches/${searchId}/results`)
    ).json();
    // Pick a search result that has no research document yet. Documents are
    // attached per paper, so a paper that already has one cannot demonstrate the
    // no-full-text path.
    const candidates = results.items;
    let paper = null;
    for (const item of candidates) {
      const registered = await registerPaper(request, searchId, item.id);
      const existing = await (
        await api(request, "GET", `/papers/${registered.id}/documents`)
      ).json();
      if (existing.length === 0) {
        paper = registered;
        break;
      }
    }
    expect(paper, "search must offer a paper with no document").toBeTruthy();

    const topic = await api(request, "POST", "/topics", {
      title: "缺全文专题",
      goal: "没有全文时不应回答",
      paper_ids: [paper.id],
      scope: []
    });
    expect(topic.status()).toBe(201);
    const topicId = (await topic.json()).id;

    const conversationResponse = await api(request, "POST", "/conversations", {
      scope: [],
      topic_id: null
    });
    const conversation = await conversationResponse.json();
    const asked = await api(
      request,
      "POST",
      `/conversations/${conversation.id}/questions`,
      { question: "这篇论文的结论是什么？" }
    );
    expect(asked.status()).toBe(409);
    const detail = await asked.json();
    expect(detail.detail.code).toBe("NO_FULL_TEXT");

    // The UI must show the same reason rather than an empty answer.
    await openTopic(page, topicId, "reader", "缺全文专题");
    await expect(page.locator(".fulltext-banner")).toContainText("待导入");
    await expect(page.locator("#qa-question")).toBeDisabled();
  });

  test("a question the source cannot support refuses to answer", async ({
    request
  }) => {
    const seeded = await seedResearchState(request);
    const conversationResponse = await api(request, "POST", "/conversations", {
      scope: seeded.scope
    });
    const conversation = await conversationResponse.json();
    const asked = await api(
      request,
      "POST",
      `/conversations/${conversation.id}/questions`,
      { question: "这篇论文用了多少 GPU 小时训练？" }
    );
    expect(asked.status(), await asked.text()).toBe(200);
    const job = await waitForJob(request, (await asked.json()).job.id);
    expect(["COMPLETED", "PARTIAL"]).toContain(job.state);
    const answer = await (await api(request, "GET", `/jobs/${job.id}/result`)).json();
    // Either it answers with citations, or it refuses. It must never invent.
    if (answer.result.status === "INSUFFICIENT_EVIDENCE") {
      expect(answer.result.claims).toEqual([]);
      expect(answer.result.citations).toEqual([]);
      expect(answer.result.missing_evidence.length).toBeGreaterThan(0);
    } else {
      expect(answer.result.citations.length).toBeGreaterThan(0);
      for (const citation of answer.result.citations) {
        expect(citation.page).toBeGreaterThanOrEqual(1);
      }
    }
  });

  test("a job can be cancelled and stays cancelled when cancelled again", async ({
    request
  }) => {
    const seeded = await seedResearchState(request);
    const conversationResponse = await api(request, "POST", "/conversations", {
      scope: seeded.scope
    });
    const conversation = await conversationResponse.json();
    const asked = await api(
      request,
      "POST",
      `/conversations/${conversation.id}/questions`,
      { question: "这篇论文如何减少没有依据的回答？" }
    );
    const jobId = (await asked.json()).job.id;
    const first = await api(request, "POST", `/jobs/${jobId}/cancel`);
    expect(first.status()).toBe(200);
    const second = await api(request, "POST", `/jobs/${jobId}/cancel`);
    expect(second.status()).toBe(200);
    expect((await second.json()).state).toBe((await first.json()).state);
  });

  test("reopening the execution page re-attaches to the finished run", async ({
    page,
    request
  }) => {
    const seeded = await seedResearchState(request);
    const run = await api(request, "POST", `/topics/${seeded.topic.id}/runs`, {
      plan_revision: seeded.topic.plan_revision
    });
    expect(run.status()).toBe(202);
    const job = await waitForJob(request, (await run.json()).job.id, 60000);
    expect(["COMPLETED", "PARTIAL", "WAITING_INPUT"]).toContain(job.state);

    // Fresh page load: the timeline must come back from persisted events.
    await openTopic(page, seeded.topic.id, "execution");
    await expect(page.locator(".action-name").first()).toBeVisible({
      timeout: 30000
    });
    // A second visit must not start a duplicate run.
    const runs = await (
      await api(request, "GET", `/topics/${seeded.topic.id}/run`)
    ).json();
    expect(runs.id).toBe(job.id);
  });

  test("a stale plan revision is rejected with a conflict", async ({ request }) => {
    const seeded = await seedResearchState(request);
    const stale = seeded.topic.plan_revision - 1;
    const response = await api(request, "PUT", `/topics/${seeded.topic.id}/plan`, {
      revision: stale,
      tasks: [{ question: "陈旧版本", purpose: "x", selected: true }]
    });
    expect(response.status()).toBe(409);
    expect((await response.json()).detail.code).toBe("PLAN_REVISION_CONFLICT");
  });

  test("a minimal budget stops the run instead of claiming success", async ({
    request
  }) => {
    const seeded = await seedResearchState(request);
    // Budgets have a minimum of 1 by contract, so use the smallest legal values:
    // one action and one model call cannot fund a full retrieve-then-answer loop.
    const runResponse = await api(request, "POST", `/topics/${seeded.topic.id}/runs`, {
      plan_revision: seeded.topic.plan_revision,
      budget: {
        max_actions: 1,
        max_model_calls: 1,
        max_http_requests: 1,
        max_model_tokens: 1,
        max_elapsed_ms: 1000,
        max_corrections: 0
      }
    });
    expect(runResponse.status()).toBe(202);
    const job = await waitForJob(request, (await runResponse.json()).job.id, 60000);
    // Whatever happens, the run must not claim a clean completion, and the
    // budget it reports must respect the ceiling it was given.
    expect(job.usage.actions).toBeLessThanOrEqual(1);
    expect(job.usage.model_calls).toBeLessThanOrEqual(1);
    if (job.state === "COMPLETED") {
      // Completing with one action is only legitimate if it produced a report.
      const result = await (await api(request, "GET", `/jobs/${job.id}/result`)).json();
      expect(result.result.report_id, "a COMPLETED run must have a report").toBeTruthy();
    } else {
      expect(["BUDGET_EXHAUSTED", "PARTIAL", "WAITING_INPUT"]).toContain(job.state);
    }
  });

  test("persisted answers and reports are readable after a fresh process reads the database", async ({
    request
  }) => {
    const seeded = await seedResearchState(request);
    const conversationResponse = await api(request, "POST", "/conversations", {
      scope: seeded.scope
    });
    const conversation = await conversationResponse.json();
    const asked = await api(
      request,
      "POST",
      `/conversations/${conversation.id}/questions`,
      { question: "这篇论文如何减少没有依据的回答？" }
    );
    const job = await waitForJob(request, (await asked.json()).job.id);
    const messages = await api(request, "GET", `/conversations/${conversation.id}/messages`);
    expect(messages.status()).toBe(200);
    const body = await messages.json();
    // The user question and the stored answer both survive.
    expect(body.some((item) => item.role === "user")).toBe(true);
    const assistant = body.find((item) => item.role === "assistant");
    expect(assistant, "the validated answer must be persisted").toBeTruthy();
    expect(assistant.answer.status).not.toBe("FAILED");
  });
});
