// Shared setup for the research E2E specs.
//
// Provisions real research state through the real API: a registered paper, an
// imported and indexed PDF, and a topic. Nothing is stubbed in the browser; the
// deterministic model lives in the backend fixture.

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect } from "@playwright/test";

const FIXTURES = resolve(process.cwd(), "..", "tests", "research", "data");

export const PAPER_A_PDF = resolve(FIXTURES, "a.pdf");
export const PAPER_B_PDF = resolve(FIXTURES, "b.pdf");

export async function api(request, method, path, body) {
  const response = await request.fetch(`${"/api/v1/research"}${path}`, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    data: body
  });
  return response;
}

/** Register a search-result paper into the research store. */
export async function registerPaper(request, searchId, paperId) {
  const response = await api(request, "POST", "/papers", {
    paper_id: paperId,
    search_id: searchId
  });
  expect(response.status(), await response.text()).toBe(201);
  return response.json();
}

/** Upload a PDF and wait for the ingest job to finish. */
export async function uploadPdf(request, paperId, pdfPath, filename) {
  const bytes = readFileSync(pdfPath);
  const response = await request.post(
    `/api/v1/research/papers/${paperId}/documents`,
    {
      multipart: {
        file: {
          name: filename,
          mimeType: "application/pdf",
          buffer: bytes
        }
      }
    }
  );
  expect(response.status(), await response.text()).toBe(200);
  const body = await response.json();
  if (body.job) await waitForJob(request, body.job.id);
  const document = await (
    await api(request, "GET", `/documents/${body.document.id}`)
  ).json();
  return document;
}

export async function waitForJob(request, jobId, timeoutMs = 30000) {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const job = await (await api(request, "GET", `/jobs/${jobId}`)).json();
    if (!["QUEUED", "RUNNING"].includes(job.state)) return job;
    if (Date.now() > deadline) throw new Error(`job ${jobId} stuck in ${job.state}`);
    await new Promise((r) => setTimeout(r, 150));
  }
}

/** Create a topic with one saved plan task, ready to run. */
export async function createTopicWithPlan(request, paperId, scope, question) {
  const created = await api(request, "POST", "/topics", {
    title: "证据约束检索",
    goal: question,
    paper_ids: [paperId],
    scope
  });
  expect(created.status(), await created.text()).toBe(201);
  const topic = await created.json();
  const saved = await api(request, "PUT", `/topics/${topic.id}/plan`, {
    revision: topic.plan_revision,
    tasks: [{ question, purpose: "核对证据约束机制", selected: true }]
  });
  expect(saved.status(), await saved.text()).toBe(200);
  return saved.json();
}

/** Ensure a completed search exists and return it. */
export async function ensureSearch(request) {
  const existing = await (await request.get("/api/v1/searches")).json();
  if (existing.length) return existing[0];
  const created = await request.post("/api/v1/search-jobs", {
    data: { query: "图注意力机制", top_k: 5 }
  });
  expect(created.status(), await created.text()).toBe(202);
  const jobId = (await created.json()).id;
  for (let attempt = 0; attempt < 120; attempt += 1) {
    const job = await (await request.get(`/api/v1/search-jobs/${jobId}`)).json();
    if (["completed", "failed"].includes(job.status)) {
      expect(job.status, "fixture search must complete").toBe("completed");
      return job.search_id;
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error("fixture search did not finish");
}

/** Always run a new search and return its id, so results are known to exist. */
export async function ensureFreshSearch(request) {
  const created = await request.post("/api/v1/search-jobs", {
    data: { query: "图注意力机制", top_k: 5 }
  });
  expect(created.status(), await created.text()).toBe(202);
  const jobId = (await created.json()).id;
  for (let attempt = 0; attempt < 120; attempt += 1) {
    const job = await (await request.get(`/api/v1/search-jobs/${jobId}`)).json();
    if (["completed", "failed"].includes(job.status)) {
      expect(job.status, "fixture search must complete").toBe("completed");
      return job.search_id;
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error("fixture search did not finish");
}

/** Full offline setup: one library paper, indexed PDF, planned topic. */
export async function seedResearchState(request) {
  // The fixture library is seeded by running a search; do it here so this spec
  // does not depend on the order specs execute in.
  let library = await (await request.get("/api/v1/library/papers")).json();
  if (!library.length) {
    const created = await request.post("/api/v1/search-jobs", {
      data: { query: "图注意力机制", top_k: 5 }
    });
    expect(created.status(), await created.text()).toBe(202);
    const jobId = (await created.json()).id;
    let searchId = null;
    for (let attempt = 0; attempt < 120; attempt += 1) {
      const job = await (await request.get(`/api/v1/search-jobs/${jobId}`)).json();
      if (["completed", "failed"].includes(job.status)) {
        searchId = job.search_id;
        break;
      }
      await new Promise((r) => setTimeout(r, 150));
    }
    expect(searchId, "fixture search must complete").toBeTruthy();
    const items = (
      await (await request.get(`/api/v1/searches/${searchId}/results`)).json()
    ).items;
    const add = await request.post("/api/v1/library/papers", {
      data: { search_id: searchId, paper_id: items[0].id }
    });
    expect(add.status()).toBe(201);
    library = await (await request.get("/api/v1/library/papers")).json();
  }

  const paperId = library[0].paper.id;
  const searchId = library[0].search_id ?? null;
  const researchPaper = await registerPaper(request, searchId, paperId);
  const document = await uploadPdf(
    request,
    researchPaper.id,
    PAPER_A_PDF,
    "a.pdf"
  );
  if (document.status !== "READY") {
    throw new Error(`document not ready: ${document.status} ${document.error_code}`);
  }
  const scope = [
    { document_id: document.id, index_id: document.active_index_id }
  ];
  const question = "这篇论文如何减少没有依据的回答？";
  const topic = await createTopicWithPlan(request, researchPaper.id, scope, question);
  return { paperId, researchPaperId: researchPaper.id, document, scope, topic, question };
}

// The workspace tabs are labelled in Chinese; specs may use either name.
const SECTION_LABEL = {
  reader: "精读",
  comparison: "比较",
  plan: "计划",
  execution: "执行",
  report: "报告"
};

/** Open a topic by its visible title and land on the requested section. */
export async function openTopic(page, topicId, section = "reader", title = "证据约束检索") {
  await page.goto("/");
  await page.getByRole("button", { name: "研究成果", exact: true }).click();
  const row = page.getByRole("button", { name: title, exact: true }).first();
  await expect(row).toBeVisible();
  await row.click();
  await expect(page.getByRole("heading", { name: title })).toBeVisible();
  await page.getByLabel("研究工具", { exact: true }).click();
  const label = SECTION_LABEL[section] ?? section;
  await page.getByRole("navigation", { name: "专题导航" }).getByRole("button", { name: label, exact: true }).click();
}

/** Assert the rendered PDF really shows the expected text on the target page. */
export async function expectPdfShowsText(page, expected) {
  const frame = page.locator("iframe.pdf-frame");
  await expect(frame).toBeVisible();
  const src = await frame.getAttribute("src");
  expect(src, "PDF frame must point at the stored document").toMatch(
    /\/documents\/[0-9a-f-]+\/file/
  );
  expect(src, "PDF frame must request the cited page").toContain("#page=");

  // Read the served PDF bytes and confirm the text is really in that document.
  const documentId = src.match(/documents\/([0-9a-f-]+)\/file/)[1];
  const response = await page.request.get(
    `/api/v1/research/documents/${documentId}/file`
  );
  expect(response.status()).toBe(200);
  const body = await response.text();
  expect(
    body.startsWith("%PDF"),
    "served document must be a real PDF, not an empty placeholder"
  ).toBe(true);
  expect(body.length, "served PDF must have content").toBeGreaterThan(500);

  const pageNumber = Number(src.match(/#page=(\d+)/)[1]);
  const pageText = await (
    await page.request.get(
      `/api/v1/research/documents/${documentId}/pages/${pageNumber}`
    )
  ).json();
  // Compare with whitespace collapsed: the PDF wraps lines mid-sentence, so the
  // page text contains "retrieval\nmodule" where the sentence has a space.
  const collapse = (value) => value.replace(/\s+/g, " ").trim();
  expect(
    collapse(pageText.normalized_text),
    `page ${pageNumber} must contain the expected source text`
  ).toContain(collapse(expected));
  return { documentId, pageNumber };
}
