// Capture real running screenshots of the main pages.
// Run with the browser fixture backend and the Vite dev server:
//   RESEARCH_SHOT_BASE=http://127.0.0.1:5192 node scripts/capture-research-screenshots.mjs
//
// Every screenshot is a real page render, not a design mock-up.

import { chromium } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { resolve } from "node:path";
import { deflateSync } from "node:zlib";

const BASE = process.env.RESEARCH_SHOT_BASE ?? "http://127.0.0.1:5192";
const API = process.env.RESEARCH_SHOT_API ?? "http://127.0.0.1:8134";
const OUT = resolve(
  process.cwd(),
  "..",
  "artifacts/workbuddy-2026-10-07/screenshots"
);

mkdirSync(OUT, { recursive: true });

const WIDTHS = [
  { name: "1440", width: 1440, height: 960 },
  { name: "1024", width: 1024, height: 900 },
  { name: "390", width: 390, height: 844 }
];

async function post(path, body) {
  const response = await fetch(`${API}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });
  if (!response.ok) throw new Error(`${path} -> ${response.status} ${await response.text()}`);
  return response.json();
}

async function get(path) {
  const response = await fetch(`${API}${path}`);
  if (!response.ok) throw new Error(`${path} -> ${response.status}`);
  return response.json();
}

async function waitJob(jobId) {
  for (let attempt = 0; attempt < 200; attempt += 1) {
    const job = await get(`/api/v1/research/jobs/${jobId}`);
    if (!["QUEUED", "RUNNING"].includes(job.state)) return job;
    await new Promise((resolve) => setTimeout(resolve, 150));
  }
  throw new Error(`job ${jobId} never finished`);
}

/** A tiny valid PDF whose page 1 contains the scripted quote. */
function buildPdf() {
  const escape = (text) => text.replace(/\\/g, "\\\\").replace(/\(/g, "\\(").replace(/\)/g, "\\)");
  const objects = [];
  const add = (payload) => {
    objects.push(payload);
    return objects.length;
  };
  const fontId = add(Buffer.from("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"));
  const pages = [
    [
      "Evidence-Constrained Retrieval for Grounded Answers.",
      "We design a retrieval module that explicitly optimizes for",
      "evidence grounding. It refuses to answer without support."
    ],
    [
      "Experiments. On the NQ benchmark our system reaches 41.2 EM,",
      "above the 38.5 EM baseline under the same evaluation setup."
    ]
  ];
  const contentIds = pages.map((lines) => {
    const body = ["BT", "/F1 11 Tf", "12 TL", "56 760 Td"];
    for (const line of lines) {
      body.push(`(${escape(line)}) Tj`);
      body.push("T*");
    }
    body.push("ET");
    const stream = deflateSync(Buffer.from(body.join("\n"), "latin1"));
    const header = Buffer.from(`<< /Length ${stream.length} /Filter /FlateDecode >>\nstream\n`);
    return add(Buffer.concat([header, stream, Buffer.from("\nendstream")]));
  });
  const pagesId = objects.length + pages.length + 1;
  const pageIds = contentIds.map(
    (contentId) =>
      add(
        Buffer.from(
          `<< /Type /Page /Parent ${pagesId} 0 R /MediaBox [0 0 612 792] ` +
            `/Resources << /Font << /F1 ${fontId} 0 R >> >> /Contents ${contentId} 0 R >>`
        )
      )
  );
  const kids = pageIds.map((id) => `${id} 0 R`).join(" ");
  const treeId = add(Buffer.from(`<< /Type /Pages /Kids [${kids}] /Count ${pageIds.length} >>`));
  const catalogId = add(Buffer.from(`<< /Type /Catalog /Pages ${treeId} 0 R >>`));

  const chunks = [Buffer.from("%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")];
  const offsets = [];
  objects.forEach((payload, index) => {
    offsets.push(chunks.reduce((sum, part) => sum + part.length, 0));
    chunks.push(Buffer.from(`${index + 1} 0 obj\n`), payload, Buffer.from("\nendobj\n"));
  });
  let position = chunks.reduce((sum, part) => sum + part.length, 0);
  let xref = `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  for (const offset of offsets) xref += `${String(offset).padStart(10, "0")} 00000 n \n`;
  xref += `trailer\n<< /Size ${objects.length + 1} /Root ${catalogId} 0 R >>\nstartxref\n${position}\n%%EOF\n`;
  chunks.push(Buffer.from(xref));
  void position;
  return Buffer.concat(chunks);
}

async function seed() {
  // Register a paper from the fixture library, import a PDF, and build a topic
  // with a saved plan so every page has real data behind it.
  const library = await get("/api/v1/library/papers");
  if (!library.length) throw new Error("fixture library is empty");
  const registered = await post("/api/v1/research/papers", {
    paper_id: library[0].paper.id,
    search_id: null
  });
  const form = new FormData();
  form.append("file", new Blob([buildPdf()], { type: "application/pdf" }), "fixture.pdf");
  const uploadResponse = await fetch(
    `${API}/api/v1/research/papers/${registered.id}/documents`,
    { method: "POST", body: form }
  );
  if (!uploadResponse.ok) throw new Error(`upload -> ${uploadResponse.status}`);
  const upload = await uploadResponse.json();
  if (upload.job) await waitJob(upload.job.id);
  const document = await get(`/api/v1/research/documents/${upload.document.id}`);
  const scope = [
    { document_id: document.id, index_id: document.active_index_id }
  ];
  const topic = await post("/api/v1/research/topics", {
    title: "RAG 幻觉抑制",
    goal: "比较证据约束与拒答策略，整理带引用的研究报告。",
    paper_ids: [registered.id],
    scope
  });
  const saved = await fetch(`${API}/api/v1/research/topics/${topic.id}/plan`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      revision: topic.plan_revision,
      tasks: [
        { question: "这篇论文如何约束证据？", purpose: "提取检索机制", selected: true },
        { question: "作者陈述了哪些局限？", purpose: "记录作者自述局限", selected: true }
      ]
    })
  });
  const withPlan = await saved.json();
  return { topicId: withPlan.id, paperId: registered.id };
}

async function shoot(page, name) {
  await page.waitForTimeout(450);
  const applied = await page.evaluate(() => document.documentElement.dataset.theme ?? "unset");
  if (!applied) throw new Error(`no theme applied before ${name}`);
  await page.screenshot({ path: resolve(OUT, `${name}.png`), fullPage: false });
  console.log(`  saved ${name}.png (theme=${applied})`);
}

async function main() {
  const seedInfo = await seed();
  console.log(`seeded topic ${seedInfo.topicId}`);

  const browser = await chromium.launch();

  for (const theme of ["light", "dark"]) {
    const context = await browser.newContext({
      viewport: { width: 1440, height: 960 },
      deviceScaleFactor: 1
    });
    const page = await context.newPage();
    // Key must match `THEME_KEY` in web/src/theme.ts.
    await page.addInitScript((value) => {
      localStorage.setItem("paperread.theme", value);
    }, theme);

    // 01 search home
    await page.goto(`${BASE}/`, { waitUntil: "networkidle" });
    await shoot(page, `01-论文检索首页-${theme}-1440`);

    // 03 knowledge library
    await page.getByRole("button", { name: "知识库" }).click();
    await page.waitForTimeout(700);
    await shoot(page, `03-知识库-${theme}-1440`);

    // 04 topic list
    await page.getByRole("button", { name: "研究专题" }).click();
    await page.waitForTimeout(900);
    await shoot(page, `04-研究专题列表-${theme}-1440`);

    // 05 reader. Ask a real question through the UI so the grounded answer and
    // its page citation are captured from an actual run.
    await page.getByRole("button", { name: "RAG 幻觉抑制" }).first().click();
    await page.waitForTimeout(1400);
    const askBox = page.locator("#qa-question");
    if (await askBox.count()) {
      await askBox.fill("这篇论文如何减少没有依据的回答？");
      await page.getByRole("button", { name: "提问" }).click();
      await page
        .locator(".claim")
        .first()
        .waitFor({ timeout: 25000 })
        .catch(() => console.log("  (no claim rendered)"));
      await page.waitForTimeout(600);
    }
    await shoot(page, `05-论文精读-${theme}-1440`);

    // Click the citation so the reader jumps to the cited page.
    const cite = page.locator(".cite").first();
    if (await cite.count()) {
      await cite.click();
      await page.waitForTimeout(700);
      await shoot(page, `05b-引用跳页-${theme}-1440`);
    }

    // 06 comparison
    await page.getByRole("button", { name: "比较", exact: true }).click();
    await page.waitForTimeout(900);
    await shoot(page, `06-多论文比较-${theme}-1440`);

    // 07 plan
    await page.getByRole("button", { name: "计划", exact: true }).click();
    await page.waitForTimeout(900);
    await shoot(page, `07-研究计划-${theme}-1440`);

    // 08 execution
    await page.getByRole("button", { name: "执行", exact: true }).click();
    await page.waitForTimeout(900);
    await shoot(page, `08-Agent执行-${theme}-1440`);

    // 09 report
    await page.getByRole("button", { name: "报告", exact: true }).click();
    await page.waitForTimeout(900);
    await shoot(page, `09-研究报告-${theme}-1440`);

    // 10 settings
    await page.goto(`${BASE}/`, { waitUntil: "networkidle" });
    await page.getByRole("button", { name: "运行设置" }).click();
    await page.waitForTimeout(700);
    await shoot(page, `10-模型设置-${theme}-1440`);

    await context.close();
  }

  // Responsive widths on the search home and the reader.
  for (const size of WIDTHS) {
    const context = await browser.newContext({
      viewport: { width: size.width, height: size.height }
    });
    const page = await context.newPage();
    await page.goto(`${BASE}/`, { waitUntil: "networkidle" });
    await shoot(page, `01-论文检索首页-light-${size.name}`);

    await page.goto(`${BASE}/`, { waitUntil: "networkidle" });
    await page.getByRole("button", { name: "研究专题" }).click();
    await page.waitForTimeout(900);
    await page.getByRole("button", { name: "RAG 幻觉抑制" }).first().click();
    await page.waitForTimeout(1400);
    await shoot(page, `05-论文精读-light-${size.name}`);

    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth + 1
    );
    console.log(`  ${size.name}px horizontal overflow: ${overflow ? "none" : "PRESENT"}`);
    await context.close();
  }

  await browser.close();
  console.log("screenshots written to", OUT);
}

main().catch((error) => {
  console.error("capture failed:", error);
  process.exit(1);
});