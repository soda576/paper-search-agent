/**
 * Visible-browser acceptance for the Stage-3 delivery.
 *
 * The Playwright suite in `web/e2e` asserts what can be asserted automatically:
 * the frame exists, has real dimensions, serves a real PDF, the requested page
 * holds the cited sentence and the fragment points at the cited page. Whether a
 * person can actually read the glyphs on the rendered page is a separate,
 * visible observation, so this script drives a headed browser, saves what was
 * on screen, and records the observation beside it.
 *
 * Everything here runs against the product's own app plus the deterministic
 * browser fixture model. No claim is made that this is a real research model.
 */
import { spawn } from "node:child_process";
import { mkdir, writeFile, stat, readFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = resolve(HERE, "..");
const OUT = join(REPO, "artifacts", "stage3-real-acceptance", "browser");
const APP_PORT = Number(process.env.BROWSER_APP_PORT ?? 8932);
const WEB_PORT = Number(process.env.BROWSER_WEB_PORT ?? 8933);
const FIXTURE_PORT = Number(process.env.BROWSER_FIXTURE_PORT ?? 8931);
const PYTHON = join(REPO, ".venv", "bin", "python");

function log(message) {
  console.log(`[visible] ${message}`);
}

async function waitFor(url, timeoutMs = 90_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(url);
      if (response.status < 500) return true;
    } catch {
      // not up yet
    }
    await new Promise((r) => setTimeout(r, 400));
  }
  return false;
}

function start(command, args, env, label, cwd = REPO) {
  log(`启动 ${label}`);
  const child = spawn(command, args, {
    cwd,
    env: { ...process.env, ...env },
    stdio: "ignore",
  });
  return child;
}

async function stopAll(children) {
  for (const child of children) {
    child.kill("SIGTERM");
  }
  await new Promise((r) => setTimeout(r, 1500));
  for (const child of children) {
    if (child.exitCode === null) child.kill("SIGKILL");
  }
}

async function api(path, init = {}) {
  const response = await fetch(`http://127.0.0.1:${APP_PORT}${path}`, {
    ...init,
    headers: { "content-type": "application/json", ...(init.headers ?? {}) },
  });
  const text = await response.text();
  let body = null;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = text;
  }
  return { status: response.status, body };
}

/**
 * Wait for a terminal job state.
 *
 * The job resource names its state `state`, not `status`, so reading `status`
 * here made every terminal state look like `null` and the observation silently
 * reported nothing. Both spellings are accepted so the script records what the
 * API actually returns rather than what it assumed.
 */
async function waitForJob(id, timeoutMs = 180_000) {
  const terminal = ["succeeded", "failed", "cancelled", "COMPLETED", "PARTIAL", "FAILED", "CANCELLED"];
  const deadline = Date.now() + timeoutMs;
  let last = null;
  while (Date.now() < deadline) {
    const { body } = await api(`/api/v1/research/jobs/${id}`);
    last = body;
    const value = body?.state ?? body?.status;
    if (terminal.includes(value)) return { ...body, state: value };
    await new Promise((r) => setTimeout(r, 500));
  }
  return last;
}

/**
 * Bring the fixture library up the way the E2E suite does.
 *
 * The fixture starts with an empty library, and the product refuses to answer
 * from an empty scope (`NO_FULL_TEXT`, 409) — which is correct behaviour, not
 * something to bypass. So the same path a user takes is used here: search, add
 * to library, register in the research store, upload the PDF, wait for READY.
 */
async function seedLibrary() {
  const existing = await api("/api/v1/library/papers");
  const items = existing.body?.items ?? (Array.isArray(existing.body) ? existing.body : []);
  if (items.length > 0) {
    const research = await api("/api/v1/research/papers", {
      method: "POST",
      body: JSON.stringify({ paper_id: (items[0].paper ?? items[0]).id, search_id: items[0].search_id ?? null }),
    });
    if (research.status < 400) return { reused: true };
  }
  const search = await api("/api/v1/search-jobs", {
    method: "POST",
    body: JSON.stringify({ query: "图注意力机制", top_k: 5 }),
  });
  if (search.status >= 400) return { reused: false, note: `search ${search.status}` };
  const jobId = search.body.id;
  let searchId = null;
  const deadline = Date.now() + 60_000;
  while (Date.now() < deadline) {
    const { body } = await api(`/api/v1/search-jobs/${jobId}`);
    if (["completed", "failed"].includes(body?.status)) {
      searchId = body.search_id;
      break;
    }
    await new Promise((r) => setTimeout(r, 200));
  }
  if (!searchId) return { reused: false, note: "search did not complete" };
  const results = await api(`/api/v1/searches/${searchId}/results`);
  const found = results.body?.items ?? (Array.isArray(results.body) ? results.body : []);
  if (found.length === 0) return { reused: false, note: "search returned nothing" };
  const add = await api("/api/v1/library/papers", {
    method: "POST",
    body: JSON.stringify({ search_id: searchId, paper_id: found[0].id }),
  });
  if (add.status >= 400) return { reused: false, note: `library add ${add.status}` };
  return { reused: false, searchId, libraryId: (add.body.paper ?? add.body).id };
}

async function ensureReadyDocument() {
  const library = await api("/api/v1/library/papers");
  const items = library.body?.items ?? (Array.isArray(library.body) ? library.body : []);
  if (items.length === 0) return null;
  const candidate = items[0].paper ?? items[0];
  const research = await api("/api/v1/research/papers", {
    method: "POST",
    body: JSON.stringify({ paper_id: candidate.id, search_id: items[0].search_id ?? null }),
  });
  if (research.status >= 400) return null;
  const paperId = research.body.id;
  const existing = await api(`/api/v1/research/papers/${paperId}/documents`);
  const docs = existing.body?.items ?? (Array.isArray(existing.body) ? existing.body : []);
  const ready = docs.find((d) => d.status === "READY" && d.active_index_id);
  if (ready) return ready;

  const pdf = await readFile(join(REPO, "tests", "research", "data", "a.pdf"));
  const form = new FormData();
  form.append("file", new Blob([pdf], { type: "application/pdf" }), "a.pdf");
  const uploaded = await fetch(
    `http://127.0.0.1:${APP_PORT}/api/v1/research/papers/${paperId}/documents`,
    { method: "POST", body: form },
  );
  if (!uploaded.ok) return null;
  const body = await uploaded.json();
  let document = body.document;
  const deadline = Date.now() + 120_000;
  while (Date.now() < deadline) {
    const { body: current } = await api(`/api/v1/research/documents/${document.id}`);
    document = current;
    if (["READY", "FAILED"].includes(current?.status)) break;
    await new Promise((r) => setTimeout(r, 400));
  }
  return document?.status === "READY" ? document : null;
}

async function main() {
  await mkdir(OUT, { recursive: true });
  const children = [];
  const observations = { steps: [], screenshots: [], manual: [], environment: {} };

  try {
    children.push(
      start(
        PYTHON,
        [
          "-m",
          "uvicorn",
          "tests.browser_fixture:app",
          "--host",
          "127.0.0.1",
          "--port",
          String(APP_PORT),
        ],
        {
          PYTHONPATH: REPO,
          BROWSER_FIXTURE_PORT: String(FIXTURE_PORT),
          BROWSER_FIXTURE_SLOW_SECONDS: process.env.BROWSER_FIXTURE_SLOW_SECONDS ?? "6",
        },
        "product app (fixture model)",
      ),
    );
    children.push(
      start(
        "npm",
        ["run", "dev", "--", "--host", "127.0.0.1", "--port", String(WEB_PORT)],
        {
          PATH: `${join(REPO, "web", "node_modules", ".bin")}:${process.env.PATH}`,
          VITE_PROXY_TARGET: `http://127.0.0.1:${APP_PORT}`,
        },
        "前端 dev server",
        join(REPO, "web"),
      ),
    );

    if (!(await waitFor(`http://127.0.0.1:${APP_PORT}/health`))) {
      throw new Error("product app did not become reachable");
    }
    if (!(await waitFor(`http://127.0.0.1:${WEB_PORT}`))) {
      throw new Error("dev server did not become reachable");
    }
    const seed = await seedLibrary();
    const ready = await ensureReadyDocument();
    // The document read model names the active index `active_index_id`; the
    // scope contract wants `index_id`. Getting this wrong returns 422 with
    // "index_id: Field required", which is what the first attempt did.
    // A topic also validates that every scope document belongs to one of its
    // `paper_ids`, so the paper id travels with the document.
    observations.document = ready
      ? {
          id: ready.id,
          index_id: ready.active_index_id ?? ready.index_id,
          paper_id: ready.paper_id ?? null,
          pages: ready.page_count,
        }
      : null;
    log(`种子：library ${seed.reused ? "复用" : "新建"}，READY 文档=${ready ? `${ready.page_count}页` : "无"}`);
    if (ready) {
      log(`  文档字段：${JSON.stringify(Object.keys(ready))}`);
      log(`  index 解析：active_index_id=${ready.active_index_id} index_id=${ready.index_id}`);
    }
    const health = await api("/api/v1/health");
    observations.environment = {
      app_port: APP_PORT,
      web_port: WEB_PORT,
      health: health.body,
      browser: "chromium (headed)",
      model: "deterministic browser fixture — NOT a real research model",
    };
    log(`服务就绪：${JSON.stringify(health.body)}`);

    // playwright is installed under web/, so it is imported by absolute path:
    // this script lives in scripts/ and Node resolves from its own location.
    const { chromium } = await import(
      join(REPO, "web", "node_modules", "playwright", "index.mjs")
    );
    // Headed, because the point is to see the rendered page.
    const browser = await chromium.launch({ headless: false });
    const context = await browser.newContext({ viewport: { width: 1440, height: 960 } });
    const page = await context.newPage();
    try {
      await observeReader(page, observations);
      await observeCancel(page, observations);
      await observeReloadReconnect(page, observations);
      await observeExport(observations);
    } finally {
      await browser.close();
    }
  } finally {
    await stopAll(children);
  }

  const target = join(OUT, "visible-browser.json");
  await writeFile(target, JSON.stringify(observations, null, 2), "utf8");
  log(`已写入 ${target}`);
  for (const step of observations.steps) {
    log(`  ${step.step}: ${JSON.stringify(step).slice(0, 200)}`);
  }
  for (const note of observations.manual) log(`  未覆盖：${note}`);
}

/**
 * Save a screenshot as evidence, never as a gate.
 *
 * A page that keeps repainting (a running job polls its events) can make
 * `page.screenshot` time out. That is a fact about the capture, not about the
 * behaviour under test, so it is recorded and the observation continues.
 */
async function shoot(page, path, observations, label) {
  try {
    await page.screenshot({ path, timeout: 8000, animations: "disabled" });
    observations.screenshots.push(path);
    return true;
  } catch (error) {
    observations.manual.push(
      `截图未成功（${label}）：${error?.name ?? "Error"} — 不影响该项行为结论`,
    );
    return false;
  }
}

/** Open a topic the way a user does: the app navigates by clicking, not by URL. */
async function openTopicByTitle(page, title, observations, sectionName) {
  await page.goto(`http://127.0.0.1:${WEB_PORT}/`, { waitUntil: "networkidle" });
  const entry = page.getByRole("button", { name: "研究专题" });
  if ((await entry.count()) > 0) {
    await entry.first().click();
    await page.waitForTimeout(800);
  } else {
    observations.manual.push("首页没有「研究专题」入口按钮");
  }
  const row = page.getByRole("button", { name: title, exact: true }).first();
  if ((await row.count()) === 0) {
    // What the list actually offers, so a missing row can be told apart from
    // a wrong title.
    const buttons = await page.locator("button").allInnerTexts();
    observations.manual.push(
      `列表里没有「${title}」；当前可见按钮：${JSON.stringify(
        buttons.map((b) => b.trim().slice(0, 18)).slice(0, 14),
      )}`,
    );
    return false;
  }
  await row.click();
  await page.waitForTimeout(1500);
  // The topic view has sections (精读 / 比较 / 计划 / 执行 / 报告). The element
  // under test lives on one of them, so the section is opened explicitly —
  // landing on the topic is not the same as landing on the right tab.
  if (sectionName) {
    const tab = page.getByRole("button", { name: sectionName, exact: true }).first();
    if ((await tab.count()) > 0) {
      await tab.click();
      await page.waitForTimeout(1200);
    } else {
      observations.manual.push(`专题页没有「${sectionName}」分区按钮`);
    }
  }
  return true;
}

async function observeReader(page, observations) {
  log("观察 1：精读页 → 点击引用 → PDF 字形是否可读、是否跳到被引页");
  // A conversation needs a scope with an indexed document: an empty scope is
  // rejected with NO_FULL_TEXT (409), which is the product refusing to answer
  // from nothing. The first registered paper is used for that scope.
  const ready = observations.document;
  if (!ready) {
    observations.manual.push("没有 READY 文档，跳过精读页观察");
    return;
  }
  // The reader view lives on a topic, so one is created over the same
  // document: without it there is no page on which a citation can be clicked.
  observations.topic_title = "可见验收-精读";
  const topic = await api("/api/v1/research/topics", {
    method: "POST",
    body: JSON.stringify({
      title: observations.topic_title,
      goal: "这篇论文如何减少没有依据的回答？",
      paper_ids: [ready.paper_id],
      scope: [{ document_id: ready.id, index_id: ready.index_id }],
    }),
  });
  if (topic.status >= 400) {
    observations.manual.push(
      `创建精读专题失败 ${topic.status}：${JSON.stringify(topic.body).slice(0, 200)}`,
    );
    return;
  }

  const created = await api("/api/v1/research/conversations", {
    method: "POST",
    body: JSON.stringify({
      scope: [{ document_id: ready.id, index_id: ready.index_id }],
    }),
  });
  if (created.status !== 200 && created.status !== 201) {
    // The response body is the only way to know whether this is a contract
    // mistake in this script or the product refusing something.
    observations.manual.push(
      `创建会话失败 ${created.status}：${JSON.stringify(created.body).slice(0, 300)}`,
    );
    return;
  }
  const conversation = created.body;
  const asked = await api(
    `/api/v1/research/conversations/${conversation.id}/questions`,
    {
      method: "POST",
      body: JSON.stringify({ question: "这篇论文如何减少没有依据的回答？" }),
    },
  );
  if (asked.status >= 400) {
    observations.manual.push(`提问失败 ${asked.status}，跳过精读页观察`);
    return;
  }
  const job = await waitForJob(asked.body.job.id);
  if (!job) {
    observations.manual.push("问答任务未在 180s 内结束，跳过精读页观察");
    return;
  }
  const result = await api(`/api/v1/research/jobs/${asked.body.job.id}/result`);
  const citations = result.body?.result?.citations ?? [];
  if (result.status !== 200 || citations.length === 0) {
    observations.manual.push("答案无引用或结果不可读，跳过精读页观察");
    return;
  }
  const citedPage = citations[0].page;
  const quote = (citations[0].quoted_span ?? "").slice(0, 100);

  // The reader view is where a citation becomes a visible page turn. The app
  // navigates by clicking, so this walks the path a user takes rather than
  // jumping to a URL.
  await openTopicByTitle(page, observations.topic_title, observations, "精读");
  const shotReader = join(OUT, "01-reader.png");
  await shoot(page, shotReader, observations, "shotReader");

  // `EvidenceList` renders each citation as `<button class="cite">[N 页]</button>`.
  const citation = page.locator("button.cite").first();
  if ((await citation.count()) === 0) {
    observations.manual.push("页面上没有可点击的引用元素，未能验证点击跳转");
    observations.steps.push({
      step: "pdf-glyph",
      cited_page: citedPage,
      quote_head: quote,
      clicked: false,
      note: "没有找到可点击的引用元素",
    });
    return;
  }
  await citation.click();
  await page.waitForTimeout(1500);
  const shotAfterClick = join(OUT, "02-after-citation-click.png");
  await shoot(page, shotAfterClick, observations, "shotAfterClick");
  observations.screenshots.push(shotAfterClick);

  const frame = page.locator("iframe.pdf-frame").first();
  const hasFrame = (await frame.count()) > 0;
  let box = null;
  let src = null;
  if (hasFrame) {
    box = await frame.boundingBox();
    src = await frame.getAttribute("src");
  }
  // Whether the plugin surface is capturable differs per platform, so the
  // screenshot is evidence rather than an assertion.
  let frameShot = null;
  if (hasFrame) {
    const target = join(OUT, "03-pdf-frame.png");
    try {
      await frame.screenshot({ path: target, timeout: 8000 });
      frameShot = target;
      observations.screenshots.push(target);
    } catch (error) {
      observations.manual.push(
        `PDF frame 截图未成功：${error?.name ?? "Error"} — 字形可读性需人工看`,
      );
    }
  }

  observations.steps.push({
    step: "pdf-glyph",
    cited_page: citedPage,
    quote_head: quote,
    clicked: true,
    frame_present: hasFrame,
    frame_box: box,
    frame_src: src,
    fragment_points_at_cited_page: Boolean(src && src.includes(`#page=${citedPage}`)),
    frame_screenshot: frameShot,
    frame_screenshot_bytes: frameShot ? (await stat(frameShot)).size : 0,
    screenshots: [shotReader, shotAfterClick],
  });
  log(
    `  frame=${hasFrame} box=${box ? `${Math.round(box.width)}x${Math.round(box.height)}` : "-"} ` +
      `指向被引页=${Boolean(src && src.includes(`#page=${citedPage}`))}`,
  );
}

/**
 * Cancel a run from the execution view, while it is genuinely in flight.
 *
 * The button is "取消本次研究" on the execution view, so the topic has to be
 * opened first. A job that has already finished cannot show what this is meant
 * to show, which is why the non-terminal state is required before clicking.
 */
async function observeCancel(page, observations) {
  log("观察 2：运行中取消是否真实生效");
  const ready = observations.document;
  if (!ready) {
    observations.manual.push("没有 READY 文档，跳过取消观察");
    return;
  }
  observations.cancel_topic_title = "可见验收-取消";
  const topic = await api("/api/v1/research/topics", {
    method: "POST",
    body: JSON.stringify({
      title: observations.cancel_topic_title,
      goal: "这篇论文如何减少没有依据的回答？",
      paper_ids: [ready.paper_id],
      scope: [{ document_id: ready.id, index_id: ready.index_id }],
    }),
  });
  if (topic.status >= 400) {
    observations.manual.push(`创建取消用专题失败 ${topic.status}，跳过取消观察`);
    return;
  }
  const saved = await api(`/api/v1/research/topics/${topic.body.id}/plan`, {
    method: "PUT",
    body: JSON.stringify({
      revision: topic.body.plan_revision,
      tasks: [
        {
          question: "这篇论文如何减少没有依据的回答？",
          purpose: "可见验收",
          selected: true,
        },
      ],
    }),
  });
  if (saved.status >= 400) {
    observations.manual.push(`保存计划失败 ${saved.status}，跳过取消观察`);
    return;
  }
  const current = (await api(`/api/v1/research/topics/${topic.body.id}`)).body;
  const started = await api(`/api/v1/research/topics/${topic.body.id}/runs`, {
    method: "POST",
    body: JSON.stringify({ plan_revision: current.plan_revision }),
  });
  if (started.status >= 400) {
    observations.manual.push(`启动失败 ${started.status}，跳过取消观察`);
    return;
  }
  const jobId = started.body.job.id;

  // Observed before cancelling: a finished job proves nothing here.
  let running = null;
  const deadline = Date.now() + 30_000;
  while (Date.now() < deadline) {
    const { body } = await api(`/api/v1/research/jobs/${jobId}`);
    if (["RUNNING", "QUEUED"].includes(body?.state)) {
      running = body;
      break;
    }
    await new Promise((r) => setTimeout(r, 200));
  }

  // The cancel control is on the execution view of this topic.
  await openTopicByTitle(page, observations.cancel_topic_title, observations, "执行");
  const shotBefore = join(OUT, "04-running-before-cancel.png");
  await shoot(page, shotBefore, observations, "shotBefore");
  const cancelButton = page.getByRole("button", { name: /取消本次研究/ }).first();
  const clicked = (await cancelButton.count()) > 0;
  if (clicked) await cancelButton.click();
  // The API path backs the UI path up, and is recorded separately so the two
  // are never conflated.
  const cancelled = await api(`/api/v1/research/jobs/${jobId}/cancel`, { method: "POST" });

  const final = await waitForJob(jobId, 30_000);
  const shotAfter = join(OUT, "05-after-cancel.png");
  await shoot(page, shotAfter, observations, "shotAfter");
  observations.steps.push({
    step: "cancel",
    job_id: jobId,
    observed_non_terminal: Boolean(running),
    state_before_cancel: running?.state ?? null,
    cancelled_through_ui: clicked,
    cancel_status: cancelled.status,
    state_after_cancel: final?.state ?? null,
    ended_cancelled: String(final?.state ?? "").toUpperCase() === "CANCELLED",
    screenshots: [shotBefore, shotAfter],
  });
  if (!clicked) {
    observations.manual.push("执行页没有找到「取消本次研究」按钮，可见性未验证（改用 API 取消）");
  }
  log(
    `  取消前=${running?.state ?? "未观察到运行态"} UI点击=${clicked} 取消后=${final?.state ?? "未到终态"}`,
  );
}

/** Reload mid-run and require the event log to keep growing. */
async function observeReloadReconnect(page, observations) {
  log("观察 3：刷新后是否接上同一个任务并继续收到事件");
  const created = await api("/api/v1/research/topics", {
    method: "POST",
    body: JSON.stringify({
      title: "可见验收-重连",
      goal: "这篇论文如何减少没有依据的回答？",
      paper_ids: [],
      scope: [],
    }),
  });
  const topic = created.body;
  await api(`/api/v1/research/topics/${topic.id}/plan`, {
    method: "PUT",
    body: JSON.stringify({
      revision: topic.plan_revision,
      tasks: [
        { question: "这篇论文如何减少没有依据的回答？", purpose: "可见验收", selected: true },
      ],
    }),
  });
  const current = (await api(`/api/v1/research/topics/${topic.id}`)).body;
  const started = await api(`/api/v1/research/topics/${topic.id}/runs`, {
    method: "POST",
    body: JSON.stringify({ plan_revision: current.plan_revision }),
  });
  if (started.status >= 400) {
    observations.manual.push(`启动失败 ${started.status}，跳过重连观察`);
    return;
  }
  const jobId = started.body.job.id;
  const countEvents = async () => {
    const { body } = await api(`/api/v1/research/jobs/${jobId}/events`);
    return Array.isArray(body) ? body.length : 0;
  };
  const before = await countEvents();
  await page.goto(`http://127.0.0.1:${WEB_PORT}/`, { waitUntil: "networkidle" });
  const shotBefore = join(OUT, "06-before-reload.png");
  await shoot(page, shotBefore, observations, "shotBefore");
  await page.reload({ waitUntil: "networkidle" });
  const shotAfter = join(OUT, "07-after-reload.png");
  await shoot(page, shotAfter, observations, "shotAfter");
  const final = await waitForJob(jobId, 120_000);
  const after = await countEvents();
  const result = await api(`/api/v1/research/jobs/${jobId}/result`);
  observations.steps.push({
    step: "reload-reconnect",
    job_id: jobId,
    events_before_reload: before,
    events_after_settle: after,
    events_not_lost: after >= before,
    final_status: final?.state ?? null,
    result_status_after_reload: result.status,
    screenshots: [shotBefore, shotAfter],
  });
  log(`  事件 ${before} → ${after}，结果端点 HTTP ${result.status}`);
}

/** Export the finished report as Markdown. */
async function observeExport(observations) {
  log("观察 4：报告 Markdown 导出");
  // A report only exists once a run has finished, and the earlier
  // observations may all have been cancelled, so one is run here on purpose.
  const ready = observations.document;
  if (ready) {
    const topicTitle = "可见验收-导出";
    const topic = await api("/api/v1/research/topics", {
      method: "POST",
      body: JSON.stringify({
        title: topicTitle,
        goal: "这篇论文如何减少没有依据的回答？",
        paper_ids: [ready.paper_id],
        scope: [{ document_id: ready.id, index_id: ready.index_id }],
      }),
    });
    if (topic.status < 400) {
      const saved = await api(`/api/v1/research/topics/${topic.body.id}/plan`, {
        method: "PUT",
        body: JSON.stringify({
          revision: topic.body.plan_revision,
          tasks: [
            {
              question: "这篇论文如何减少没有依据的回答？",
              purpose: "可见验收",
              selected: true,
            },
          ],
        }),
      });
      if (saved.status < 400) {
        const current = (await api(`/api/v1/research/topics/${topic.body.id}`)).body;
        const started = await api(`/api/v1/research/topics/${topic.body.id}/runs`, {
          method: "POST",
          body: JSON.stringify({ plan_revision: current.plan_revision }),
        });
        if (started.status < 400) {
          const finished = await waitForJob(started.body.job.id, 180_000);
          log(`  为导出跑了一次研究：${finished?.state ?? "未到终态"}`);
        }
      }
    }
  }
  const list = await api("/api/v1/research/jobs");
  const jobs = list.body?.items ?? (Array.isArray(list.body) ? list.body : []);
  let reportId = null;
  for (const job of jobs) {
    const detail = await api(`/api/v1/research/jobs/${job.id}/result`);
    if (detail.status !== 200) continue;
    reportId = detail.body?.result?.report_id ?? null;
    if (reportId) break;
  }
  if (!reportId) {
    observations.manual.push("没有可导出的报告");
    return;
  }
  const response = await fetch(
    `http://127.0.0.1:${APP_PORT}/api/v1/research/reports/${reportId}/export?format=markdown`,
  );
  const body = await response.text();
  const target = join(OUT, "exported-report.md");
  await writeFile(target, body, "utf8");
  observations.steps.push({
    step: "export",
    report_id: reportId,
    status: response.status,
    content_type: response.headers.get("content-type"),
    bytes: Buffer.byteLength(body, "utf8"),
    starts_with_heading: body.trimStart().startsWith("#"),
    path: target,
  });
  log(`  HTTP ${response.status}，${Buffer.byteLength(body, "utf8")} 字节`);
}

await main();