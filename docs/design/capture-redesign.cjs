/* 截取改版后的真实运行界面（需先启动 fixture API :8132 与 vite :5192）。
   同时把 README 用到的五张导出到 docs/assets/screenshots/。 */
const { createRequire } = require("module");
const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.join(__dirname, "..", "..");
const { chromium } = createRequire(path.join(ROOT, "web", "package.json"))("playwright");

const OUT = path.join(ROOT, "docs", "design", "screens", "redesign");
const ASSETS = path.join(ROOT, "docs", "assets", "screenshots");
const BASE = "http://127.0.0.1:5192";
const README_SHOTS = {
  "01-home-light.png": "home.png",
  "10-home-dark.png": "home-dark.png",
  "02-results-light.png": "search-results.png",
  "05-settings-light.png": "settings.png",
  "04-library-light.png": "knowledge-library.png"
};
fs.mkdirSync(OUT, { recursive: true });
fs.mkdirSync(ASSETS, { recursive: true });

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1000 },
    deviceScaleFactor: 2
  });

  await page.goto(BASE + "/", { waitUntil: "networkidle" });
  await page.getByText("后端已连接", { exact: true }).waitFor();
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(500);
  await page.screenshot({ path: path.join(OUT, "01-home-light.png") });

  await page.click('button[aria-label="切换深浅主题"]');
  await page.waitForTimeout(600);
  await page.screenshot({ path: path.join(OUT, "10-home-dark.png") });
  await page.click('button[aria-label="切换深浅主题"]');
  await page.waitForTimeout(400);

  await page.getByRole("button", { name: "开始检索", exact: true }).click();
  await page.getByText("10 篇正式结果", { exact: true }).waitFor();
  await page.waitForTimeout(2500);

  const firstPaper = page.locator(".results-panel article").first();
  const saveButton = firstPaper.getByRole("button", { name: "加入知识库", exact: true });
  if (await saveButton.count()) {
    await saveButton.click();
    await firstPaper.getByRole("button", { name: "已入库", exact: true }).waitFor();
  }
  await page.getByRole("button", { name: /检索过程/ }).click();
  await page.waitForTimeout(500);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.waitForTimeout(300);
  await page.screenshot({ path: path.join(OUT, "02-results-light.png"), fullPage: true });

  await page.click('button[aria-label="切换深浅主题"]');
  await page.waitForTimeout(600);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.waitForTimeout(300);
  await page.screenshot({ path: path.join(OUT, "03-results-dark.png"), fullPage: true });
  await page.click('button[aria-label="切换深浅主题"]');
  await page.waitForTimeout(400);

  await page.click('nav.nav >> text=知识库');
  await page.waitForTimeout(900);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.waitForTimeout(300);
  await page.screenshot({ path: path.join(OUT, "04-library-light.png"), fullPage: true });

  await page.click('nav.nav >> text=论文检索');
  await page.waitForTimeout(400);
  await page.click('button[aria-label="打开运行设置"]');
  await page.waitForSelector(".settings-modal");
  await page.waitForTimeout(700);
  await page.screenshot({ path: path.join(OUT, "05-settings-light.png") });
  await page.getByRole("button", { name: /外观/ }).click();
  await page.waitForTimeout(400);
  await page.screenshot({ path: path.join(OUT, "06-settings-appearance.png") });
  await page.keyboard.press("Escape");

  const mobile = await browser.newPage({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 });
  await mobile.goto(BASE + "/", { waitUntil: "networkidle" });
  await mobile.waitForSelector(".topbar");
  await mobile.evaluate(() => document.fonts.ready);
  await mobile.waitForTimeout(600);
  await mobile.screenshot({ path: path.join(OUT, "07-mobile-home.png") });
  await mobile.getByRole("button", { name: "开始检索", exact: true }).click();
  await mobile.getByText("10 篇正式结果", { exact: true }).waitFor();
  await mobile.waitForTimeout(2200);
  const overflow = await mobile.evaluate(
    () => document.documentElement.scrollWidth - window.innerWidth
  );
  await mobile.screenshot({ path: path.join(OUT, "08-mobile-results.png") });
  await mobile.locator(".results-panel article").first().scrollIntoViewIfNeeded();
  await mobile.waitForTimeout(400);
  await mobile.screenshot({ path: path.join(OUT, "09-mobile-entry.png") });
  console.log("mobile horizontal overflow px:", overflow);

  await browser.close();
  for (const [from, to] of Object.entries(README_SHOTS)) {
    fs.copyFileSync(path.join(OUT, from), path.join(ASSETS, to));
  }
  console.log("captured redesign screens ->", OUT);
  console.log("exported README screenshots ->", ASSETS);
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
