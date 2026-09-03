/* 渲染设计草图（V1–V4）为 PNG，供人工选定方向。 */
const { createRequire } = require("module");
const path = require("node:path");
const webRequire = createRequire(
  "/Users/soda/Code/华为竞赛/智能论文搜索推荐系统/web/package.json"
);
const { chromium } = webRequire("playwright");

const DIR = __dirname;
const TARGETS = ["v1-journal", "v2-desk", "v3-index", "v4-studio"];

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1000 },
    deviceScaleFactor: 2
  });

  for (const name of TARGETS) {
    await page.goto("file://" + path.join(DIR, `${name}.html`), { waitUntil: "networkidle" });
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(900);
    await page.screenshot({ path: path.join(DIR, `${name}-fold.png`), fullPage: false });
    await page.screenshot({ path: path.join(DIR, `${name}.png`), fullPage: true });
    console.log("captured", name);
  }

  await browser.close();
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
