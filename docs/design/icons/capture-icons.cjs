/* 渲染十版图标概念：对照表 + 每张 1024 母版（透明背景）。 */
const { createRequire } = require("module");
const fs = require("node:fs");
const path = require("node:path");
const webRequire = createRequire(
  "/Users/soda/Code/华为竞赛/智能论文搜索推荐系统/web/package.json"
);
const { chromium } = webRequire("playwright");

const HERE = __dirname;
const OUT = path.join(HERE, "png");
fs.mkdirSync(OUT, { recursive: true });

(async () => {
  const browser = await chromium.launch();

  const sheet = await browser.newPage({
    viewport: { width: 1260, height: 900 },
    deviceScaleFactor: 2
  });
  await sheet.goto("file://" + path.join(HERE, "concepts.html"), { waitUntil: "networkidle" });
  await sheet.evaluate(() => document.fonts.ready);
  await sheet.waitForTimeout(700);
  await sheet.screenshot({ path: path.join(HERE, "sheet.png"), fullPage: true });
  await sheet.close();

  const plate = await browser.newPage({
    viewport: { width: 600, height: 600 },
    deviceScaleFactor: 2
  });
  for (let n = 1; n <= 10; n += 1) {
    await plate.goto("file://" + path.join(HERE, "concepts.html") + "?n=" + n, {
      waitUntil: "networkidle"
    });
    await plate.evaluate(() => document.fonts.ready);
    await plate.waitForTimeout(400);
    const slug = await plate.evaluate(() => document.getElementById("sheet").dataset.slug);
    await plate.locator(".tile").screenshot({
      path: path.join(OUT, String(n).padStart(2, "0") + "-" + slug + ".png"),
      omitBackground: true
    });
    console.log("rendered", String(n).padStart(2, "0") + "-" + slug + ".png");
  }
  await plate.close();
  await browser.close();
  console.log("->", HERE);
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
