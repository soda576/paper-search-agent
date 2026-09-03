/* 为定时审查截取当前版本运行画面（由守护任务使用）。 */
const { createRequire } = require("module");
const webRequire = createRequire(
  "/Users/soda/Code/华为竞赛/智能论文搜索推荐系统/web/package.json"
);
const { chromium } = webRequire("playwright");

const OUT = "/Users/soda/Code/华为竞赛/智能论文搜索推荐系统/docs/design/reviews/final-simplified";
const BASE = "http://127.0.0.1:8028";

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({
    viewport: { width: 1440, height: 900 },
    deviceScaleFactor: 2
  });

  await page.goto(BASE + "/", { waitUntil: "networkidle" });
  await page.waitForTimeout(800);
  await page.screenshot({ path: OUT + "/1-home-light.png" });

  await page.click('button[aria-label="打开运行设置"]');
  await page.waitForSelector(".settings-modal");
  await page.waitForTimeout(800);
  await page.screenshot({ path: OUT + "/2-settings.png" });

  await page.keyboard.press("Escape");
  await page.waitForTimeout(300);
  await page.click('nav.nav >> text=知识库');
  await page.waitForTimeout(800);
  await page.screenshot({ path: OUT + "/3-library.png" });

  await page.click('button[aria-label="切换深浅主题"]');
  await page.waitForTimeout(500);
  await page.screenshot({ path: OUT + "/4-library-dark.png" });

  await browser.close();
  console.log("captured 4 screenshots");
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
