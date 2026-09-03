const path = require('path');
const fs = require('fs');
const { chromium } = require(path.join(__dirname, '..', '..', 'web', 'node_modules', 'playwright-core'));
const cache = path.join(process.env.HOME, 'Library', 'Caches', 'ms-playwright');
const dirs = fs.readdirSync(cache).filter((d) => d.startsWith('chromium-')).sort();
const EXEC = path.join(cache, dirs[dirs.length - 1], 'chrome-mac-arm64', 'Google Chrome for Testing.app', 'Contents', 'MacOS', 'Google Chrome for Testing');
(async () => {
  const browser = await chromium.launch({ executablePath: EXEC });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
  await page.goto('http://127.0.0.1:5193/', { waitUntil: 'networkidle' });
  await page.waitForTimeout(800);
  await page.getByRole('button', { name: '开始检索', exact: true }).click();
  await page.waitForSelector('.paper-card', { timeout: 60000 });
  await page.waitForTimeout(4500); // 等自动折叠进度 + 首批摘要
  await page.screenshot({ path: path.join(__dirname, 'screens', 'live-results.png'), fullPage: true });
  // 知识库：先收藏第一篇
  await page.locator('article').first().getByRole('button', { name: '加入知识库' }).click();
  await page.waitForTimeout(600);
  await page.getByRole('button', { name: '知识库', exact: true }).click();
  await page.waitForTimeout(800);
  await page.screenshot({ path: path.join(__dirname, 'screens', 'live-library.png'), fullPage: true });
  await browser.close();
  console.log('captured results + library');
})();
