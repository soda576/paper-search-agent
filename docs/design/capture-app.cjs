const path = require('path');
const fs = require('fs');
const { chromium } = require(path.join(__dirname, '..', '..', 'web', 'node_modules', 'playwright-core'));
const cache = path.join(process.env.HOME, 'Library', 'Caches', 'ms-playwright');
const dirs = fs.readdirSync(cache).filter((d) => d.startsWith('chromium-')).sort();
const EXEC = path.join(cache, dirs[dirs.length - 1], 'chrome-mac-arm64', 'Google Chrome for Testing.app', 'Contents', 'MacOS', 'Google Chrome for Testing');
(async () => {
  const browser = await chromium.launch({ executablePath: EXEC });
  const page = await browser.newPage({ viewport: { width: 1320, height: 860 }, deviceScaleFactor: 2 });
  await page.goto('http://127.0.0.1:8642/', { waitUntil: 'networkidle' });
  await page.waitForTimeout(900);
  await page.screenshot({ path: path.join(__dirname, 'screens', 'app-first-run.png') });
  await browser.close();
  console.log('captured first-run');
})();
