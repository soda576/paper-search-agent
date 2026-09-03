const path = require('path');
const fs = require('fs');
const { chromium } = require(path.join(__dirname, '..', '..', 'web', 'node_modules', 'playwright-core'));

const cache = path.join(process.env.HOME, 'Library', 'Caches', 'ms-playwright');
const dirs = fs.readdirSync(cache).filter((d) => d.startsWith('chromium-')).sort();
const EXEC = path.join(cache, dirs[dirs.length - 1], 'chrome-mac-arm64', 'Google Chrome for Testing.app', 'Contents', 'MacOS', 'Google Chrome for Testing');
const PACK = path.join(__dirname, '..', '..', 'packaging');

(async () => {
  const src = process.argv[2] || 'icon.html';
  const out = process.argv[3] || 'icon_1024.png';
  const browser = await chromium.launch({ executablePath: EXEC });
  const page = await browser.newPage({ viewport: { width: 1024, height: 1024 }, deviceScaleFactor: 1 });
  await page.goto('file://' + path.join(PACK, src));
  await page.waitForTimeout(300);
  await page.screenshot({ path: path.join(PACK, out), omitBackground: true });
  await browser.close();
  console.log(out + ' rendered');
})();
