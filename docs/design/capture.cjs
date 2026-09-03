const path = require('path');
const { chromium } = require(path.join(__dirname, '..', '..', 'web', 'node_modules', 'playwright-core'));

const ROOT = __dirname;
const EXEC = (() => {
  const fs = require('fs');
  const cache = path.join(process.env.HOME, 'Library', 'Caches', 'ms-playwright');
  const dirs = fs.readdirSync(cache).filter(d => d.startsWith('chromium-')).sort();
  return path.join(cache, dirs[dirs.length - 1], 'chrome-mac-arm64', 'Google Chrome for Testing.app', 'Contents', 'MacOS', 'Google Chrome for Testing');
})();

(async () => {
  const browser = await chromium.launch({ executablePath: EXEC });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
  const base = 'file://' + path.join(ROOT, 'redesign-mockup.html');
  const shots = [
    ['01-home-light', base + '#home', true],
    ['02-home-dark', base + '?theme=dark#home', true],
    ['03-results-light', base + '#results', true],
    ['04-settings-light', base + '#settings', false],
    ['05-settings-dark', base + '?theme=dark#settings', false],
    ['06-library-light', base + '#library', false],
  ];
  for (const [name, url, full] of shots) {
    await page.goto(url, { waitUntil: 'networkidle' });
    await page.waitForTimeout(500);
    await page.screenshot({ path: path.join(ROOT, 'screens', name + '.png'), fullPage: full });
    console.log('captured', name);
  }
  await browser.close();
})();
