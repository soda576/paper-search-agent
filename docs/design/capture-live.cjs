const path = require('path');
const { chromium } = require(path.join(__dirname, '..', '..', 'web', 'node_modules', 'playwright-core'));

const fs = require('fs');
const cache = path.join(process.env.HOME, 'Library', 'Caches', 'ms-playwright');
const dirs = fs.readdirSync(cache).filter((d) => d.startsWith('chromium-')).sort();
const EXEC = path.join(cache, dirs[dirs.length - 1], 'chrome-mac-arm64', 'Google Chrome for Testing.app', 'Contents', 'MacOS', 'Google Chrome for Testing');

(async () => {
  const browser = await chromium.launch({ executablePath: EXEC });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
  await page.goto('http://127.0.0.1:8011/', { waitUntil: 'networkidle' });
  await page.waitForTimeout(600);
  await page.screenshot({ path: path.join(__dirname, 'screens', 'live-home.png'), fullPage: true });

  await page.evaluate(() => document.documentElement.dataset.theme = 'dark');
  await page.waitForTimeout(300);
  await page.screenshot({ path: path.join(__dirname, 'screens', 'live-home-dark.png') });
  await page.evaluate(() => document.documentElement.dataset.theme = 'light');

  await page.getByRole('button', { name: '打开运行设置' }).click();
  await page.waitForTimeout(700);
  await page.screenshot({ path: path.join(__dirname, 'screens', 'live-settings.png') });

  // 切到 Ollama 看看预设切换效果
  await page.getByRole('button', { name: /Ollama 本机推理/ }).click();
  await page.waitForTimeout(300);
  await page.screenshot({ path: path.join(__dirname, 'screens', 'live-settings-ollama.png') });

  await browser.close();
  console.log('captured live screenshots');
})();
