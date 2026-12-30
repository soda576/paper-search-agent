import { defineConfig } from "@playwright/test";
import { existsSync, mkdirSync, mkdtempSync } from "node:fs";
import { delimiter, dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

// `uv run` can resolve to a different interpreter than the project venv on this
// machine, which breaks imports of the research package. Prefer the venv
// interpreter directly and fall back to `uv run`.
const webRoot = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(webRoot, "..");
const isolationRoot = resolve(repoRoot, "tmp/stage4/ui");
mkdirSync(isolationRoot, { recursive: true });
const runtimeDir = mkdtempSync(resolve(isolationRoot, "playwright-"));
const venvPython = resolve(repoRoot, ".venv/bin/python");
const python = existsSync(venvPython)
  ? `"${venvPython}" -m uvicorn`
  : "uv run uvicorn";

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  // Research specs share one SQLite research store; keep them serial.
  workers: 1,
  timeout: 120_000,
  forbidOnly: Boolean(process.env.CI),
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["html", { open: "never" }], ["line"]] : "list",
  use: {
    baseURL: "http://127.0.0.1:5192",
    trace: "retain-on-failure"
  },
  webServer: [
    {
      command: `${python} ${process.env.G_SCIENTIFIC_DATA_DIR ? "tests.restart_app:app" : "tests.browser_fixture:app"} --host 127.0.0.1 --port 8132`,
      cwd: runtimeDir,
      env: {
        PYTHONPATH: [repoRoot, resolve(repoRoot, "src"), isolationRoot].join(delimiter),
        PAPER_SEARCH_TEST_DATA_DIR: resolve(runtimeDir, "default-app"),
        BROWSER_FIXTURE_DATA_DIR: process.env.BROWSER_FIXTURE_DATA_DIR ?? resolve(runtimeDir, "fixture"),
        BROWSER_FIXTURE_SLOW_SECONDS: process.env.BROWSER_FIXTURE_SLOW_SECONDS ?? "0.65",
        RESTART_PROBE_DATA_DIR: process.env.G_SCIENTIFIC_DATA_DIR ?? resolve(runtimeDir, "restart"),
        TMPDIR: runtimeDir,
        PYTHONDONTWRITEBYTECODE: "1"
      },
      url: "http://127.0.0.1:8132/health",
      reuseExistingServer: false,
      timeout: 90_000
    },
    {
      command: `"${process.execPath}" "${resolve(webRoot, "node_modules/vite/bin/vite.js")}" --host 127.0.0.1 --port 5192`,
      cwd: webRoot,
      env: { VITE_PROXY_TARGET: "http://127.0.0.1:8132" },
      url: "http://127.0.0.1:5192",
      reuseExistingServer: false,
      timeout: 90_000
    }
  ]
});
