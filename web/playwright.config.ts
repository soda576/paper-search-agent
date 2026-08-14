import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  workers: 1,
  forbidOnly: Boolean(process.env.CI),
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["html", { open: "never" }], ["line"]] : "list",
  use: {
    baseURL: "http://127.0.0.1:5192",
    trace: "retain-on-failure"
  },
  webServer: [
    {
      command: "uv run uvicorn tests.browser_fixture:app --host 127.0.0.1 --port 8132",
      cwd: "..",
      url: "http://127.0.0.1:8132/health",
      reuseExistingServer: false,
      timeout: 30_000
    },
    {
      command: "npm run dev -- --host 127.0.0.1 --port 5192",
      cwd: ".",
      env: { VITE_PROXY_TARGET: "http://127.0.0.1:8132" },
      url: "http://127.0.0.1:5192",
      reuseExistingServer: false,
      timeout: 30_000
    }
  ]
});
