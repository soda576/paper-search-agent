// Verify the settings panel shows the embedding configuration from the real API.
import { chromium } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { resolve } from "node:path";

const BASE = process.env.SHOT_BASE ?? "http://127.0.0.1:5195";
const OUT = resolve(
  process.cwd(),
  "..",
  "artifacts/workbuddy-2026-10-07/screenshots"
);
mkdirSync(OUT, { recursive: true });

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1440, height: 1100 } });

await page.goto(BASE, { waitUntil: "networkidle" });
await page.getByRole("button", { name: "运行设置" }).click();
await page.waitForTimeout(1200);

const legend = page.locator(".embedding-group legend");
console.log("向量配置区块存在:", (await legend.count()) > 0);
console.log("标题:", (await legend.textContent()) ?? "(缺失)");

const baseUrl = await page.locator("#embedding-base-url").inputValue();
const model = await page.locator("#embedding-model").inputValue();
const dimension = await page.locator("#embedding-dimension").inputValue();
const keyValue = await page.locator("#embedding-api-key").inputValue();
const status = (await page.locator(".embedding-status").textContent()) ?? "";

console.log("向量接口地址:", baseUrl || "(空)");
console.log("向量模型名称:", model || "(空)");
console.log("向量维度    :", dimension || "(空)");
console.log("向量 API Key:", keyValue === "" ? "(空，未回显密钥)" : `意外回显: ${keyValue}`);
console.log("状态文案    :", status.trim());
console.log("聊天模型    :", await page.locator("#selector-model").inputValue());

await page.screenshot({ path: resolve(OUT, "11-向量模型设置-light-1440.png"), fullPage: false });
console.log("已保存 11-向量模型设置-light-1440.png");

const overflow = await page.evaluate(
  () => document.documentElement.scrollWidth <= window.innerWidth + 1
);
console.log("横向溢出:", overflow ? "无" : "存在");

await browser.close();
