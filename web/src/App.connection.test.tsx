// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import App from "./App";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); localStorage.clear(); sessionStorage.clear(); });

it("keeps connection and model details out of the header and allows startup retry", async () => {
  localStorage.setItem("paperread.theme", "light");
  let online = false;
  const calls: string[] = [];
  vi.stubGlobal("fetch", vi.fn(async (input: string, init?: RequestInit) => {
    const url = String(input);
    calls.push(`${init?.method ?? "GET"} ${url}`);
    if (!online) throw new TypeError("Failed to fetch");
    let data: unknown = [];
    if (url.endsWith("/capabilities")) data = { providers: [], text_rag_available: false };
    if (url.endsWith("/settings")) data = { model_provider_configured: true, selector_model: "Restored model", providers: [] };
    if (url.includes("/searches?")) data = [{ id: "cached", query: "Restored history", result_count: 0, status: "COMPLETED", created_at: "2026-10-29" }];
    return new Response(JSON.stringify(data));
  }));
  render(<App />);
  expect(screen.getByRole("button", { name: /提交检索/ }).hasAttribute("disabled")).toBe(true);
  expect(screen.queryByRole("alert")).toBeNull();
  const retry = await screen.findByRole("button", { name: "重试连接" });
  expect(screen.getByRole("alert").textContent).toMatch(/无法连接.*后端/);
  const input = screen.getByRole("textbox");
  fireEvent.change(input, { target: { value: "Keep my topic" } });
  expect(screen.getByRole("button", { name: /提交检索/ }).hasAttribute("disabled")).toBe(true);
  calls.length = 0;
  online = true;
  fireEvent.click(retry);
  await waitFor(() => expect(screen.getByRole("button", { name: /提交检索/ }).hasAttribute("disabled")).toBe(false));
  expect((input as HTMLTextAreaElement).value).toBe("Keep my topic");
  expect(screen.queryByText("后端已连接")).toBeNull();
  expect(screen.queryByText("Restored model")).toBeNull();
  expect(screen.getByRole("heading", { name: "检索记录" })).toBeTruthy();
  expect(screen.getByText("Restored history")).toBeTruthy();
  for (const endpoint of ["/capabilities", "/research/capabilities", "/library/folders", "/library/papers", "/settings", "/searches?"]) {
    expect(calls.some((url) => url.includes(endpoint))).toBe(true);
  }
  expect(calls.filter((url) => url.endsWith("/library/papers"))).toHaveLength(1);
  expect(calls.every((url) => url.startsWith("GET "))).toBe(true);
});
