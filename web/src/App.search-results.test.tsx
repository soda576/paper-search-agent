// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import App from "./App";
import type { PaperCandidate } from "./api";

const papers: PaperCandidate[] = Array.from({ length: 100 }, (_, index) => ({
  id: `paper-${index}`, title: `Controlled paper ${index}`, doi: `10.1000/${index}`,
  authors: ["Controlled author"], year: 2024, venue: "Controlled fixture",
  abstract: "Controlled abstract", source_url: `https://example.test/${index}`,
  arxiv_id: null, pmid: null, openalex_id: null, landing_url: null, citation_count: null,
  evidence_level: "ABSTRACT", provenance: [], ranking_score: index < 20 ? 0.9 : null,
  recommendation_note: index === 0 ? "主题相关 · 待核验" : undefined,
  relevance_band: null, match_reasons: []
}));
const history = [
  { id: "old", query: "Old ten-result search", result_count: 10 },
  { id: "full", query: "Full controlled search", result_count: 20 }
].map((item) => ({ ...item, status: "COMPLETED", created_at: "2026-10-29T00:00:00Z" }));

afterEach(() => { cleanup(); vi.unstubAllGlobals(); localStorage.clear(); sessionStorage.clear(); });

it("loads supplementary papers twenty at a time, resets searches, and only explicitly generates summaries", async () => {
  localStorage.setItem("paperread.theme", "light");
  const summaryPosts: unknown[] = [];
  const saves: unknown[] = [];
  const reads: unknown[] = [];
  const requests: Array<{ url: string; method: string }> = [];
  const response = (data: unknown) => Promise.resolve(new Response(JSON.stringify(data)));
  let finishOldSummary = () => {};
  const oldSummary = new Promise<Response>((resolve) => {
    finishOldSummary = () => resolve(new Response(JSON.stringify({
      items: [{ paper_id: "paper-0", summary: "Restored cached summary", status: "COMPLETED" }]
    })));
  });
  vi.stubGlobal("fetch", vi.fn((input: string, init?: RequestInit) => {
    const url = String(input), method = init?.method ?? "GET";
    requests.push({ url, method });
    const body = init?.body ? JSON.parse(String(init.body)) : null;
    if (url.endsWith("/search-jobs")) return response({ id: "job", status: "completed", search_id: "full", stages: [] });
    if (url.includes("/summaries")) {
      if (method === "POST") summaryPosts.push(body);
      if (url.includes("/old/")) return oldSummary;
      return response({ items: method === "POST" ? [{ paper_id: body.paper_ids[0], summary: "Explicit summary", status: "COMPLETED" }] : [] });
    }
    if (url.endsWith("/results")) {
      const old = url.includes("/old/");
      return response({ items: papers.slice(0, old ? 10 : 20), additional_items: papers.slice(old ? 10 : 20, old ? 20 : 100) });
    }
    if (/\/searches\/(old|full)$/.test(url)) return response({ id: url.endsWith("old") ? "old" : "full", status: "COMPLETED" });
    if (url.includes("/searches?")) return response(history);
    if (url.endsWith("/library/papers") && method === "POST") { saves.push(body); return response({ paper: papers[39], folder_id: body.folder_id }); }
    if (url.includes("/library/papers")) return response([]);
    if (url.endsWith("/library/folders")) return response([{ id: 1, name: "未分类", is_default: true, paper_count: 0 }]);
    if (url.endsWith("/settings")) return response({ model_provider_configured: true, providers: [] });
    if (url.endsWith("/research/papers")) { reads.push(body); return response({ id: "registered", candidate: papers[39] }); }
    if (url.endsWith("/research/topics") && method === "POST") {
      // Keep this test on search; the real research path is checked by the backend integration test.
      return Promise.resolve(new Response("{}", { status: 503 }));
    }
    if (url.endsWith("/capabilities")) return response({ providers: [], text_rag_available: false });
    throw new Error(`Unexpected request ${method} ${url}`);
  }));
  const { container } = render(<App />);
  const count = () => container.querySelectorAll(".paper-card").length;
  const submit = screen.getByRole("button", { name: /提交检索/ });
  expect(submit.hasAttribute("disabled")).toBe(true);
  fireEvent.change(screen.getByRole("textbox", { name: "研究问题或论文条件" }),
    { target: { value: "attention mechanisms" } });
  await waitFor(() => expect(submit.hasAttribute("disabled")).toBe(false));
  fireEvent.click(submit);
  await waitFor(() => expect(count()).toBe(20));
  expect(screen.getByText("主题相关 · 待核验")).toBeTruthy();
  expect(summaryPosts).toEqual([]);
  expect(requests.some((r) => r.url.includes("/summaries") && r.method === "GET")).toBe(true);
  expect(screen.getByText("100 篇论文")).toBeTruthy();
  for (const expected of [40, 60, 80, 100]) {
    fireEvent.click(screen.getByText(/加载更多（20 篇）/));
    expect(count()).toBe(expected);
    expect(screen.getByText(`已展示 ${expected} / 100 篇`)).toBeTruthy();
  }
  expect(screen.queryByText(/加载更多/)).toBeNull();
  expect(screen.queryByRole("heading", {name: "补充候选"})).toBeNull();
  expect(screen.queryByText(/未经模型精排/)).toBeNull();
  expect(summaryPosts).toEqual([]);
  const extra = within(container.querySelectorAll(".paper-card")[39] as HTMLElement);
  fireEvent.click(extra.getByRole("button", { name: "生成摘要" }));
  await screen.findByText("Explicit summary");
  expect(summaryPosts).toEqual([{ paper_ids: ["paper-39"] }]);
  fireEvent.click(extra.getByRole("button", { name: "收藏论文" }));
  expect(saves).toHaveLength(0);
  fireEvent.click(extra.getByRole("button", { name: "未分类" }));
  await waitFor(() => expect(saves).toEqual([{ search_id: "full", paper_id: "paper-39", folder_id: 1 }]));
  fireEvent.click(extra.getByRole("button", { name: "精读" }));
  await waitFor(() => expect(reads).toEqual([{ search_id: "full", paper_id: "paper-39" }]));
  fireEvent.change(screen.getByRole("textbox", { name: "研究问题或论文条件" }),
    { target: { value: "another search" } });
  fireEvent.click(screen.getByRole("button", { name: "新主题" }));
  fireEvent.click(submit);
  await waitFor(() => expect(count()).toBe(20));
  fireEvent.click(screen.getByText(/加载更多/));
  expect(count()).toBe(40);
  fireEvent.click(screen.getByRole("button", { name: /^Old ten-result search/ }));
  await waitFor(() => expect(count()).toBe(10));
  finishOldSummary();
  await screen.findByText("Restored cached summary");
  expect(screen.getByText("20 篇论文")).toBeTruthy();
  fireEvent.click(screen.getByText(/加载更多/));
  expect(count()).toBe(20);
  fireEvent.click(screen.getByRole("button", { name: /^Full controlled search/ }));
  await waitFor(() => expect(screen.getByText("已展示 20 / 100 篇")).toBeTruthy());
  expect(count()).toBe(20);
  expect(summaryPosts).toHaveLength(1);
}, 15000);
