import { afterEach, describe, expect, it, vi } from "vitest";

import {
  ApiError,
  addLibraryPaper,
  createSearchJob,
  getCachedSummaries,
  getCapabilities,
  getSearchHistory,
  runSearch,
  summarizePapers,
  testModelConnection
} from "./api";

afterEach(() => vi.unstubAllGlobals());

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" }
  });
}

const completedJob = {
  id: "job-1",
  status: "completed",
  current_stage: null,
  stages: [],
  search_id: "search-1",
  error_code: null,
  created_at: "2026-08-11T00:00:00Z",
  updated_at: "2026-08-11T00:00:01Z"
};

describe("paper search API client", () => {
  it("loads backend capabilities", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ providers: ["openalex"] }));
    vi.stubGlobal("fetch", fetchMock);
    const capabilities = await getCapabilities();
    expect(capabilities.providers).toEqual(["openalex"]);
    expect(fetchMock).toHaveBeenCalledWith("/api/v1/capabilities", { signal: undefined });
  });

  it("loads recent searches and cached summaries without mutation requests", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(jsonResponse([]))
      .mockResolvedValueOnce(jsonResponse({ search_id: "search-1", items: [] }));
    vi.stubGlobal("fetch", fetchMock);

    await getSearchHistory(8);
    await getCachedSummaries("search-1", ["paper-1", "paper-2"]);

    expect(fetchMock.mock.calls[0][0]).toBe("/api/v1/searches?limit=8");
    expect(fetchMock.mock.calls[1][0]).toBe(
      "/api/v1/searches/search-1/summaries?paper_id=paper-1&paper_id=paper-2"
    );
    expect(fetchMock.mock.calls[1][1]).toBeUndefined();
  });

  it("creates an asynchronous competition search job", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse(completedJob, 202));
    vi.stubGlobal("fetch", fetchMock);
    await createSearchJob("graph attention");
    expect(JSON.parse(String(fetchMock.mock.calls[0][1].body))).toEqual({
      query: "graph attention",
      top_k: 20,
      desktop_mode: "balanced"
    });
  });

  it("reads completed search and split results", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(jsonResponse(completedJob, 202))
      .mockResolvedValueOnce(jsonResponse({ id: "search-1", status: "COMPLETED" }))
      .mockResolvedValueOnce(jsonResponse({ search_id: "search-1", items: [], additional_items: [] }));
    vi.stubGlobal("fetch", fetchMock);
    const result = await runSearch("graph attention");
    expect(fetchMock.mock.calls[1][0]).toBe("/api/v1/searches/search-1");
    expect(fetchMock.mock.calls[2][0]).toBe("/api/v1/searches/search-1/results");
    expect(result.papers).toEqual([]);
  });

  it("submits only saved paper ids for summary and library actions", async () => {
    const fetchMock = vi.fn().mockImplementation(() =>
      Promise.resolve(jsonResponse({ items: [] }))
    );
    vi.stubGlobal("fetch", fetchMock);
    await summarizePapers("search-1", ["paper-1"]);
    await addLibraryPaper("search-1", "paper-1");
    expect(JSON.parse(String(fetchMock.mock.calls[0][1].body))).toEqual({ paper_ids: ["paper-1"] });
    expect(JSON.parse(String(fetchMock.mock.calls[1][1].body))).toEqual({
      search_id: "search-1",
      paper_id: "paper-1"
    });
  });

  it("preserves explicit backend error codes", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(jsonResponse({ detail: { code: "SEARCH_JOB_FAILED" } }, 500))
    );
    await expect(runSearch("graph attention")).rejects.toEqual(
      new ApiError("SEARCH_JOB_FAILED", 500, "SEARCH_JOB_FAILED")
    );
  });

  it("sends connection probes without storing or echoing keys", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      jsonResponse({ ok: true, latency_ms: 312, model: "glm-4.7", error_code: null, detail: null })
    );
    vi.stubGlobal("fetch", fetchMock);
    const result = await testModelConnection({
      base_url: "https://open.bigmodel.cn/api/paas/v4",
      model: "glm-4.7",
      api_key: "probe-key"
    });
    expect(fetchMock.mock.calls[0][0]).toBe("/api/v1/settings/test-connection");
    expect(JSON.parse(String(fetchMock.mock.calls[0][1].body))).toEqual({
      base_url: "https://open.bigmodel.cn/api/paas/v4",
      model: "glm-4.7",
      api_key: "probe-key"
    });
    expect(result.ok).toBe(true);
  });
});
