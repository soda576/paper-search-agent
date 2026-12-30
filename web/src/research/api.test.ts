import { afterEach, describe, expect, it, vi } from "vitest";

import { createSearchJob } from "../api";
import {
  ResearchApiError,
  cancelResearchJob,
  getCapabilities,
  registerResearchPaper,
  uploadPaperDocument
} from "./api";

afterEach(() => vi.unstubAllGlobals());

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), { status, statusText: "Failure" });
}

describe("research API request boundaries", () => {
  it.each([
    ["DOCUMENT_MISSING", "DOCUMENT_MISSING", "Failure"],
    [{ code: "INVALID_SCOPE", message: "Choose a document" }, "INVALID_SCOPE", "Choose a document"]
  ])("preserves backend error detail %j", async (detail, code, message) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ detail }, 400)));
    const result = getCapabilities();
    await expect(result).rejects.toMatchObject({
      name: "Error", status: 400, code, message
    });
    await expect(result).rejects.toBeInstanceOf(ResearchApiError);
  });

  it("accepts 204 and keeps cancellation bodyless", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(null, { status: 204 }));
    vi.stubGlobal("fetch", fetchMock);
    await expect(cancelResearchJob("job-1")).resolves.toBeUndefined();
    expect(fetchMock).toHaveBeenCalledWith("/api/v1/research/jobs/job-1/cancel", { method: "POST" });
  });

  it("leaves multipart headers to fetch and forwards the upload signal", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ document: {}, job: null }));
    vi.stubGlobal("fetch", fetchMock);
    const signal = new AbortController().signal;
    const file = new File(["fixture"], "paper.pdf", { type: "application/pdf" });
    await uploadPaperDocument("paper-1", file, signal);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/v1/research/papers/paper-1/documents");
    expect(init).toEqual({ method: "POST", body: expect.any(FormData), signal });
    expect(init.body.get("file").name).toBe("paper.pdf");
    expect(init).not.toHaveProperty("headers");
  });

  it("preserves JSON payloads, explicit signals, and omitted signals", async () => {
    const fetchMock = vi.fn().mockImplementation(() => Promise.resolve(jsonResponse({})));
    vi.stubGlobal("fetch", fetchMock);
    const signal = new AbortController().signal;
    await createSearchJob("graph attention", signal);
    await createSearchJob("graph attention");
    await registerResearchPaper("paper-1");
    expect(fetchMock.mock.calls[0]).toEqual(["/api/v1/search-jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: "graph attention", top_k: 20, desktop_mode: "balanced" }),
      signal
    }]);
    expect(fetchMock.mock.calls[1][1]).toHaveProperty("signal", undefined);
    expect(fetchMock.mock.calls[2]).toEqual(["/api/v1/research/papers", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ paper_id: "paper-1", search_id: null })
    }]);
    expect(fetchMock.mock.calls[2][1]).not.toHaveProperty("signal");
  });
});
