// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { ReportView } from "./ReportView";
import type { Citation, TopicRead } from "./api";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

it("opens the exact linked evidence for facts, limitations and inferences", async () => {
  const citations = [1, 2, 3].map((page) => ({ id: `c${page}`, paper_id: `paper${page}`, document_id: `document${page}`, index_id: "index", page, quoted_span: `Exact quote ${page}`, source_kind: "TEXT_CHUNK" as const }));
  const claims = ["PAPER_FACT", "AUTHOR_LIMITATION", "SYSTEM_INFERENCE"].map((kind, index) => ({ id: `claim${index}`, text: `Claim ${index}`, kind, citation_ids: [`c${index + 1}`] }));
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ id: "report", claims, citations, missing_evidence: [], paper_coverage: [{ paper_id: "paper1", title: "Evidence-grounded retrieval", citation_count: 1, full_text_ready: true }] }))));
  const open = vi.fn<(citation: Citation) => void>();
  render(<ReportView topic={{ title: "Topic", goal: "Goal" } as TopicRead} reportId="report" onOpenCitation={open} />);
  await screen.findByText("Claim 0");
  for (let index = 0; index < 3; index++) {
    const row = screen.getByText(`Claim ${index}`).closest("li")!;
    const button = within(row).getByRole("button", { name: new RegExp(`第 ${index + 1} 页`) });
    if (index === 0) expect(button.getAttribute("aria-label")).toContain("Evidence-grounded retrieval");
    expect(button.getAttribute("title")).toContain(`Exact quote ${index + 1}`);
    fireEvent.click(button);
    const evidence = screen.getByRole("complementary");
    expect(within(evidence).getByText(`Exact quote ${index + 1}`)).toBeTruthy();
    fireEvent.click(within(evidence).getByRole("button", { name: "打开原文" }));
    expect(open).toHaveBeenLastCalledWith(citations[index]);
  }
  expect(screen.getByText("Exact quote 3")).toBeTruthy();
});
