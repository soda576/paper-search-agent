import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { PaperCard } from "./PaperCard";
import type { PaperCandidate } from "./api";

const paper: PaperCandidate = {
  id: "paper-1",
  doi: "10.1000/example",
  title: "A paper with an abstract",
  authors: ["Ada Lovelace"],
  year: 2025,
  venue: "Journal",
  abstract: "This abstract describes the paper.",
  source_url: "https://example.org/paper",
  arxiv_id: null,
  pmid: null,
  openalex_id: null,
  landing_url: null,
  citation_count: 128,
  evidence_level: "ABSTRACT",
  provenance: [],
  ranking_score: null,
  relevance_band: null,
  match_reasons: []
};

describe("PaperCard summary states", () => {
  it("offers an on-demand action when a summary was not requested", () => {
    const html = renderToStaticMarkup(
      <PaperCard paper={paper} summarizing={false} onSummarize={() => undefined} />
    );

    expect(html).toContain("尚未生成中文总结");
    expect(html).toContain("生成摘要");
    expect(html).not.toContain("正在基于论文摘要生成");
  });

  it("shows loading copy only for an explicit summary request", () => {
    const html = renderToStaticMarkup(
      <PaperCard paper={paper} summarizing onSummarize={() => undefined} />
    );

    expect(html).toContain("正在基于论文摘要生成");
    expect(html).not.toContain("尚未生成中文总结");
  });
});
