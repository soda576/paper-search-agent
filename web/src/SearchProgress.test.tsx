// @vitest-environment jsdom
import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";

import type { SearchJob } from "./api";
import { SearchProgress } from "./SearchProgress";

it("shows the current backend step and counts only completed stages", () => {
  const job: SearchJob = {
    id: "search-job",
    status: "running",
    current_stage: "academic_search",
    stages: [
      { key: "query_router", label: "Query Router", status: "completed", summary: "", elapsed_ms: 12 },
      { key: "academic_search", label: "Academic Search", status: "running", summary: "", elapsed_ms: null },
      { key: "flash_ranker", label: "Flash Ranker", status: "waiting", summary: "", elapsed_ms: null }
    ],
    search_id: null,
    error_code: null,
    created_at: "2026-12-01T00:00:00Z",
    updated_at: "2026-12-01T00:00:01Z"
  };
  const progress = (current: SearchJob | null) => <SearchProgress job={current} restoring={false} />;
  const { rerender } = render(progress(null));
  expect(screen.getByText("提交检索")).toBeTruthy();

  rerender(progress(job));
  const bar = screen.getByRole<HTMLProgressElement>("progressbar", { name: "检索进度" });
  expect(screen.getByText("检索学术来源")).toBeTruthy();
  expect(bar.value).toBe(1);
  expect(bar.max).toBe(3);
  expect(screen.queryByText("Flash Ranker")).toBeNull();

  rerender(progress({
    ...job,
    current_stage: "flash_ranker",
    stages: job.stages.map((stage) => ({
      ...stage,
      status: stage.key === "flash_ranker" ? "running" : "completed"
    }))
  }));
  expect(screen.getByText("排序论文")).toBeTruthy();
  expect(bar.value).toBe(2);
});
