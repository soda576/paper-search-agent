import type { SearchJob } from "./api";

const stageLabels: Record<string, string> = {
  query_router: "解析检索条件",
  academic_search: "检索学术来源",
  local_index: "检索本地论文索引",
  query_evolver: "补充检索",
  web_search: "补查学术网页",
  citation_explorer: "扩展引用",
  flash_ranker: "排序论文"
};

export function SearchProgress({
  job,
  restoring
}: {
  job: SearchJob | null;
  restoring: boolean;
}) {
  const total = job?.stages.length ?? 0;
  const finished = job?.stages.filter((stage) => stage.status === "completed" || stage.status === "failed").length ?? 0;
  const current = job?.stages.find(
    (stage) => stage.key === job.current_stage && stage.status === "running"
  );
  const label = current ? stageLabels[current.key] ?? current.label
    : restoring || job?.status === "completed" ? "读取检索结果"
    : !job ? "提交检索"
    : job.status === "queued" ? "等待检索"
    : "正在检索";

  return (
    <section className="progress-panel" aria-label="论文检索状态">
      <div className="search-progress-line" role="status">
        <span className="search-spinner" aria-hidden="true" />
        <span>{label}</span>
        {total > 0 ? <span className="search-stage-count">已完成 {finished} / {total}</span> : null}
      </div>
      <progress className="search-progress-bar" aria-label="检索进度" value={finished} max={total || 1} />
    </section>
  );
}
