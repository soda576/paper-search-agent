import type { SearchJob } from "./api";

const formatDuration = (milliseconds: number | null) => {
  if (milliseconds === null) return "";
  return milliseconds < 1000 ? `${milliseconds} ms` : `${(milliseconds / 1000).toFixed(1)} s`;
};

export function SearchProgress({
  job,
  expanded,
  onToggle,
  summaryStatus
}: {
  job: SearchJob | null;
  expanded: boolean;
  onToggle: () => void;
  summaryStatus: "idle" | "running" | "completed" | "failed";
}) {
  if (!job) return null;
  const finished = job.stages.filter((stage) => stage.status === "completed").length;
  const elapsed = Math.max(
    0,
    new Date(job.updated_at).getTime() - new Date(job.created_at).getTime()
  );
  const stages =
    summaryStatus === "idle"
      ? job.stages
      : [
          ...job.stages,
          {
            key: "abstract_summarizer",
            label: "Abstract Summarizer",
            status:
              summaryStatus === "running"
                ? ("running" as const)
                : summaryStatus === "completed"
                  ? ("completed" as const)
                  : ("failed" as const),
            summary:
              summaryStatus === "running"
                ? "正在基于已保存摘要生成中文总结"
                : summaryStatus === "completed"
                  ? "摘要总结已完成或命中缓存"
                  : "摘要总结失败，论文结果仍可使用",
            elapsed_ms: null
          }
        ];

  return (
    <section className={`progress-panel ${expanded ? "expanded" : "collapsed"}`}>
      <button className="progress-toggle" type="button" onClick={onToggle} aria-expanded={expanded}>
        <span className="toggle-copy">
          <strong>检索过程</strong>
          <small>
            {job.status === "completed"
              ? `全部完成 · ${finished} 个阶段 · ${formatDuration(elapsed)} · 状态来自后端真实任务`
              : job.status === "failed"
                ? `检索中断 · ${job.error_code ?? "未知错误"}`
                : "正在执行真实检索阶段"}
          </small>
        </span>
        <span className="toggle-label">{expanded ? "收起" : "展开"}</span>
      </button>
      {expanded ? (
        <ol className="stage-list">
          {stages.map((stage, index) => (
            <li key={stage.key} className={`stage-item stage-${stage.status}`}>
              <span className="stage-index" aria-hidden="true">
                {stage.status === "completed" ? (
                  <svg viewBox="0 0 24 24">
                    <path d="M20 6 9 17l-5-5" />
                  </svg>
                ) : (
                  String(index + 1).padStart(2, "0")
                )}
              </span>
              <span className="stage-copy">
                <strong>{stage.label}</strong>
                <small>{stage.summary}</small>
              </span>
              <span className="stage-state">
                {stage.status === "waiting"
                  ? "等待"
                  : stage.status === "running"
                    ? "执行中"
                    : stage.status === "completed"
                      ? formatDuration(stage.elapsed_ms) || "完成"
                      : "失败"}
              </span>
            </li>
          ))}
        </ol>
      ) : null}
    </section>
  );
}
