import { useEffect, useMemo, useRef, useState } from "react";

import {
  cancelResearchJob,
  getResearchJob,
  getResearchResult,
  getTopicRun,
  isTerminal,
  JOB_STATE_LABEL,
  pollResearchJob,
  ResearchApiError,
  startResearchRun,
  type Citation,
  type JobState,
  type PlanTask,
  type ResearchJobRead,
  type ResearchPaper,
  type ResearchEvent,
  type ResearchRunRead,
  type TopicRead
} from "./api";
import { stateTone } from "./TopicListPage";
import { ReportView } from "./ReportView";

/**
 * 08 Agent execution.
 *
 * The timeline is built from persisted job events, not a timer. Nothing here
 * invents progress: if the backend has not reported an action, no action card
 * appears. Refreshing re-reads the same job.
 */
export function ResearchExecutionPage({
  papers,
  visible,
  showReport,
  topic,
  onRunFinished,
  onOpenReport,
  onOpenComparison,
  onOpenCitation
}: {
  papers: ResearchPaper[];
  visible: boolean;
  showReport: boolean;
  topic: TopicRead;
  /** Called once a run reaches a terminal state, so the topic can re-read its
   *  report id and job state without a manual reload. */
  onRunFinished?: () => void | Promise<void>;
  onOpenReport: () => void;
  onOpenComparison: () => void;
  onOpenCitation: (citation: Citation) => void;
}) {
  const [job, setJob] = useState<ResearchJobRead | null>(null);
  const [events, setEvents] = useState<ResearchEvent[]>([]);
  const [run, setRun] = useState<ResearchRunRead | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const abortRef = useRef<AbortController | null>(null);
  const [connecting, setConnecting] = useState(true);
  const [cancelling, setCancelling] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const [followFailed, setFollowFailed] = useState(false);

  const plan: PlanTask[] = run?.plan?.tasks ?? topic.plan?.tasks ?? [];

  // On mount, attach to the job this topic already has — running *or* finished.
  // A refresh must resume reading the same run, including its recorded actions,
  // instead of showing an empty timeline and inviting a duplicate run.
  useEffect(() => {
    const controller = new AbortController();
    setFollowFailed(false);
    setConnecting(true);
    (async () => {
      try {
        const active = await getTopicRun(topic.id, controller.signal);
        if (controller.signal.aborted) return;
        setJob(active);
        setEvents([]);
        setConnecting(false);
        if (active) await follow(active.id, controller.signal);
      } catch {
        if (!controller.signal.aborted) setFollowFailed(true);
      } finally {
        if (!controller.signal.aborted) setConnecting(false);
      }
    })();
    return () => {
      controller.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [topic.id, refresh]);

  useEffect(() => () => abortRef.current?.abort(), []);

  async function follow(jobId: string, signal?: AbortSignal) {
    const finished = await pollResearchJob(
      jobId,
      (next) => setJob(next),
      (batch) => setEvents((current) => [...current, ...batch]),
      signal
    );
    if (!finished || signal?.aborted) return;
    try {
      const result = await getResearchResult<ResearchRunRead>(jobId, signal);
      if (!signal?.aborted) setRun(result.result);
    } catch (caught) {
      if (signal?.aborted) return;
      if (!(caught instanceof ResearchApiError && caught.code === "RESULT_UNAVAILABLE")) throw caught;
    }
    if (!signal?.aborted) await onRunFinished?.();
  }

  async function start() {
    if (busy || connecting || followFailed) return;
    if (!topic.plan) {
      setError("请先保存研究计划。");
      return;
    }
    setBusy(true);
    setError("");
    setEvents([]);
    setRun(null);
    try {
      const { job: created } = await startResearchRun(topic.id, topic.plan_revision);
      setJob(created);
      const controller = new AbortController();
      abortRef.current = controller;
      try {
        await follow(created.id, controller.signal);
      } catch {
        if (!controller.signal.aborted) setFollowFailed(true);
      }
    } catch (caught) {
      setError(
        caught instanceof ResearchApiError
          ? `${caught.message || "无法开始研究"}（${caught.code}）`
          : "无法开始研究"
      );
    } finally {
      setBusy(false);
    }
  }

  async function cancel() {
    if (!job || cancelling) return;
    setCancelling(true);
    setError("");
    try {
      await cancelResearchJob(job.id);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "取消失败");
    } finally {
      setCancelling(false);
    }
  }

  const actions = useMemo(() => {
    const grouped: { event: ResearchEvent; started?: ResearchEvent }[] = [];
    const pending = new Map<string, number>();
    for (const event of events) {
      const action = event.payload.action;
      if (!event.kind.startsWith("TOOL_") && event.kind !== "EVIDENCE_ADDED" && !(event.kind === "GAP_FOUND" && action)) continue;
      const observation = event.payload.observation as { task_id?: string } | undefined;
      const taskId = event.payload.task_id ?? observation?.task_id;
      const key = `${taskId ?? ""}:${action ?? ""}`;
      // Older records carry the task id only on the observation, or omit it on failure.
      const unscoped = action && !taskId ? [...pending.keys()].filter((name) => name.endsWith(`:${action}`)) : [];
      const completionKey = unscoped.length === 1 ? unscoped[0] : key;
      const startIndex = pending.get(completionKey);
      if (event.kind === "TOOL_STARTED") {
        pending.set(key, grouped.length);
        grouped.push({ event });
      } else if (startIndex !== undefined) {
        grouped[startIndex] = { event, started: grouped[startIndex].event };
        pending.delete(completionKey);
      } else {
        grouped.push({ event });
      }
    }
    return grouped;
  }, [events]);
  const gaps = useMemo(
    () => events.filter((event) => event.kind === "GAP_FOUND" && !event.payload.action),
    [events]
  );
  const state: JobState | null = job?.state ?? null;
  const running = state === "RUNNING" || state === "QUEUED";

  const activeTaskId = running ? [...actions].reverse().find(({ event }) => event.kind === "TOOL_STARTED")?.event.payload.task_id : null;
  const stopReason = run?.stop_reason || job?.stop_reason || job?.error_code;

  if (!visible) return null;

  const reportId = run?.report_id || topic.report_id;

  const runContent = (
      <section className="research-run">
        <div className="section-head">
          <h2>研究执行</h2>
          <div className="action-row">
            {running ? (
              <button className="btn ghost" type="button" onClick={cancel} disabled={cancelling}>
                {cancelling ? "正在取消…" : "取消本次研究"}
              </button>
            ) : (
              <button className="btn accent" type="button" onClick={start} disabled={busy || connecting || followFailed || !topic.plan}>
                {busy ? "启动中…" : state && state !== "COMPLETED" && state !== "PARTIAL" ? "重新研究" : "开始研究"}
              </button>
            )}
          </div>
        </div>

        {error ? (
          <div className="notice error" role="alert">
            {error}
          </div>
        ) : null}

        {followFailed ? <div className="notice error" role="alert">
          无法读取研究进度
          <button className="btn ghost small" type="button" onClick={() => setRefresh((value) => value + 1)}>重连进度</button>
        </div> : null}

        {!topic.plan ? (
          <div className="notice">尚未保存计划</div>
        ) : null}

        {topic.goal ? (
          <>
            <h3 className="pane-title">研究目标</h3>
            <p className="goal-text">{topic.goal}</p>
          </>
        ) : null}

        {((reportId && !showReport) || run?.comparison_ids?.length) ? (
          <div className="research-artifacts">
            <h3 className="pane-title">研究产物</h3>
            {reportId && !showReport ? (
              <button className="artifact-row" type="button" onClick={onOpenReport}>
                <span className="artifact-type" aria-hidden="true">MD</span><span>查看研究报告</span><span aria-hidden="true">↗</span>
              </button>
            ) : null}
            {run?.comparison_ids?.length ? (
              <button className="artifact-row" type="button" onClick={onOpenComparison}>
                <span className="artifact-type" aria-hidden="true">表</span><span>查看论文对照</span><span aria-hidden="true">↗</span>
              </button>
            ) : null}
          </div>
        ) : null}

        <details className="research-actions" open={!showReport}>
          <summary>研究记录（{actions.length}）</summary>
          {actions.length ? (
            <div className="timeline">
              {actions.map(({ event, started }) => <ActionCard key={started?.seq ?? event.seq} event={event} started={started} terminal={Boolean(state && isTerminal(state))} />)}
            </div>
          ) : running ? <p className="cell-muted" role="status">等待首个动作</p> : null}
        </details>

        {gaps.length && !showReport ? (
          <details className="research-gaps">
            <summary>证据缺口（{gaps.length}）</summary>
            <div className="timeline">
              {gaps.map((event) => (
                <div className="action-card gap" key={`gap-${event.seq}`}>
                  <span className="action-reason">
                    {String(event.payload?.message ?? event.payload?.reason ?? "记录到一个缺口")}
                  </span>
                </div>
              ))}
            </div>
          </details>
        ) : null}

        {run?.missing_evidence?.length && !showReport ? (
          <details className="research-gaps">
            <summary>未解决问题（{run.missing_evidence.length}）</summary>
            <ul style={{ margin: "6px 0 0", paddingLeft: "18px" }}>
              {run.missing_evidence.map((item, index) => (
                <li key={`${item}-${index}`}>{item}</li>
              ))}
            </ul>
          </details>
        ) : null}
      </section>
  );

  const overview = (
      <>
        <h2 className="pane-title">当前状态</h2>
        {state ? (
          <>
            <span className={`status ${stateTone(state)}`}>{JOB_STATE_LABEL[state]}</span>
            {running ? <p className="cell-muted">已记录 {actions.length} 个动作</p> : null}
            {job ? <details className="cell-muted">
              <summary>任务详情</summary>
              <p>任务 ID：{job.id}</p>
              {stopReason ? <p>运行记录：{stopReason}</p> : null}
            </details> : null}

          </>
        ) : (
          <span className="status">{connecting ? "读取中…" : "未开始"}</span>
        )}

        {plan.length ? <>
          <h3 className="pane-title">研究计划</h3>
          <ol className="research-progress-list">
            {plan.map((task, index) => {
              const progress = task.id === activeTaskId ? "RUNNING" : task.state;
              return <li key={task.id}>
                <span className={`ordinal ${taskStateClass(progress)}`}>{index + 1}</span>
                <div><div>{task.question}</div><small>{taskStateLabel(progress)}</small></div>
              </li>;
            })}
          </ol>
        </> : null}

        {run?.usage ? (
          <>
            <h3 className="pane-title">用量</h3>
            <dl className="usage-list">
              <div>
                <dt>动作</dt>
                <dd>{run.usage.actions}</dd>
              </div>
              <div>
                <dt>模型调用</dt>
                <dd>{run.usage.model_calls}</dd>
              </div>
              <div>
                <dt>外部请求</dt>
                <dd>{run.usage.http_requests}</dd>
              </div>
              <div>
                <dt>Token</dt>
                <dd>{run.usage.input_tokens + run.usage.output_tokens}</dd>
              </div>
            </dl>
          </>
        ) : null}

      </>
  );

  return <ReportView topic={topic} reportId={reportId} onOpenCitation={onOpenCitation}
    papers={papers} showReport={showReport} runContent={runContent} overview={overview} />;
}

const ACTION_LABELS: Record<string, string> = {
  SEARCH_PAPERS: "检索论文",
  EXPAND_REFERENCES: "扩展参考文献",
  RETRIEVE_PASSAGES: "查找原文段落",
  RETRIEVAL_TRACE: "核对检索来源",
  ANSWER_QUESTION: "整理证据并回答",
  COMPARE_PAPERS: "对照论文",
  SAVE_NOTE: "保存研究笔记",
  WRITE_REPORT: "生成研究报告",
  GENERATE_REPORT: "生成研究报告"
};

function ActionCard({ event, started, terminal }: {
  event: ResearchEvent; started?: ResearchEvent; terminal: boolean;
}) {
  const payload = event.payload ?? {};
  const status = String(payload.status ?? "");
  const failed = event.kind === "TOOL_FAILED" || status === "FAILED";
  const inProgress = event.kind === "TOOL_STARTED";
  const action = typeof payload.action === "string" ? payload.action : "";
  const duration = started ? (Date.parse(event.created_at) - Date.parse(started.created_at)) / 1000 : null;
  return (
    <div className={`action-card${failed ? " failed" : ""}`} data-event-seq={event.seq}>
      <div className="action-head">
        <span className="action-name" data-action={action} title={action}>{ACTION_LABELS[action] ?? (action || "研究动作")}</span>
        <span className={`status ${failed ? "failed" : inProgress || status === "PARTIAL" ? "pending" : "ready"}`}>
          {failed ? "失败" : inProgress ? terminal ? "未记录完成" : "进行中" : status === "PARTIAL" ? "部分完成" : "已执行"}
        </span>
        {duration !== null && Number.isFinite(duration) && duration >= 0 ? <time className="action-duration">{duration.toFixed(1)} 秒</time> : null}
        {typeof payload.message === "string" && payload.message ? (
          <span className="cell-muted">{payload.message}</span>
        ) : null}
      </div>
      {typeof payload.reason === "string" && payload.reason ? (
        <p className="action-reason">{payload.reason}</p>
      ) : null}
      {Array.isArray(payload.gaps) && payload.gaps.length ? (
        <ul className="action-gaps">
          {payload.gaps.map((item: string, index: number) => (
            <li key={`${item}-${index}`}>{item}</li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

function taskStateClass(state: PlanTask["state"]): string {
  if (state === "ANSWERED") return "done";
  if (state === "RUNNING") return "running";
  if (state === "BLOCKED") return "blocked";
  return "";
}

function taskStateLabel(state: PlanTask["state"]): string {
  if (state === "ANSWERED") return "已完成";
  if (state === "RUNNING") return "进行中";
  if (state === "PARTIAL") return "部分回答";
  if (state === "BLOCKED") return "受阻";
  return "待开始";
}

export { isTerminal, getResearchJob };
