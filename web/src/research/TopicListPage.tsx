import { useEffect, useMemo, useState } from "react";
import { ArrowUpRight, Files, FolderOpen, Plus, Search } from "lucide-react";

import {
  JOB_STATE_LABEL,
  listTopics,
  type JobState,
  type TopicRead
} from "./api";
import { TopicCreateDialog } from "./TopicCreateDialog";

type Filter = "all" | "active" | "done" | "waiting";

/**
 * 04 Research topic list.
 * Filtering is client-side over the already-fetched list; no search service is
 * added just for this page.
 */
export function TopicListPage({
  onOpenTopic,
  onGoSearch,
  capabilities
}: {
  onOpenTopic: (topicId: string, section?: string) => void;
  onGoSearch: () => void;
  capabilities: { text_rag_available: boolean; unavailable_reasons: string[] } | null;
}) {
  const [topics, setTopics] = useState<TopicRead[] | null>(null);
  const [error, setError] = useState("");
  const [loaded, setLoaded] = useState(false);
  const [filter, setFilter] = useState<Filter>("all");
  const [query, setQuery] = useState("");
  const [creating, setCreating] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    listTopics(controller.signal)
      .then((next) => {
        setTopics(next);
        setError("");
      })
      // An aborted request on unmount is not an error worth showing.
      .catch((caught) => {
        if (controller.signal.aborted) return;
        setTopics([]);
        setError("无法读取研究专题，请确认后端已启动。");
        void caught;
      })
      .finally(() => setLoaded(true));
    return () => controller.abort();
  }, []);

  const visible = useMemo(() => {
    if (!topics) return [];
    const needle = query.trim().toLowerCase();
    return topics.filter((topic) => {
      if (needle) {
        const haystack = `${topic.title} ${topic.dialog_title ?? ""} ${topic.goal}`.toLowerCase();
        if (!haystack.includes(needle)) return false;
      }
      const state = topic.latest_job_state;
      if (filter === "active") return state === "RUNNING" || state === "QUEUED";
      if (filter === "done") return state === "COMPLETED" || Boolean(topic.dialog_versions);
      if (filter === "waiting") {
        return state === "WAITING_INPUT" || state === "PARTIAL" || state === "INTERRUPTED";
      }
      return true;
    });
  }, [topics, filter, query]);

  return (
    <main className="topics-page">
      <div className="topics-head">
        <h1>研究成果{topics && topics.length > 0 && <small>{topics.length} 个专题</small>}</h1>
        <button className="btn accent" type="button" onClick={() => setCreating(true)}>
          <Plus/>新建专题
        </button>
      </div>

      {capabilities && !capabilities.text_rag_available ? (
        <details className="research-availability">
          <summary>全文检索当前不可用</summary>
          <ul style={{ margin: "6px 0 0", paddingLeft: "18px" }}>
            {capabilities.unavailable_reasons.map((reason) => (
              <li key={reason}>{reason}</li>
            ))}
          </ul>
        </details>
      ) : null}

      <div className="topics-toolbar">
        <div className="field">
          <label className="sr-only" htmlFor="topic-filter">
            按专题名称或研究目标查找
          </label>
          <Search/><input
            id="topic-filter"
            type="search"
            placeholder="按专题名称或研究目标查找"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
          />
        </div>
        <div className="topic-filters" role="group" aria-label="按状态筛选">
          {(
            [
              ["all", "全部"],
              ["active", "进行中"],
              ["done", "已完成"],
              ["waiting", "待补充"]
            ] as Array<[Filter, string]>
          ).map(([value, label]) => (
            <button
              key={value}
              type="button"
              className={`btn ghost small${filter === value ? " is-active" : ""}`}
              aria-pressed={filter === value}
              onClick={() => setFilter(value)}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {error ? (
        <div className="notice error" role="alert">
          {error}
        </div>
      ) : null}

      {!loaded && topics === null ? (
        <div className="empty-state" role="status">
          正在读取研究专题…
        </div>
      ) : topics && topics.length === 0 && !error ? (
        <div className="empty-state">
          <FolderOpen/><strong>暂无研究成果</strong>
          <button className="btn ghost small" type="button" onClick={onGoSearch}>
            前往论文检索
          </button>
        </div>
      ) : visible.length === 0 ? (
        <div className="empty-state"><Search/>没有匹配的专题
          <button type="button" className="text-button" onClick={() => {setFilter("all");setQuery("");}}>清除筛选</button>
        </div>
      ) : (
        <table className="topic-table">
          <thead>
            <tr>
              <th scope="col">研究专题</th>
              <th scope="col">论文与状态</th>
              <th scope="col">最后更新</th>
              <th scope="col" />
            </tr>
          </thead>
          <tbody>
            {visible.map((topic) => (
              <tr key={topic.id}>
                <td>
                  <Files/>
                  <button
                    className="text-button"
                    type="button"
                    onClick={() => onOpenTopic(topic.id, "dialog")}
                  >
                    {topic.dialog_title || topic.title}
                  </button>
                  {topic.goal && topic.goal !== (topic.dialog_title || topic.title) &&
                    <small className="topic-subtitle" title={topic.goal}>{topic.goal}</small>}
                </td>
                <td>
                  <span className="topic-paper-count">{topic.paper_ids.length} 篇论文{topic.dialog_versions ? ` · ${topic.dialog_versions} 版` : ""}</span>
                  {topic.latest_job_state ? (
                    <span className={`status ${stateTone(topic.latest_job_state)}`}>
                      {topic.dialog_versions && ["FAILED", "CANCELLED", "INTERRUPTED"].includes(topic.latest_job_state)
                        ? "上轮" : ""}{JOB_STATE_LABEL[topic.latest_job_state]}
                    </span>
                  ) : (
                    <span className="status">未开始</span>
                  )}
                </td>
                <td className="cell-muted">{formatDate(topic.updated_at)}</td>
                <td>
                  <button
                    className="text-button"
                    type="button"
                    onClick={() => onOpenTopic(topic.id, defaultSection(topic))}
                  >
                    {defaultActionLabel(topic)}<ArrowUpRight/>
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      {creating ? (
        <TopicCreateDialog
          onClose={() => setCreating(false)}
          onCreated={(topicId) => {
            setCreating(false);
            onOpenTopic(topicId, "dialog");
          }}
        />
      ) : null}
    </main>
  );
}

export function stateTone(state: JobState): string {
  if (state === "COMPLETED") return "ready";
  if (state === "FAILED" || state === "INTERRUPTED" || state === "CANCELLED") return "failed";
  if (state === "RUNNING" || state === "QUEUED") return "busy";
  return "pending";
}

export function formatDate(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "—";
  return `${date.getMonth() + 1}月${date.getDate()}日`;
}

function defaultSection(topic: TopicRead): string {
  if (topic.dialog_versions || (!topic.plan && !topic.report_id)) return "dialog";
  if (topic.report_id) return "report";
  if (topic.latest_job_state && topic.latest_job_state !== "COMPLETED") return "execution";
  if (topic.plan) return "plan";
  return "reader";
}

function defaultActionLabel(topic: TopicRead): string {
  if (topic.dialog_versions || (!topic.plan && !topic.report_id)) return "研究对话";
  if (topic.report_id) return "查看报告";
  if (topic.latest_job_state && topic.latest_job_state !== "COMPLETED") return "继续研究";
  if (topic.plan) return "查看计划";
  return "开始精读";
}
