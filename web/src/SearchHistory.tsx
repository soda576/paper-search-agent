import type { SearchHistoryItem } from "./api";

const formatDate = (value: string) =>
  new Intl.DateTimeFormat("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit"
  }).format(new Date(value));

export function SearchHistory({
  items,
  expanded,
  loadingId,
  onToggle,
  onRestore
}: {
  items: SearchHistoryItem[];
  expanded: boolean;
  loadingId: string | null;
  onToggle: () => void;
  onRestore: (item: SearchHistoryItem) => void;
}) {
  if (!items.length) return null;
  return (
    <section className={`history-panel ${expanded ? "expanded" : "collapsed"}`}>
      <button className="history-toggle" type="button" onClick={onToggle} aria-expanded={expanded}>
        <span>
          <strong>最近检索</strong>
          <small>保存在本机，可恢复结果</small>
        </span>
        <span className="toggle-label">{expanded ? "收起" : `查看 ${items.length} 条`}</span>
      </button>
      {expanded ? (
        <ol className="history-list">
          {items.map((item) => {
            const available = item.status === "COMPLETED";
            return (
              <li key={item.id}>
                <button
                  type="button"
                  disabled={!available || loadingId !== null}
                  onClick={() => onRestore(item)}
                  title={item.query}
                >
                  <span className="history-query">{item.query}</span>
                  <span className="history-meta">
                    <time dateTime={item.created_at}>{formatDate(item.created_at)}</time>
                    <span>{available ? `${item.result_count} 篇正式结果` : "未完成"}</span>
                  </span>
                  <span className="history-action">
                    {loadingId === item.id ? "恢复中…" : available ? "打开" : "不可恢复"}
                  </span>
                </button>
              </li>
            );
          })}
        </ol>
      ) : null}
    </section>
  );
}
