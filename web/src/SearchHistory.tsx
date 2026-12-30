import { Icon } from "./WorkspaceIcons";
import { useState } from "react";
import type { SearchHistoryItem } from "./api";

const dateFormat = new Intl.DateTimeFormat("zh-CN", {
  month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit"
});

export function SearchHistory({ filtering, items, loadingId, activeId, busy, onRestore, onEdit }: {
  filtering: boolean; items: SearchHistoryItem[]; loadingId: string | null; activeId?: string; busy: boolean;
  onRestore: (item: SearchHistoryItem) => void;
  onEdit: (item: SearchHistoryItem, title: string | null) => Promise<void>;
}) {
  const [editor, setEditor] = useState<{ id: string; mode: "menu" | "rename" | "delete" } | null>(null);
  const [name, setName] = useState("");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("");
  async function apply(item: SearchHistoryItem, title: string | null) {
    setPending(true);
    setError("");
    try {
      await onEdit(item, title);
      setEditor(null);
    } catch { setError("保存失败，请重试。"); }
    finally { setPending(false); }
  }
  const [pins, setPins] = useState<string[]>(() => {
    try {
      const saved = JSON.parse(localStorage.getItem("scholarowl.pins") ?? "[]");
      return Array.isArray(saved) ? saved : [];
    } catch { return []; }
  });
  function togglePin(id: string) {
    const next = pins.includes(id) ? pins.filter((pin) => pin !== id) : [id, ...pins];
    setPins(next);
    setEditor(null);
    try { localStorage.setItem("scholarowl.pins", JSON.stringify(next)); } catch { /* Session only. */ }
  }
  if (!items.length && !filtering) return null;
  const needle = filtering ? filter.trim().toLocaleLowerCase() : "";
  const visibleItems = items.filter((item) => `${item.title ?? ""} ${item.query}`.toLocaleLowerCase().includes(needle));
  return <section className="history-panel">
    {filtering && <label className="sidebar-filter">
      <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10.5" cy="10.5" r="5.5" /><path d="m15 15 5 5" /></svg>
      <input autoFocus type="search" aria-label="筛选最近检索" placeholder="筛选最近检索" value={filter} onChange={(event) => setFilter(event.target.value)} />
    </label>}
    {visibleItems.length === 0 ? <p className="sidebar-empty">没有匹配的记录</p> : null}
    {[true, false].map((pinned) => {
      const group = visibleItems.filter((item) => pins.includes(item.id) === pinned);
      return group.length ? <div key={String(pinned)}>
        <h3 aria-label={pinned ? "已置顶" : "检索记录"}>{pinned ? "已置顶" : "最近对话"}</h3>
        <ol className="history-list">
          {group.map((item) => {
            const title = item.title || item.query;
            const mode = editor?.id === item.id ? editor.mode : null;
            return <li key={item.id} onKeyDown={(e) => {
              if (e.key === "Escape" && !pending) setEditor(null);
            }}>
              <div className="history-row">
                <button className="history-open" type="button" disabled={item.status !== "COMPLETED" || loadingId !== null || busy || pending}
                  aria-current={item.id === activeId ? "true" : undefined} onClick={() => { setEditor(null); onRestore(item); }} title={title}>
                  <Icon name={pinned ? "pin" : "chat"}/>
                  <span className="history-query">{title}</span>
                  <span className="history-meta"><time dateTime={item.created_at}>{dateFormat.format(new Date(item.created_at))}</time>
                    <span>{item.status === "COMPLETED" ? `${item.result_count} 篇` : "未完成"}</span></span>
                </button>
                <button className="history-more" type="button" aria-expanded={Boolean(mode)} aria-label={`管理记录：${title}`}
                  disabled={busy || pending} onClick={() => {
                    setError(""); setName(title.slice(0, 100)); setEditor(mode ? null : { id: item.id, mode: "menu" });
                  }}>···</button>
              </div>
              {mode && <div className="history-tools">
                {mode === "menu" && <>
                  <button type="button" onClick={() => togglePin(item.id)}>{pinned ? "取消置顶" : "置顶"}</button>
                  <button type="button" onClick={() => setEditor({ id: item.id, mode: "rename" })}>重命名</button>
                  <button type="button" className="danger" onClick={() => setEditor({ id: item.id, mode: "delete" })}>删除</button>
                </>}
                {mode === "rename" && <form onSubmit={(e) => { e.preventDefault(); if (name.trim() && !pending) void apply(item, name.trim()); }}>
                  <input aria-label="记录名称" autoFocus onFocus={(e) => e.target.select()} maxLength={100}
                    value={name} onChange={(e) => setName(e.target.value)} />
                  <button disabled={pending || !name.trim()}>保存</button>
                  <button type="button" disabled={pending} onClick={() => setEditor(null)}>取消</button>
                </form>}
                {mode === "delete" && <>
                  <span>删除这条检索记录？</span>
                  <button type="button" className="danger" disabled={pending} onClick={() => void apply(item, null)}>确认删除</button>
                  <button type="button" disabled={pending} onClick={() => setEditor(null)}>取消</button>
                </>}
                {error && <small role="alert">{error}</small>}
              </div>}
            </li>;
          })}
        </ol>
      </div> : null;
    })}
  </section>;
}
