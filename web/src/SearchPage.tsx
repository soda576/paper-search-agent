import { Icon } from "./WorkspaceIcons";
import { ChevronDown } from "lucide-react";
import { BookCover } from "./BookCover";
import { useEffect, useLayoutEffect, useRef, useState, type FormEvent } from "react";

import type { LibraryPaper, LibraryFolder, PaperCandidate, PaperSummary, SearchHistoryItem, SearchJob } from "./api";
import { isStudyRequest, MAX_TOPIC_PAPERS, searchStudyIntent, selectForStudy } from "./research/studyIntent";
import { PaperCard } from "./PaperCard";
import { SearchProgress } from "./SearchProgress";

export type SearchAction = "balanced" | "followup" | "local" | "refresh";

async function copyMessage(text: string) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const field = document.createElement("textarea");
    field.value = text;
    field.style.position = "fixed";
    field.style.opacity = "0";
    const previous = document.activeElement;
    document.body.append(field);
    field.select();
    try {
      if (!document.execCommand("copy")) throw new Error("Clipboard unavailable");
    } finally {
      field.remove();
      if (previous instanceof HTMLElement) previous.focus();
    }
  }
}

export function SearchPage({
  query, attachments, creating, onLibrary, onRemoveAttachment, materials, onCloseMaterials,
  deepSearch, onDeepChange, flashAssist, onFlashChange,
  onQueryChange,
  onSubmit, onStudy,
  state,
  job,
  historyLoadingId,
  currentTurn,
  previousTurns,
  onRestoreTurn,
  papers,
  additionalPapers,
  additionalVisibleCount,
  onLoadMore,
  summaries,
  summarizingIds,
  folders, savedFolders, onOpenFolder,
  savingIds,
  onSave,
  onSummarize,
  onTranslate,
  onOpenReader,
  errorMessage,
  connected, localSearchAvailable, localSearchResult
}: {
  query: string;
  attachments: LibraryPaper[];
  creating: boolean;
  onLibrary: (intent: "read" | "review" | null) => void;
  onRemoveAttachment: (id: string) => void;
  materials: boolean;
  onCloseMaterials: () => void;
  flashAssist?: boolean;
  onFlashChange?: (value: boolean) => void;
  deepSearch: boolean;
  onDeepChange: (enabled: boolean) => void;
  onQueryChange: (value: string) => void;
  onStudy: (papers: PaperCandidate[], allowAbstracts?: boolean) => void;
  onSubmit: (event: FormEvent<HTMLFormElement>, action: SearchAction, editIndex?: number, allowAbstracts?: boolean) => void;
  state: "ready" | "loading" | "complete" | "empty" | "error";
  job: SearchJob | null;
  historyLoadingId: string | null;
  currentTurn: (SearchHistoryItem & { prompt: string; requestedCount?: number | null; allowAbstracts?: boolean }) | null;
  previousTurns: Array<SearchHistoryItem & { prompt: string }>;
  onRestoreTurn: (item: SearchHistoryItem, index: number) => void;
  papers: PaperCandidate[];
  additionalPapers: PaperCandidate[];
  additionalVisibleCount: number;
  onLoadMore: () => void;
  summaries: Record<string, PaperSummary>;
  summarizingIds: Set<string>;
  folders: LibraryFolder[];
  savedFolders: Map<string, number>;
  onOpenFolder: (id: number) => void;
  savingIds: Set<string>;
  onSave: (paper: PaperCandidate, destination: number | string) => Promise<void>;
  onSummarize: (paper: PaperCandidate) => void;
  onTranslate: (paper: PaperCandidate) => Promise<string>;
  onOpenReader?: (paper: PaperCandidate) => void;
  errorMessage: string;
  connected: boolean;
  localSearchAvailable: boolean;
  localSearchResult: boolean;
}) {
  const input = useRef<HTMLTextAreaElement>(null);
  const [modeSelection, setModeSelection] = useState<{ turn: typeof currentTurn; mode: SearchAction } | null>(null);
  const [edit, setEdit] = useState<{ turn: typeof currentTurn; index: number; draft: string } | null>(null);
  const editing = currentTurn && edit?.turn === currentTurn ? edit : null;
  const [copyStatus, setCopyStatus] = useState<{ id: string; ok: boolean } | null>(null);
  const hasParent = editing ? editing.index > 0 : Boolean(currentTurn);
  const defaultMode = hasParent ? "followup" : "balanced";
  const mode = modeSelection && modeSelection.turn === currentTurn ? modeSelection.mode : defaultMode;
  const canRefresh = Boolean(!editing && job?.cached && currentTurn);
  const selectedMode = (mode === "refresh" && !canRefresh) || (mode === "local" && !localSearchAvailable)
    ? defaultMode
    : mode;
  const sendDisabled = creating || state === "loading" || !connected ||
    (selectedMode === "refresh" ? !currentTurn : !query.trim());
  const attached = attachments.length > 0;
  const [choice, setChoice] = useState<{turn: typeof currentTurn; active: boolean; ids?: string[]} | null>(null);
  const selection = choice?.turn === currentTurn ? choice : null;
  const canStudy = state === "complete" && !editing && !attached && Boolean(currentTurn);
  const studying = canStudy && (selection?.active ?? (selectedMode === "followup" && isStudyRequest(query)));
  const all = [...papers,...additionalPapers];
  const confirmed = papers.filter(p => !p.recommendation_note);
  const short = studying && currentTurn?.requestedCount && currentTurn.requestedCount > confirmed.length
    && searchStudyIntent(currentTurn.prompt)?.instruction === query.trim();
  const combined = !studying && !attached && selectedMode !== "local" && selectedMode !== "refresh" && searchStudyIntent(query);
  const [allowAbstracts,setAllowAbstracts] = useState(false);
  const research = !!combined || studying || attached;
  useEffect(()=>{setAllowAbstracts(Boolean(short && currentTurn?.allowAbstracts));},
    [currentTurn?.id,currentTurn?.allowAbstracts,research,short]);
  let selected: PaperCandidate[] = [];
  let scopeError = "";
  if (studying) {
    try {
      selected = selection?.ids ? all.filter(p => selection.ids?.includes(p.id))
        : selectForStudy(query, all, confirmed.slice(0,short ? MAX_TOPIC_PAPERS : 5));
    } catch (error) {
      scopeError = (error as Error).message;
    }
  }
  function studyMode(active: boolean) {
    setChoice({turn: currentTurn, active});
    input.current?.focus();
  }
  function submit(event: FormEvent<HTMLFormElement>) {
    if (!studying) return onSubmit(event, selectedMode, editing?.index, research && allowAbstracts);
    event.preventDefault();
    if (selected.length && !sendDisabled) onStudy(selected,allowAbstracts);
  }

  useLayoutEffect(() => {
    const field = input.current;
    if (!field) return;
    const resize = () => {
      field.style.height = "auto";
      field.style.height = `${field.scrollHeight}px`;
    };
    resize();
    let width = field.clientWidth;
    let pendingFrame = 0;
    const observer = typeof ResizeObserver === "function" ? new ResizeObserver(() => {
      if (field.clientWidth === width) return;
      width = field.clientWidth;
      cancelAnimationFrame(pendingFrame);
      pendingFrame = requestAnimationFrame(resize);
    }) : undefined;
    observer?.observe(field);
    return () => {
      observer?.disconnect();
      cancelAnimationFrame(pendingFrame);
    };
  }, [query]);

  const preview = state === "loading" ? job?.preview_papers ?? [] : [];
  const confirmedCount = confirmed.length;
  const displayPapers = state === "loading" ? preview : [...papers, ...additionalPapers.slice(0, additionalVisibleCount)];
  const citationStage = job?.stages.find((stage) => stage.key === "citation_explorer" && stage.status === "completed"
    && stage.summary && stage.summary !== "本次无需扩展引用");
  const webStage = job?.stages.find((stage) => stage.key === "web_search" && (stage.elapsed_ms ?? 0) > 0);
  return (
    <div className={materials ? "conversation has-materials" : "conversation"}>
    <main className={`search-workspace ${state !== "ready" ? "with-results" : ""}`}>
      <section className="search-hero" aria-label="论文检索">
        {state === "ready" && <div className="welcome">
          <h1 className="owl-mark" aria-label="ScholarOwl" />
          <div className="welcome-actions">
            <button type="button" onClick={() => input.current?.focus()}><Icon name="search"/>检索论文</button>
            <button type="button" onClick={() => onLibrary("read")}><Icon name="book"/>精读文献</button>
            <button type="button" onClick={() => onLibrary("review")}><Icon name="pen"/>撰写综述</button>
          </div>
        </div>}
        <form className="search-card" onSubmit={submit}>
          <label className="visually-hidden" htmlFor="research-query">
            研究问题或论文条件
          </label>
          {attached && <div className="attachment-list">{attachments.map(({ paper }) =>
            <button type="button" key={paper.id} disabled={creating} title={paper.title} aria-label={`移除引用：${paper.title}`}
              onClick={() => onRemoveAttachment(paper.id)}><span>{paper.title}</span><Icon name="close"/></button>)}</div>}
          {editing && <div className="edit-caption">编辑第 {editing.index + 1} 轮
            <button type="button" onClick={() => { onQueryChange(editing.draft); setEdit(null); setModeSelection(null); }}>取消</button>
          </div>}
          <textarea
            ref={input}
            id="research-query"
            value={query}
            disabled={creating}
            placeholder={attached || studying ? "输入研究目标…" : selectedMode === "followup" ? "继续追问，或补充研究条件" : "输入研究问题，或从论文库引用论文"}
            onChange={(event) => onQueryChange(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing &&
                event.nativeEvent.keyCode !== 229) {
                event.preventDefault();
                if (!sendDisabled) event.currentTarget.form?.requestSubmit();
              }
            }}
            rows={1}
          />
          {research && <div className="study-intent">
            {combined && <span role="status">{creating ? "正在创建研究…" : "检索后自动研究"}</span>}
            <label><input type="checkbox" checked={allowAbstracts} disabled={creating || state==="loading"}
              onChange={e=>setAllowAbstracts(e.target.checked)}/>缺全文时用摘要继续</label>
            {combined && !creating && state!=="loading" &&
              <button type="button" onClick={()=>onQueryChange(combined.query)}>仅检索</button>}
          </div>}
          <div className="search-card-bar">
            {studying ? <div className="study-range">
              <details onKeyDown={e => {
                if (e.key === "Escape" && e.currentTarget.open) {
                  e.currentTarget.open = false;
                  e.currentTarget.querySelector("summary")?.focus();
                }
              }}>
                <summary><Icon name="book"/>本轮研究 · {selected.length} 篇<ChevronDown size={14}/></summary>
                <div className="study-options" role="group" aria-label="本轮研究范围">
                  <header>已选 {selected.length} / {MAX_TOPIC_PAPERS}
                    <button type="button" onClick={()=>setChoice({turn:currentTurn,active:true,ids:all.slice(0,MAX_TOPIC_PAPERS).map(p=>p.id)})}>
                      选前 {Math.min(all.length,MAX_TOPIC_PAPERS)} 篇</button>
                    <button type="button" onClick={()=>setChoice({turn:currentTurn,active:true,ids:[]})}>清空</button>
                  </header>
                  {all.map((paper,i) => {
                    const ids = selected.map(p => p.id);
                    const checked = ids.includes(paper.id);
                    return <label key={paper.id}>
                      <input type="checkbox" checked={checked} disabled={creating || (!checked && ids.length >= MAX_TOPIC_PAPERS)}
                        onChange={() => setChoice({turn: currentTurn, active:true, ids:checked
                          ? ids.filter(id => id !== paper.id) : [...ids,paper.id]})}/>
                      <span>{i + 1}</span>{paper.recommendation_note || i>=papers.length ? "相关 · " : ""}{paper.title}
                    </label>;
                  })}
                  <button type="button" onClick={e => e.currentTarget.closest("details")?.removeAttribute("open")}>完成</button>
                </div>
              </details>
              <button type="button" onClick={() => studyMode(false)}>继续检索</button>
            </div> : <>
            <button className="attach-trigger" type="button" title="从论文库引用" aria-label="从论文库引用"
              disabled={creating || state === "loading"} onClick={() => onLibrary(null)}><Icon name="add"/></button>
            {attached ? <span className="attachment-mode">{creating ? "正在创建研究…" : `研究论文 · ${attachments.length} 篇`}</span> : <div className="search-modes">
              <div className="mode-buttons" role="group" aria-label="检索方式">
                {([
                  ...(hasParent || editing ? [["followup", "追加", "沿用上一轮条件，再加入本轮要求", "M12 5v14M5 12h14"]] : []),
                  ["balanced", "新主题", "单独检索本次问题", "M4 5h16v12H9l-5 4z"],
                  ...(localSearchAvailable ? [["local", "本地", "检索本地索引", "M4 5h16v14H4z"]] : []),
                  ...(canRefresh ? [["refresh", "刷新", "重新联网检索", "M20 5v6h-6M20 11a8 8 0 1 0-2 7"]] : []),
                ]).map(([value, label, help, path]) => (
                  <button key={value} type="button" aria-pressed={selectedMode === value} title={help}
                    disabled={state === "loading" || !connected || (value === "followup" && !hasParent)}
                    onClick={() => {
                      if (value === "local") onDeepChange(false);
                      setModeSelection({ turn: currentTurn, mode: value as SearchAction });
                    }}>
                    {value === "balanced" && state === "ready" ? <><Icon name="globe"/>联网检索</> :
                      <><svg viewBox="0 0 24 24" aria-hidden="true"><path d={path}/></svg>{label}</>}
                  </button>
                ))}
                {flashAssist !== undefined && !deepSearch && selectedMode !== "local" &&
                  <button type="button" className="deep-toggle" aria-pressed={flashAssist}
                    title="普通联网检索时，用 DeepSeek Flash 拆解问题、筛选公开题名及摘要片段"
                    disabled={state === "loading" || !connected}
                    onClick={() => onFlashChange?.(!flashAssist)}>Flash</button>}
                <button type="button" className="deep-toggle" aria-pressed={deepSearch}
                  title={selectedMode === "local" ? "深入检索需要联网" : "扩大检索范围，补查网页及引用，通常用时更长"}
                  disabled={state === "loading" || !connected || selectedMode === "local"}
                  onClick={() => onDeepChange(!deepSearch)}>
                  <svg viewBox="0 0 24 24" aria-hidden="true"><path d={deepSearch ? "M4 12l5 5L20 6" : "M4 5h16M6 11h12M9 17h6"}/></svg>
                  深入
                </button>
              </div>
            </div>}
            </>}
            <button
              className="search-button"
              type="submit"
              aria-label={attached || studying ? "发送研究指令" : "提交检索"}
              title={attached || studying ? "发送研究指令" : "提交检索"}
              aria-keyshortcuts="Enter Meta+Enter Control+Enter"
              disabled={sendDisabled || (studying && !selected.length)}
            >
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <path d="M12 19V5m-5.5 5.5L12 5l5.5 5.5" />
              </svg>
            </button>
          </div>
        </form>
        {scopeError && <p className="paper-inline-error" role="alert">{scopeError}</p>}
        {errorMessage && state !== "error" ? <p className={short ? "study-short" : "paper-inline-error"} role="alert">
          {errorMessage}
          {short && !!selected.length && !selection?.ids && <button type="button" disabled={sendDisabled}
            onClick={()=>onStudy(selected,allowAbstracts)}>先用这 {selected.length} 篇研究</button>}
        </p> : null}
      </section>
      {previousTurns.length > 0 || currentTurn ? (
        <section className="search-turns" aria-label="检索对话">
          {[...previousTurns, ...(currentTurn ? [currentTurn] : [])].map((turn, index) => (
            <div className="search-turn" key={turn.id}>
              <p>{turn.prompt}</p>
              <div className="message-tools">
                {index < previousTurns.length && <button type="button" disabled={state === "loading"}
                  onClick={() => onRestoreTurn(turn, index)}>第 {index + 1} 轮 · {turn.result_count} 篇</button>}
                {Number.isFinite(Date.parse(turn.created_at)) && <time dateTime={turn.created_at}>{new Date(turn.created_at).toLocaleTimeString("zh-CN", {hour:"2-digit",minute:"2-digit"})}</time>}
                <button type="button" title="复制消息" aria-label="复制消息" onClick={async () => {
                  try { await copyMessage(turn.prompt); setCopyStatus({ id: turn.id, ok: true }); }
                  catch { setCopyStatus({ id: turn.id, ok: false }); }
                }}><svg viewBox="0 0 24 24"><path d="M8 8V4h12v12h-4"/><rect x="3" y="8" width="13" height="13" rx="3"/></svg></button>
                <button type="button" aria-label="编辑消息" title="编辑后重新检索" disabled={state === "loading"} onClick={() => {
                  setEdit({turn:currentTurn,index,draft:editing?.draft ?? query});
                  setModeSelection({turn:currentTurn, mode:index ? "followup" : "balanced"});
                  onQueryChange(turn.prompt); input.current?.focus();
                }}><svg viewBox="0 0 24 24"><path d="m4 16 12-12 4 4L8 20l-5 1zM14 6l4 4"/></svg></button>
                {copyStatus?.id === turn.id && <small role="status">{copyStatus.ok ? "已复制" : "复制失败"}</small>}
              </div>
            </div>
          ))}
        </section>
      ) : null}

      {state === "loading" && !historyLoadingId && query && <div className="search-turn pending-turn"><p>{query}</p></div>}
      {state !== "ready" && <div className="assistant-signature"><i aria-hidden="true"/>ScholarOwl</div>}
      {state === "loading" ? <SearchProgress job={job} restoring={Boolean(historyLoadingId)} /> : null}

      <section className="results-panel" aria-live="polite" hidden={state === "ready" || (state === "loading" && !preview.length)}>
        <div className="results-heading">
          <h2>检索结果</h2>
          {canStudy && <button type="button" className="study-start" aria-pressed={studying}
            onClick={() => studyMode(!studying)}><Icon name="pen"/>研究本轮</button>}
          {state === "complete" ? (
            <span className="results-count">{localSearchResult ? `${papers.length} 篇本地结果`
              : `${currentTurn?.requestedCount ? papers.length : papers.length + additionalPapers.length} 篇论文`}</span>
          ) : null}
          {state === "complete" && !currentTurn?.requestedCount && additionalPapers.length > 0 && (
            <span className="results-count">符合条件 {confirmedCount} 篇 · 另列 {additionalPapers.length + papers.length - confirmedCount} 篇相关论文</span>
          )}
          {currentTurn?.requestedCount && (state === "complete" || state === "empty") ? <span className="results-count">
            目标 {currentTurn.requestedCount} 篇{confirmedCount < currentTurn.requestedCount ? ` · 符合条件 ${confirmedCount} 篇，差 ${currentTurn.requestedCount - confirmedCount} 篇` : " · 已达标"}
          </span> : null}
          {preview.length ? <span className="results-count">首批 {preview.length} 篇 · 正在补充</span> : null}
        </div>
        {job?.cached ? <p className="results-sub" role="status">已载入近期检索结果</p> : null}
        {citationStage && state !== "loading" ? <p className="results-sub">{citationStage.summary}</p> : null}
        {webStage ? <p className="results-sub">Web Search · {webStage.summary}</p> : null}
        {state === "error" ? (
          <div className="feedback-state error" role="alert">
            <strong>检索未完成</strong>
            <p>{errorMessage}</p>
          </div>
        ) : state === "empty" ? (
          <div className="feedback-state">
            <strong>{localSearchResult ? "本地索引没有找到论文" : "本次来源未返回相关论文"}</strong>
          </div>
        ) : state === "complete" || preview.length ? (
          <div className="paper-list">
            {displayPapers.map((paper, index) => (
              <PaperCard
                key={paper.id}
                rank={index + 1}
                recommendation={paper.recommendation_note ?? (
                  state === "complete" && index >= papers.length && paper.recommendation_note === undefined
                    ? "相关论文" : undefined
                )}
                paper={paper}
                summary={summaries[paper.id]}
                summarizing={summarizingIds.has(paper.id)}
                onSummarize={state === "complete" ? () => onSummarize(paper) : undefined}
                folders={folders} folderId={savedFolders.get(paper.id)} onOpenFolder={onOpenFolder}
                saving={savingIds.has(paper.id)}
                onSave={state === "complete" ? (destination) => onSave(paper, destination) : undefined}
                onTranslate={state === "complete" ? () => onTranslate(paper) : undefined}
                onOpenReader={state === "complete" && onOpenReader ? () => onOpenReader(paper) : undefined}
              />
            ))}
            {additionalPapers.length ? (
              <>
                <p className="results-sub">已展示 {papers.length + additionalVisibleCount} / {papers.length + additionalPapers.length} 篇</p>
                {additionalVisibleCount < additionalPapers.length ? (
                  <button className="more-button" type="button" onClick={onLoadMore}>
                    加载更多（{Math.min(20, additionalPapers.length - additionalVisibleCount)} 篇）
                  </button>
                ) : null}
              </>
            ) : null}
          </div>
        ) : null}
      </section>
    </main>
    {materials && <aside className="session-materials" aria-label="会话资料">
      <header><h2>会话资料</h2><button className="icon-btn" type="button" aria-label="关闭资料" onClick={onCloseMaterials}><Icon name="close"/></button></header>
      {attached && <h3>引用的论文</h3>}
      {attachments.map(({paper}) => <div className="material-row" key={paper.id}><BookCover paper={paper}/>{paper.title}</div>)}
      {state === "complete" && displayPapers.length > 0 && <>
        <h3>检索结果 · {displayPapers.length}</h3>
        {displayPapers.map((paper) => <button type="button" className="material-row" key={paper.id}
          onClick={() => onOpenReader?.(paper)}><BookCover paper={paper}/>{paper.title}</button>)}
      </>}
      {!attached && !displayPapers.length && <button className="btn ghost" onClick={() => onLibrary(null)}>从论文库选择</button>}
    </aside>}
    </div>
  );
}
