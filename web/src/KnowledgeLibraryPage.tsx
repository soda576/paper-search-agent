import { MAX_TOPIC_PAPERS } from "./research/studyIntent";
import { BookCover } from "./BookCover";
import { ChoiceMenu } from "./ChoiceMenu";
import { useEffect, useRef, useState } from "react";
import { translatePaperAbstract, type LibraryFolder, type LibraryPaper } from "./api";
import { AbstractText } from "./AbstractText";
import { LibraryPaperBasket, LIBRARY_PAPER_DRAG } from "./LibraryPaperBasket";
import { PaperCard } from "./PaperCard";
import "./library.css";

export type LibraryTopicSelection = {
  topicId: string;
  title: string;
  existingIds: string[];
  capacity: number;
};

export function KnowledgeLibraryPage({
  folders, papers, initialSelection, intent, selectedFolder, filter, loading, onSelectFolder, onFilter,
  onCreateFolder, onRenameFolder, onDeleteFolder, onMovePaper, onRemovePaper, onOpenReader,
  topicSelection, onConfirmSelection, onCancelSelection
}: {
  initialSelection: string[];
  intent: "read" | "review" | null;
  folders: LibraryFolder[];
  papers: LibraryPaper[];
  selectedFolder?: number;
  filter: string;
  loading: boolean;
  onSelectFolder: (id?: number) => void;
  onFilter: (value: string) => void;
  onCreateFolder: (name: string) => Promise<void>;
  onRenameFolder: (folder: LibraryFolder, name: string) => Promise<void>;
  onDeleteFolder: (folder: LibraryFolder) => Promise<void>;
  onMovePaper: (paperId: string, folderId: number) => Promise<void>;
  onRemovePaper: (paperId: string) => Promise<void>;
  onOpenReader?: (paperId: string) => void;
  topicSelection: LibraryTopicSelection | null;
  onConfirmSelection: (paperIds: string[], destination?: string) => Promise<void>;
  onCancelSelection: () => void;
}) {
  const [editor, setEditor] = useState<{ folder?: LibraryFolder; name: string } | null>(null);
  const [deleting, setDeleting] = useState<LibraryFolder | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [sort, setSort] = useState("recent");
  const [focusedId, setFocusedId] = useState<string>();
  const [abstractOpen, setAbstractOpen] = useState(false);
  const [selection, setSelection] = useState(initialSelection);
  const capacity = topicSelection?.capacity ?? MAX_TOPIC_PAPERS;
  const [pickError, setPickError] = useState("");
  const [confirming, setConfirming] = useState(false);
  const wheelStep = useRef(0);
  const touchStart = useRef<number | null>(null);
  const allById = new Map(papers.map((item) => [item.paper.id, item]));
  const selected = selection.flatMap((id) => allById.get(id) ?? []);
  const folder = folders.find((item) => item.id === selectedFolder);
  const term = filter.trim().toLocaleLowerCase();
  const matching = papers.filter(({ paper }) =>
    !term || [paper.title, ...paper.authors].some((part) => part.toLocaleLowerCase().includes(term))
  );
  const visible = matching.filter((item) => !folder || item.folder_id === folder.id);
  if (sort === "year") visible.sort((a, b) => (b.paper.year ?? 0) - (a.paper.year ?? 0));
  if (sort === "title") visible.sort((a, b) => a.paper.title.localeCompare(b.paper.title));
  const activeIndex = Math.max(0, visible.findIndex(({ paper }) => paper.id === focusedId));
  const active = visible[activeIndex];

  useEffect(() => {
    setAbstractOpen(false);
  }, [selectedFolder]);

  function openShelf(id?: number, paperId?: string) {
    onSelectFolder(id);
    setFocusedId(paperId);
  }

  function focusPaper(id: string) {
    setFocusedId(id);
    setAbstractOpen(false);
  }

  function step(direction: number) {
    const next = visible[activeIndex + direction];
    if (next) focusPaper(next.paper.id);
  }

  function canPick(id: string) {
    return Boolean(!confirming && !selection.includes(id) &&
      !topicSelection?.existingIds.includes(id) && allById.has(id) && selected.length < capacity);
  }

  function addPaper(id: string) {
    if (!canPick(id)) return;
    setSelection((ids) => [...ids, id]);
    setPickError("");
  }

  async function confirm(destination?: string) {
    if (confirming || !selected.length) return;
    setConfirming(true);
    setPickError("");
    try {
      await onConfirmSelection(selected.map(({ paper }) => paper.id), destination);
    } catch (caught) {
      setPickError(caught instanceof Error ? caught.message : "加入专题失败，请重试。");
    } finally {
      setConfirming(false);
    }
  }

  async function mutate(action: () => Promise<void>) {
    setError("");
    if (busy) return;
    setBusy(true);
    try {
      await action();
      setEditor(null);
      setDeleting(null);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "论文库操作失败，请重试。");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="library-main bookshelf">
      <div className="bookshelf-layout with-basket">
        <section className="bookshelf-content">
          <header className="bookshelf-heading">
            <h1>{intent === "review" ? "选择综述文献" : intent === "read" ? "选择精读文献" : "论文库"}</h1>
            <button className="shelf-add" type="button" onClick={() => setEditor({ name: "" })}><span aria-hidden="true">＋</span> 新建书架</button>
          </header>
          <div className="bookshelf-toolbar">
            {folder ? <button className="text-button" type="button" onClick={() => openShelf()}>← 全部书架</button> : null}
            <input type="search" value={filter} onChange={(event) => {
              onFilter(event.target.value);
              setAbstractOpen(false);
            }} placeholder="搜索论文标题、作者" aria-label="按标题或作者筛选论文库" />
            <ChoiceMenu label="论文排序" value={sort} onChange={setSort} options={[
              { value: "recent", label: "最近添加" }, { value: "year", label: "发表年份" }, { value: "title", label: "论文标题" }
            ]} />
          </div>
          {error ? <p className="notice error" role="alert">{error}</p> : null}
          {editor ? (
            <form className="folder-create" onSubmit={(event) => {
              event.preventDefault();
              const name = editor.name.trim();
              if (name) void mutate(() => editor.folder ? onRenameFolder(editor.folder, name) : onCreateFolder(name));
            }}>
              <input autoFocus value={editor.name} maxLength={80}
                onChange={(event) => setEditor({ ...editor, name: event.target.value })} aria-label="书架名称" placeholder="书架名称" />
              <button type="submit" disabled={busy || !editor.name.trim()}>保存</button>
              <button type="button" onClick={() => setEditor(null)}>取消</button>
            </form>
          ) : null}
          {deleting ? (
            <div className="folder-confirm">
              <small>{deleting.paper_count ? `删除后 ${deleting.paper_count} 篇论文回到未分类。` : `确认删除「${deleting.name}」？`}</small>
              <button type="button" disabled={busy} onClick={() => void mutate(() => onDeleteFolder(deleting))}>确认删除</button>
              <button type="button" onClick={() => setDeleting(null)}>取消</button>
            </div>
          ) : null}
          {!folder && !term ? (
            <div className="bookshelf-rows">
              {folders.map((shelf) => {
                const contents = visible.filter((item) => item.folder_id === shelf.id);
                return (
                  <section className="bookshelf-row" key={shelf.id}>
                    <button type="button" className="shelf-entry" onClick={(event) => {
                      const cover = event.target instanceof Element ? event.target.closest<HTMLElement>(".shelf-book") : null;
                      openShelf(shelf.id, cover?.dataset.paperId);
                    }}
                      aria-label={`${shelf.name} ${shelf.paper_count}`}>
                      <span className="shelf-books">
                        {contents.slice(0, 5).map((item) => <BookCover key={item.paper.id} paper={item.paper} />)}
                        {!contents.length ? <span className="shelf-empty">暂无论文</span> : null}
                      </span>
                      <span className="shelf-caption"><strong>{shelf.name}</strong><small>{shelf.paper_count} 篇</small><span aria-hidden="true">→</span></span>
                    </button>
                  </section>
                );
              })}
              {loading && !folders.length ? <p role="status">正在读取论文库…</p> : null}
            </div>
          ) : (
            <>
              {folder ? (
                <header className="bookshelf-heading shelf-detail-heading">
                  <h2>{folder.name}</h2>
                  {!folder.is_default ? <div className="folder-actions">
                    <button type="button" onClick={() => setEditor({ folder, name: folder.name })}>重命名</button>
                    <button type="button" onClick={() => setDeleting(folder)}>删除书架</button>
                  </div> : null}
                </header>
              ) : null}
              {folder && active ? (
                <>
                  <div
                    className="cover-flow"
                    aria-label="翻阅论文封面"
                    onWheel={(event) => {
                      if (Math.abs(event.deltaX) > Math.abs(event.deltaY) && Math.abs(event.deltaX) > 9 && Date.now() - wheelStep.current > 220) {
                        wheelStep.current = Date.now();
                        step(Math.sign(event.deltaX));
                      }
                    }}
                    onTouchStart={(event) => { touchStart.current = event.touches[0]?.clientX ?? null; }}
                    onTouchEnd={(event) => {
                      const x = event.changedTouches[0]?.clientX;
                      if (touchStart.current !== null && x !== undefined && Math.abs(x - touchStart.current) > 42) step(Math.sign(touchStart.current - x));
                      touchStart.current = null;
                    }}
                    onKeyDown={(event) => {
                      if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
                        event.preventDefault();
                        step(event.key === "ArrowLeft" ? -1 : 1);
                      }
                    }}
                  >
                    <button className="cover-arrow" type="button" aria-label="上一篇" onClick={() => step(-1)} disabled={activeIndex === 0}>‹</button>
                    <div className="cover-track">
                      {visible.slice(Math.max(0, activeIndex - 2), activeIndex + 3).map((item) => {
                        const id = item.paper.id;
                        const offset = visible.indexOf(item) - activeIndex;
                        return (
                          <button type="button" key={id} data-offset={offset} className="cover-button"
                            draggable={canPick(id)} aria-pressed={offset === 0}
                            aria-label={offset === 0 ? `摘要原文《${item.paper.title}》` : item.paper.title}
                            onDragStart={(event) => {
                              if (!canPick(id)) return;
                              event.dataTransfer.setData(LIBRARY_PAPER_DRAG, id);
                              event.dataTransfer.effectAllowed = "copy";
                            }}
                            onClick={() => offset === 0 ? setAbstractOpen((open) => !open) : focusPaper(id)}>
                            <BookCover paper={item.paper} />
                          </button>
                        );
                      })}
                    </div>
                    <button className="cover-arrow" type="button" aria-label="下一篇" onClick={() => step(1)} disabled={activeIndex === visible.length - 1}>›</button>
                  </div>
                  <div className="shelf-paper-focus">
                    <div>
                      <strong>{active.paper.title}</strong>
                      <p>{[active.paper.authors.join("、"), active.paper.year].filter(Boolean).join(" · ")}</p>
                    </div>
                    {onOpenReader ? <button className="btn ghost small" type="button" onClick={() => onOpenReader(active.paper.id)}>精读</button> : null}
                    <button className="btn ghost small" type="button" disabled={!canPick(active.paper.id)}
                      onClick={() => addPaper(active.paper.id)}>
                      {selection.includes(active.paper.id) || topicSelection?.existingIds.includes(active.paper.id) ? "已选" : "＋ 选择论文"}
                    </button>
                  </div>
                  <div className="shelf-abstract">
                    <button className="abstract-toggle" type="button" aria-expanded={abstractOpen} onClick={() => setAbstractOpen((open) => !open)}>
                      摘要原文 <span aria-hidden="true">{abstractOpen ? "⌃" : "⌄"}</span>
                    </button>
                    <div className="abstract-original" hidden={!abstractOpen}>
                      {active.paper.abstract?.trim() ? (
                        <AbstractText key={active.paper.id} abstract={active.paper.abstract}
                          onTranslate={() => translatePaperAbstract(active.paper.id)} />
                      ) : <p>暂无可用的摘要原文。</p>}
                      <a href={active.paper.landing_url ?? active.paper.source_url} target="_blank" rel="noreferrer">查看论文原文 ↗</a>
                    </div>
                  </div>
                </>
              ) : null}
              <div className="bookshelf-heading paper-list-heading">
                <h3>论文列表</h3>

              </div>
              {visible.length ? <div className="paper-list library-list">
                {visible.map((item) => (
                  <div key={item.paper.id} className="shelf-list-item" draggable={canPick(item.paper.id)} onDragStart={(event) => {
                    event.dataTransfer.setData(LIBRARY_PAPER_DRAG, item.paper.id);
                    event.dataTransfer.effectAllowed = "copy";
                  }}>
                    <PaperCard
                      paper={item.paper}
                      summary={item.summary ? { paper_id: item.paper.id, summary: item.summary, basis: "ABSTRACT", status: "COMPLETED", cached: true, error_code: null } : undefined}
                      folders={folders}
                      folderId={item.folder_id}
                      onMove={(id) => void mutate(() => onMovePaper(item.paper.id, id))}
                      onRemove={() => void mutate(() => onRemovePaper(item.paper.id))}
                      onOpenReader={onOpenReader ? () => onOpenReader(item.paper.id) : undefined}
                      onTranslate={() => translatePaperAbstract(item.paper.id)}
                    />
                    <button className="btn ghost small shelf-list-pick" type="button"
                      aria-label={`选择论文《${item.paper.title}》`}
                      disabled={!canPick(item.paper.id)} onClick={() => addPaper(item.paper.id)}>{selection.includes(item.paper.id) ? "✓" : "＋"}</button>
                  </div>
                ))}
              </div> : <p className="empty-state">{loading ? "正在读取论文库…" : term ? "没有匹配的论文" : "暂无论文"}</p>}
            </>
          )}
        </section>
        <LibraryPaperBasket title={topicSelection?.title ?? ""} selected={selected}
          disabled={confirming || selected.length >= capacity} confirming={confirming}
          error={pickError || (selected.length >= capacity ? "已达专题论文上限。" : "")}
          onAdd={addPaper}
          onRemove={(id) => {
            setSelection((ids) => ids.filter((value) => value !== id));
            setPickError("");
          }}
          onConfirm={confirm} onCancel={onCancelSelection} />
      </div>
    </main>
  );
}
