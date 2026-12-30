import { useEffect, useRef, useState } from "react";
import { ArrowUpRight, ChevronDown, ChevronLeft, ChevronRight, ChevronUp, FileText, Highlighter, Quote } from "lucide-react";
import { Icon } from "../WorkspaceIcons";
import {
  documentFileUrl, getDocument, getDocumentPage, type ResearchPaper, type StudySource
} from "./api";

export function locationLabel(source: StudySource) {
  return source.page ? `第 ${source.page} 页` : "摘要";
}

export function sourceGroups(citations: StudySource[]) {
  const groups = new Map<string, StudySource[]>();
  for (const cite of citations) {
    const key = [cite.paper_id, cite.document_id, cite.page].join(":");
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(cite);
  }
  return Array.from(groups.values());
}

function markedText(text: string, source: StudySource) {
  // Python offsets count Unicode code points, not UTF-16 code units.
  const chars = Array.from(text);
  const {start,end,quote} = source;
  if (chars.slice(start,end).join("") !== quote) return null;
  return <>{chars.slice(0,start).join("")}<mark>{quote}</mark>{chars.slice(end).join("")}</>;
}

export function StudySourcePanel({ paper, citations, onClose, onQuote }: {
  paper: ResearchPaper;
  citations: StudySource[];
  onClose: () => void;
  onQuote: (source: StudySource) => void;
}) {
  const [index, setIndex] = useState(0);
  const current = [...citations].sort((a,b) => a.start - b.start)[index];
  const [page, setPage] = useState(current.page);
  const [lastPage, setLastPage] = useState<number | null>(null);
  const [pdf, setPdf] = useState(false);
  const [text, setText] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [hasSelection, setHasSelection] = useState(false);
  const pageBody = useRef<HTMLDivElement>(null);
  const title = paper.candidate.title;
  const doc = current.document_id;
  function changePage(next: number | null) {
    setText(null);
    setError("");
    setHasSelection(false);
    setPage(next);
  }
  useEffect(() => {
    if (!doc) return;
    const controller = new AbortController();
    getDocument(doc, controller.signal).then(d => setLastPage(d.page_count ?? null)).catch(() => {});
    return () => controller.abort();
  }, [doc]);
  useEffect(() => {
    if (!doc || !page) {
      setText(paper.candidate.abstract ?? "");
      return;
    }
    const controller = new AbortController();
    getDocumentPage(doc, page, controller.signal).then(value => {
      if (!controller.signal.aborted) setText(value.normalized_text);
    }).catch(() => {
      if (!controller.signal.aborted) setError("无法读取本地原文。");
    });
    return () => controller.abort();
  }, [doc, page, paper]);
  useEffect(() => {
    const root = pageBody.current;
    if (!root) return;
    const reveal = () => {
      const mark = root.querySelector("mark");
      root.scrollTop = mark ? mark.offsetTop - Math.max(16,(root.clientHeight - mark.offsetHeight) / 3) : 0;
    };
    reveal();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(reveal);
    observer.observe(root);
    return () => observer.disconnect();
  }, [text, pdf, index, error]);
  useEffect(() => {
    const selected = () => {
      const range = window.getSelection();
      setHasSelection(!!range?.rangeCount && !range.isCollapsed && !!range.toString().trim() &&
        !!pageBody.current?.contains(range.getRangeAt(0).commonAncestorContainer));
    };
    document.addEventListener("selectionchange",selected);
    return () => document.removeEventListener("selectionchange",selected);
  }, []);
  const content = text !== null && (current.page === page ? markedText(text,current) : text);
  function quoteSelection() {
    const selected = window.getSelection();
    const root = pageBody.current;
    if (text && content && root && selected?.rangeCount && !selected.isCollapsed) {
      const range = selected.getRangeAt(0);
      if (root.contains(range.commonAncestorContainer)) {
        const prefix = range.cloneRange();
        prefix.selectNodeContents(root);
        prefix.setEnd(range.startContainer, range.startOffset);
        const start = Array.from(prefix.toString()).length;
        const quote = Array.from(range.toString()).slice(0, 4000).join("");
        if (quote.trim()) {
          onQuote({...current, page, start, end:start + Array.from(quote).length, quote});
          return;
        }
      }
    }
    if (page === current.page) onQuote(current);
  }
  return <aside aria-label="论文原文" className="study-panel source-panel">
    <header><h2><Icon name="book"/>论文原文</h2>
      {!pdf && page === current.page && citations.length > 1 && <nav className="quote-nav" aria-label="同页引文">
        <button type="button" aria-label="上一处引文" disabled={!index} onClick={() => setIndex(index-1)}><ChevronUp/></button>
        <span aria-live="polite">引文 {index+1} / {citations.length}</span>
        <button type="button" aria-label="下一处引文" disabled={index+1 === citations.length}
          onClick={() => setIndex(index+1)}><ChevronDown/></button>
      </nav>}
      <button type="button" className="icon-btn" aria-label="关闭原文" onClick={onClose}><Icon name="close"/></button>
    </header>
    <div className="source-details">
      <h3>{title}</h3>
      <p>{[paper.candidate.authors?.slice(0, 3).join(", "),paper.candidate.year].filter(Boolean).join(" · ")}</p>
      <nav aria-label="原文翻页">
        {page && doc ? <>
          <button type="button" disabled={page === 1} aria-label="上一页" onClick={() => changePage(page - 1)}><ChevronLeft/></button>
          <span aria-live="polite">第 {page} 页{lastPage ? ` / ${lastPage}` : ""}</span>
          <button type="button" aria-label="下一页" disabled={!lastPage || page >= lastPage} onClick={() => changePage(page + 1)}><ChevronRight/></button>
          {page !== current.page && <button type="button" onClick={() => changePage(current.page)}>返回引文</button>}
          <button className="source-switch" type="button" aria-pressed={pdf}
            onClick={() => setPdf(!pdf)}>{pdf ? <><Highlighter/>引文高亮</> : <><FileText/>原版 PDF</>}</button>
        </> : <span>摘要原文</span>}
      </nav>
    </div>
    {pdf && doc ? <iframe key={page} src={`${documentFileUrl(doc)}#page=${page}&view=FitH&navpanes=0`}
      title={title+" PDF"}/> : <div ref={pageBody} className="source-text">
      {error && page !== current.page ? <small role="status">{error}</small> : error || content === null ? <>
        <small role="status">{error || "当前文本与归档位置不同。"}以下为归档引句。</small>
        <p><mark>{current.quote}</mark></p>
      </> : text === null ? "读取原文…" : content}
    </div>}
    <footer>
      {!pdf && <button type="button" className="text-button" onMouseDown={e => e.preventDefault()}
        disabled={page !== current.page && (!hasSelection || !!error)} onClick={quoteSelection}>
        <Quote/>{page === current.page && !hasSelection ? "引用到对话" : "引用选中文字"}</button>}
      {/^https?:\/\//i.test(paper.candidate.source_url) && <a href={paper.candidate.source_url}
        target="_blank" rel="noreferrer">论文原站<ArrowUpRight/></a>}
    </footer>
  </aside>;
}
