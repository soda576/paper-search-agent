import { useRef, useState } from "react";
import type { ReportRead } from "./api";

// Keep personal edits separate from the server's citation-checked report.
export function ReportDraft({ report }: { report: ReportRead }) {
  const key = `scholarowl.draft.${report.id}`;
  const dialog = useRef<HTMLDialogElement>(null);
  const [saved, setSaved] = useState(() => {
    try { return localStorage.getItem(key) || report.markdown; }
    catch { return report.markdown; }
  });
  const [draft, setDraft] = useState(saved);
  const [review, setReview] = useState(false);
  const [error, setError] = useState(false);

  function accept() {
    try {
      localStorage.setItem(key, draft);
      setSaved(draft);
      setReview(false);
      setError(false);
    } catch { setError(true); }
  }

  function download() {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([draft], { type: "text/markdown;charset=utf-8" }));
    link.download = "研究报告-个人草稿.md";
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(link.href), 30000);
  }

  return <>
    <button className="btn ghost" onClick={() => {
      setDraft(saved);
      setReview(false);
      setError(false);
      dialog.current?.showModal();
    }}>{saved === report.markdown ? "编辑副本" : "个人草稿"}</button>
    <dialog className="draft-dialog" aria-label="个人草稿" ref={dialog}>
      <header>
        <strong>个人草稿</strong>
        <small>{draft !== saved ? "未保存" : saved === report.markdown ? "原始报告" : "已保存到本机"}</small>
        <button className="btn ghost" onClick={download} disabled={!draft.trim()}>导出草稿</button>
        <button className="icon-btn" aria-label="关闭草稿" onClick={() => dialog.current?.close()}>×</button>
      </header>
      {review ? <div className="draft-review">
        <div><h3>修改前</h3><pre>{saved}</pre></div>
        <div><h3>修改后</h3><pre>{draft}</pre></div>
      </div> : <textarea aria-label="编辑 Markdown 草稿" value={draft} onChange={(e) => setDraft(e.target.value)} />}
      <footer>
        {error && <span role="alert">无法保存到本机，请导出草稿。</span>}
        {review ? <>
          <button className="btn ghost" onClick={() => setReview(false)}>继续编辑</button>
          <button className="btn ghost" onClick={() => { setDraft(saved); setReview(false); }}>放弃修改</button>
          <button className="btn accent" onClick={accept}>接受修改</button>
        </> : <button className="btn accent" disabled={draft === saved || !draft.trim()} onClick={() => setReview(true)}>审阅修改</button>}
      </footer>
    </dialog>
  </>;
}
