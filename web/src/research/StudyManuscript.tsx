import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Check, CodeXml, Download, FileUp, RefreshCw, Save, X } from "lucide-react";
import { loadManuscript, previewManuscript, saveManuscript, suggestEdit, type Manuscript, type ManuscriptComment } from "./api";
import "./manuscript.css";

type Anchor = Pick<ManuscriptComment, "start" | "quote">;
export function locateQuote(source: string, {start,quote}: Anchor) {
  if (source.startsWith(quote,start)) return start;
  const pos = source.indexOf(quote);
  return pos !== -1 && pos === source.lastIndexOf(quote) ? pos : -1;
}

function download(blob: Blob, filename: string) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = filename;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),30000);
}

function Preview({source}: {source:string}) {
  const [compiled,setCompiled] = useState(source);
  const [pdf,setPdf] = useState("");
  const [failure,setFailure] = useState("");
  useEffect(()=>{
    const controller = new AbortController();
    let url = "";
    setFailure("");
    setPdf("");
    previewManuscript(compiled,controller.signal).then(blob=>{
      if (controller.signal.aborted) return;
      url = URL.createObjectURL(blob);
      setPdf(url);
    }).catch(e=>{if (!controller.signal.aborted) setFailure(e.message);});
    return ()=>{controller.abort();if (url) URL.revokeObjectURL(url);};
  },[compiled]);
  return <div className="tex-pdf">
    <header>
      <button disabled={!source.trim() || source===compiled} onClick={()=>setCompiled(source)}><RefreshCw/>
        {source===compiled ? "当前版本" : "重新编译"}</button>
      {pdf && source===compiled && <a download="manuscript.pdf" href={pdf}><Download/>下载 PDF</a>}
    </header>
    {pdf ? <iframe title="LaTeX 编译结果" src={pdf+"#toolbar=0&navpanes=0&view=FitH"}/> : failure
      ? <p role="alert">{failure}</p> : <p role="status">正在本机编译…</p>}
  </div>;
}

type Props = {topicId: string; jobId?: string; title: string; onClose: ()=>void};
export function StudyManuscript({topicId, jobId, title, onClose}: Props) {
  const modal = useRef<HTMLDialogElement>(null);
  const editor = useRef<HTMLTextAreaElement>(null);
  const file = useRef<HTMLInputElement>(null);
  const [saved,setSaved] = useState<Manuscript>();
  const [source,setSource] = useState("");
  const [previous,setPrevious] = useState<Manuscript>();
  const [selection,setSelection] = useState<Anchor>();
  const [note,setNote] = useState("");
  const [pane,setPane] = useState("批注");
  const [saving,setBusy] = useState(false);
  const [pending,setPending] = useState<AbortController>();
  const [suggestion,setSuggestion] = useState("");
  const busy = saving || !!pending;
  const [error,setError] = useState("");
  const [leaving,setLeaving] = useState(false);
  const dirty = !!saved && saved.tex !== source;
  const current = previous ?? saved;
  const displayed = previous?.tex ?? source;
  const comments = current?.comments ?? [];
  const canSave = saved && !previous && dirty && source.trim() && !busy;
  useEffect(()=>()=>pending?.abort(),[pending]);
  const close = () => {
    if (!busy) dirty || note.trim() ? setLeaving(true) : onClose();
  };

  useEffect(()=>{
    const controller = new AbortController();
    modal.current?.showModal();
    loadManuscript(topicId,jobId,undefined,controller.signal).then(draft=>{
      if (!controller.signal.aborted) { setSource(draft.tex); setSaved(draft); }
    }).catch(e=>{ if (!controller.signal.aborted) setError(e.message); });
    return ()=>controller.abort();
  },[topicId,jobId]);

  function resetCursor() {
    requestAnimationFrame(()=>{
      editor.current?.setSelectionRange(0,0);
      if (editor.current) editor.current.scrollTop = 0;
    });
  }
  async function persist(tex: string, items: ManuscriptComment[], adding=false) {
    if (busy || !saved || !tex.trim()) return;
    setBusy(true);
    setError("");
    try {
      const draft = await saveManuscript(topicId,jobId,{tex,revision:saved.revision,comments:items.map(item=>{
        const pos = locateQuote(tex,item);
        return pos < 0 ? item : {...item,start:pos};
      })});
      setSaved(draft);
      setSource(draft.tex);
      setPrevious(undefined);
      if (previous) resetCursor();
      if (adding || !note) setSelection(undefined);
      if (adding) { setNote(""); setSuggestion(""); }
    } catch(e) { setError(e instanceof Error ? e.message : "保存未成功。"); }
    finally { setBusy(false); }
  }
  async function view(revision: number) {
    if (!saved) return;
    setBusy(true);
    setError("");
    try {
      setPrevious(revision===saved.revision ? undefined : await loadManuscript(topicId,jobId,revision));
      resetCursor();
    }
    catch { setError("读取版本失败。"); }
    finally { setBusy(false); }
  }
  async function importFile(input: File) {
    if (!input.name.toLowerCase().endsWith(".tex") || input.size>4_000_000) {
      setError("请选择一份 .tex 源文件，最多 100 万字符。"); return;
    }
    setBusy(true);
    try {
      const text = (await input.text()).replace(/\r\n?/g,"\n");
      if (!text.trim() || text.length>1_000_000 || /[\u0000\ufffd]/.test(text)) {
        setError("需要非空的 UTF-8 文本，最多 100 万字符。"); return;
      }
      setSource(text); setSelection(undefined); setError(""); resetCursor();
    } catch { setError("无法读取这个文件。"); }
    finally { setBusy(false); }
  }
  function select(target: HTMLTextAreaElement) {
    const start = target.selectionStart;
    const quote = target.value.slice(start,target.selectionEnd);
    if (quote.trim() && !previous && !busy && (!note || position===-1)) setSelection({start,quote});
  }
  const position = selection && locateQuote(source,selection);
  const ready = !busy && selection && position!==-1 && selection.quote.length<=4000 && !!note.trim();
  async function suggest() {
    if (!selection || !ready) return;
    const controller=new AbortController();
    setPending(controller); setError("");
    try {
      const {text}=await suggestEdit(topicId,selection.quote,note.trim(),controller.signal);
      if (!controller.signal.aborted) setSuggestion(text);
    } catch (e) {
      if (!controller.signal.aborted) setError(e instanceof Error ? e.message : "无法获取改写建议。");
    } finally { setPending(undefined); }
  }
  function accept() {
    if (!ready || !selection || !suggestion || position==null || position<0) return;
    const end=position+selection.quote.length;
    const replacement=selection.quote.replace(/\S[\s\S]*\S|\S/,()=>suggestion);
    const revised=source.slice(0,position)+replacement+source.slice(end);
    const updated=comments.map(c=>{
      const start=locateQuote(source,c);
      if (start===position && c.quote===selection.quote) return {...c,start,quote:replacement};
      return start<end ? c : {...c,start:start+replacement.length-selection.quote.length};
    });
    void persist(revised,updated,true);
  }
  function jump(start:number,length:number) {
    const field=editor.current;
    if (!field) return;
    const measure=field.cloneNode() as HTMLTextAreaElement;
    measure.style.cssText="position:absolute;visibility:hidden;height:0;min-height:0;width:"+field.offsetWidth+"px";
    measure.value=field.value.slice(0,start);
    field.after(measure);
    const y=measure.scrollHeight;
    measure.remove();
    field.focus();
    field.setSelectionRange(start,start+length);
    field.scrollTop=Math.max(0,y-field.clientHeight/2);
  }
  return createPortal(<dialog ref={modal} aria-label="LaTeX 写作" className="tex-editor"
    onCancel={e=>{e.preventDefault();close();}} onKeyDown={e=>{
      if (e.metaKey || e.ctrlKey) {
        e.stopPropagation();
        if (e.key.toLowerCase()==="s") {e.preventDefault();if (canSave) void persist(source,comments);}
      }
    }}>
    <header className="tex-top">
      <CodeXml/><strong title={title}>{title}</strong>
      {saved && <small role="status">{previous ? "只读" : busy ? "处理中…" : dirty ? "未保存" :
        saved.revision ? "本机已保存 · R"+saved.revision : "初稿"}</small>}
      <input type="file" ref={file} hidden accept=".tex" onChange={e=>{
        const value = e.target.files?.[0];
        if (value) void importFile(value);
        e.target.value="";
      }}/>
      <button title="导入 .tex" aria-label="导入 .tex" disabled={!saved || busy || dirty || !!note || !!previous}
        onClick={()=>file.current?.click()}><FileUp/><span>导入</span></button>
      <button title="下载 .tex" aria-label="下载 .tex" disabled={!displayed}
        onClick={()=>download(new Blob([displayed],{type:"application/x-tex;charset=utf-8"}),"manuscript.tex")}><Download/><span>.tex</span></button>
      <button title="保存至本机 (⌘S)" aria-label="保存至本机" className="tex-primary" disabled={!canSave}
        onClick={()=>void persist(source,comments)}><Save/>保存</button>
      <button title="关闭" aria-label="关闭写作" disabled={busy} onClick={close}><X/></button>
    </header>
    {error && <div className="tex-warning" role="alert">{error}</div>}
    {leaving && <div className="tex-warning" role="alertdialog">仍有未保存的更改
      <button onClick={()=>setLeaving(false)}>继续编辑</button><button onClick={onClose}>放弃更改</button>
    </div>}
    {saved && <div className="tex-layout" data-preview={pane==="PDF 预览"}>
      <section>
        <header>manuscript.tex<small>{displayed.split("\n").length} 行 · UTF-8</small></header>
        <textarea ref={editor} aria-label="LaTeX 源码" readOnly={!!previous || busy} maxLength={1000000}
          value={displayed} spellCheck={false} autoCapitalize="off" autoCorrect="off" onSelect={e=>select(e.currentTarget)}
          onKeyUp={e=>select(e.currentTarget)} onMouseUp={e=>select(e.currentTarget)}
          onChange={e=>{setSource(e.target.value); setSuggestion(""); if (!note) setSelection(undefined);}}/>
      </section>
      <aside>
        <nav aria-label="稿件工具">{["批注","PDF 预览","版本"].map(key=>
          <button key={key} aria-pressed={key===pane} onClick={()=>setPane(key)}>{key}
            {key==="批注" && comments.length>0 ? " · "+comments.length : ""}</button>)}
        </nav>
        {pane==="PDF 预览" ? <Preview source={displayed}/> : pane==="版本" ? <div className="tex-versions">
          {previous && <button className="tex-primary" disabled={busy || dirty || !!note.trim()}
            onClick={()=>void persist(previous.tex,previous.comments)}>恢复为新版本</button>}
          {Array.from({length:saved.revision+1},(_,i)=>saved.revision-i).map(n=>
            <button disabled={busy} key={n} aria-pressed={current?.revision===n} onClick={()=>void view(n)}>
              {n ? "本机草稿 R"+n : "初稿"}{n===saved.revision && <small>当前</small>}
            </button>)}
        </div> : <div className="tex-comments">
          {!previous && <form onSubmit={e=>{
            e.preventDefault();
            if (selection && ready && !suggestion) void persist(source,[...comments,{...selection,text:note.trim(),resolved:false}],true);
          }}>
            {selection && <blockquote className={suggestion ? "tex-original" : ""}>{selection.quote}</blockquote>}
            {suggestion ? <>
              <small>改写建议</small>
              <p className="tex-suggestion">{suggestion}</p>
              <footer>
                <button type="button" disabled={busy} onClick={()=>setSuggestion("")}>放弃建议</button>
                <button type="button" className="tex-primary" disabled={!ready} onClick={accept}>采纳并保存</button>
              </footer>
            </> : <>
            <textarea rows={4} aria-label="批注内容" maxLength={4000} value={note} disabled={!selection || busy}
              placeholder={selection ? "写下你的意见…" : "先选中左侧原文"} onChange={e=>setNote(e.target.value)}/>
            {position===-1 && <p>原文已改动，请重新选择。</p>}
            {selection && selection.quote.length>4000 && <p>请将选文缩短到 4000 字以内。</p>}
            {selection && <small className="tex-privacy">生成改写时仅发送选文和批注至模型</small>}
            {pending ? <footer><span role="status">正在改写…</span>
              <button type="button" onClick={()=>pending.abort()}>停止</button>
            </footer> : <footer>
              {selection && <button type="button" disabled={busy} onClick={()=>{setSelection(undefined);setNote("");}}>取消</button>}
              {selection && <button type="button" disabled={!ready} onClick={()=>void suggest()}>生成改写</button>}
              <button type="submit" className="tex-primary" disabled={!ready}>保存批注</button>
            </footer>}
            </>}
          </form>}
          {comments.map((c,i)=>{
            const start=locateQuote(displayed,c);
            return <article key={i} data-resolved={c.resolved}>
              <button className="tex-quote" disabled={start<0} title="定位原文"
                onClick={()=>jump(start,c.quote.length)}>{c.quote}</button>
              <p>{c.text}</p>
              <footer>{start<0 && <small>原文已改动</small>}
                {!previous && <button disabled={busy || !source.trim()} onClick={()=>void persist(source,comments.map((item,j)=>
                  j===i ? {...item,resolved:!item.resolved} : item))}><Check/>{c.resolved ? "重新打开" : "标为已解决"}</button>}
              </footer>
            </article>;
          })}
        </div>}
      </aside>
    </div>}
    {!saved && !error && <p role="status">正在读取本机草稿…</p>}
  </dialog>,document.body);
}
