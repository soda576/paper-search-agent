import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import {
  ArrowUp, Check, ChevronDown, ChevronRight, CircleAlert, Download, Ellipsis, Files,
  CodeXml, FileText, History, NotebookPen, Table2, Type
} from "lucide-react";
import { Icon } from "../WorkspaceIcons";
import {
  askStudy, cancelResearchJob, createNote, isTerminal, JOB_STATE_LABEL, listNotes, pollResearchJob, resumeStudy,
  studyExportUrl, studyHistory, type NoteRead, type ResearchPaper, type StudyParagraph, type StudyRequest, type StudySource,
  type StudyTurn, type TopicRead
} from "./api";
import { locationLabel, sourceGroups, StudySourcePanel } from "./StudySourcePanel";
import { StudyManuscript } from "./StudyManuscript";
import { MAX_TOPIC_PAPERS, studyReference } from "./studyIntent";

const formats = { comparison: "论文对照", review: "文献综述", answer: "研究回答", proposal: "研究方案" };
const outputs = { ...formats, matrix: "对照表" };
const failures: Record<string,string> = {
  STUDY_MODEL_UNAVAILABLE: "尚未配置研究模型，请在设置中连接模型服务。",
  MODEL_HTTP_ERROR: "模型服务暂时不可用，请检查模型设置或稍后重试。",
  MODEL_REQUEST_FAILED: "未能连接模型服务，请检查网络。",
  MODEL_MISMATCH: "服务返回的模型与设置不一致，本轮已停止。",
  MODEL_OUTPUT_INVALID: "模型未按要求返回可核对的内容。可缩小问题范围后重试。",
  MODEL_OUTPUT_NOT_JSON: "模型返回的内容无法解析，请重试。",
  MODEL_OUTPUT_EMPTY: "模型未返回正文，请重试。",
  STUDY_NO_EVIDENCE: "这些论文暂未取得可用原文或摘要。可在精读中补充 PDF，或重新获取。",
  STUDY_FULL_TEXT_REQUIRED: "本次限定仅用全文，暂未取得可读正文。可在精读中补充 PDF 后重试。",
  STUDY_NO_SUPPORT: "现有段落无法支持这个问题，可以调整问题或添加论文。",
  STUDY_UNSUPPORTED: "引文核对未通过，未保存未经支持的结论。",
  STUDY_SCOPE_INVALID: "指定论文不在本次研究范围内，请核对序号。"
};
const prompts = [
  ["方法对照", "逐篇对比研究问题、方法和实验依据，归纳关键差异。"],
  ["生成表格", "把这些论文按核心方法、实验设置、主要结果整理成对照表，每篇一行。缺少原文依据的格子留空。"],
  ["生成综述", "基于这些论文写一篇中文文献综述，归纳方法、主要发现与局限，标出原文依据。"],
  ["研究方案", "基于这些论文，提出一个可验证的研究问题，并给出实验设计、对照与评价指标。"],
  ["连续研究", "先把这些论文按核心方法、实验设置、主要结果整理成对照表，每篇一行。再写一篇中文文献综述，归纳不同研究路线。最后给出一份可验证的研究方案，列出对照和评价指标。逐篇给出原文依据。"]
];

function Progress({ turn, base, onCancel }: { turn: StudyTurn; base: number; onCancel: () => void }) {
  const active = !isTerminal(turn.job.state);
  const steps = turn.events.filter(e => typeof e.payload.label === "string");
  const last = steps.at(-1);
  const current = steps.filter(e => e.kind === "PLAN_UPDATED").at(-1)?.payload;
  const plan = String(current?.label).startsWith("分批核读") ? `${current?.label} · ${current?.detail}` : current?.detail;
  const sources = steps.filter(e => e.kind === "EVIDENCE_ADDED" && e.payload.detail).slice(-5);
  const batch = steps.filter(e => e.payload.total && e.payload.processed!=null).at(-1)?.payload;
  return <div className="study-progress">
    <details>
      <summary title="查看研究步骤">
        <span className="assistant-signature"><i aria-hidden="true"/>ScholarOwl</span>
        {!!turn.stage && <small>基于 V{base}</small>}
        {active && <span role="progressbar" className="study-spinner" aria-label="研究进行中"/>}
        <span role="status">{active ? String(last?.payload.label ?? "等待执行") : turn.result && steps.length
          ? `${steps.length} 步 · ${(turn.job.usage.elapsed_ms / 1000).toFixed(1)} 秒`
          : JOB_STATE_LABEL[turn.job.state]}</span>
        <ChevronDown/>
      </summary>
      <ol>{steps.map((step,i) => {
        const next = step.kind === "TOOL_STARTED" && steps.slice(i+1).find(e =>
          e.kind === "TOOL_STARTED" || e.kind === "TOOL_COMPLETED");
        const duration = next && (Date.parse(next.created_at) - Date.parse(step.created_at)) / 1000;
        return <li key={step.seq} data-kind={step.kind}>
          <span>{String(step.payload.label)}</span>
          {duration !== false && duration && duration > 0.05 ? <time>{duration.toFixed(1)} 秒</time> : null}
          {Boolean(step.payload.detail) && <small>{String(step.payload.detail)}</small>}
        </li>;
      })}</ol>
    </details>
    {active && <button type="button" onClick={onCancel}>取消研究</button>}
    {active && (!!plan || !!batch || sources.length > 0) && <section className="study-live" aria-label="本轮进展">
      {!!plan && <p>{String(plan)}</p>}
      {batch && <div className="study-batch">
        <progress aria-label="逐篇核读进度" max={Number(batch.total)} value={Number(batch.processed)}/>
        <small>已处理 {String(batch.processed)} / {String(batch.total)} 篇</small>
      </div>}
      {sources.map(e => <div key={e.seq}>
        <FileText/><span title={String(e.payload.detail)}>{String(e.payload.detail)}</span>
        <small>{String(e.payload.label)}</small>
      </div>)}
    </section>}
  </div>;
}

type Edit = { turn: StudyTurn; paragraph?: number; anchor?: StudySource };
type SourceView = { group: StudySource[]; paper: ResearchPaper; key: string; turn: StudyTurn };
type Annotation = { turn: StudyTurn; paragraph: number; key: string };
type Panel = "papers" | "notes" | "versions" | SourceView | Annotation | null;

function editLabel(turn: StudyTurn, n: number) {
  const result = turn.result;
  if (!result?.matrix) return `第 ${n} 段 · ${result?.paragraphs[n-1].heading}`;
  const cell = result.paragraphs[n-1];
  return `论文 ${result.paper_numbers?.[cell.citations[0].paper_id]} · ${cell.heading}`;
}

export function StudyDialog({topic, papers, tools, onChoose, onRead, onComplete, onModelSettings}: {
  topic: TopicRead;
  papers: ResearchPaper[];
  tools: ReactNode;
  onChoose: () => void;
  onRead: (id: string) => void;
  onComplete: () => void;
  onModelSettings?: () => void;
}) {
  const [turns, setTurns] = useState<StudyTurn[] | null>(null);
  const [notes, setNotes] = useState<NoteRead[]>([]);
  const [writing, setWriting] = useState<{title:string;jobId?:string}>();
  const [large, setLarge] = useState(()=>localStorage.getItem("scholarowl.study.large")==="1");
  const [panel, displayPanel] = useState<Panel>(null);
  const [drafts, setDrafts] = useState<Record<string,string>>({});
  const comment = panel && typeof panel === "object" && "paragraph" in panel ? panel : null;
  const remark = comment ? drafts[comment.key] ?? "" : "";
  const [viewId, setViewId] = useState("");
  const [bundleId, setBundleId] = useState("");
  const [evidence, setEvidence] = useState("");
  const [query, setQuery] = useState("");
  const [allowAbstracts,setAllowAbstracts] = useState(false);
  const [sending, setSending] = useState(false);
  const [edit, setEdit] = useState<Edit | null>(null);
  const multiStep = !edit && /再|然后|接着|随后|最后|依次|分别|并(?:且|撰写|生成)/.test(query);
  const [error, setError] = useState("");
  const [refresh, setRefresh] = useState(0);
  const input = useRef<HTMLTextAreaElement>(null);
  const scroll = useRef<HTMLDivElement>(null);
  const opener = useRef<HTMLElement | null>(null);
  const readingPosition = useRef<{element: HTMLElement; y: number} | null>(null);
  const recent = turns?.at(-1);
  const versions = turns?.filter(t => t.result) ?? [];
  const manuscript = [...versions].reverse().find(t => t.result?.format !== "answer");
  const viewing = versions.find(t => t.job.id === viewId);
  const reference = studyReference(query, versions.map(t => t.result!.format),
    viewing ? versions.indexOf(viewing) + 1 : versions.length);
  const parent = edit?.turn ?? versions[reference-1];
  const invalidReference = !edit && (reference > versions.length || (reference <= 0 && versions.length > 0));
  const running = recent && !isTerminal(recent.job.state);
  const busy = sending || running || turns === null;
  const ranks = recent?.ranks?.length === topic.paper_ids.length ? recent.ranks : undefined;
  const rankOf = (id: string) => {
    const index = topic.paper_ids.indexOf(id);
    return ranks?.[index] ?? index + 1;
  };
  const reload = () => setRefresh(n => n + 1);
  const version = (turn: StudyTurn) => versions.findIndex(v => v.job.id === turn.job.id) + 1;
  const bundle = running ? recent : turns?.find(t => t.job.id === bundleId) ?? recent;
  const series: StudyTurn[] = [];
  for (let t = bundle; t?.sequence?.length; t = turns?.find(p => p.job.id === t?.parent_id)) {
    series.unshift(t);
    if (!t.stage) break;
  }
  const next = recent?.sequence?.[(recent.stage ?? 0) + 1];
  function selectVersion(turn: StudyTurn) {
    setViewId(turn.result ? turn.job.id : "");
    if (running || series.includes(turn)) return;
    // A retried version shares its predecessors. Keep the chosen branch when browsing them.
    let end = turn;
    while (end.sequence?.length && (end.stage ?? 0) + 1 < end.sequence.length) {
      const child = [...versions].reverse().find(v => v.parent_id === end.job.id && v.stage === (end.stage ?? 0) + 1);
      if (!child) break;
      end = child;
    }
    setBundleId(end.job.id);
  }
  function showVersion(turn: StudyTurn) {
    selectVersion(turn);
    const el = document.getElementById("study-"+turn.job.id);
    el?.querySelector("details.study-output")?.setAttribute("open","");
    el?.querySelector(".study-author")?.scrollIntoView?.({block:"start"});
    setPanel(null);
  }

  useEffect(() => {
    const controller = new AbortController();
    const {signal} = controller;
    async function load() {
      let followed = false;
      while (!signal.aborted) {
        const history = await studyHistory(topic.id, signal);
        if (signal.aborted) return;
        setTurns(history);
        const last = history.at(-1);
        if (!last || isTerminal(last.job.state)) {
          if (followed || refresh > 0) onComplete();
          return;
        }
        const events = new Map(last.events.map(e => [e.seq,e]));
        const done = await pollResearchJob(last.job.id, () => {}, entries => {
          entries.forEach(e => events.set(e.seq,e));
          if (!signal.aborted) setTurns([...history.slice(0,-1), {...last, events:[...events.values()]}]);
        }, signal);
        if (!done) return;
        followed = true;
      }
    }
    void load().catch(() => {
      if (!signal.aborted) setError("研究记录暂时无法读取，重新连接后可继续查看。");
    });
    return () => controller.abort();
  }, [topic.id, refresh, onComplete]);

  useEffect(() => {
    if (viewId) return;
    const area = scroll.current;
    const turn = area?.lastElementChild;
    if (area && turn instanceof HTMLElement) area.scrollTop = turn.offsetTop - 12;
  }, [recent?.job.id,recent?.job.state,viewId]);

  useEffect(() => {
    if (panel !== "notes") return;
    const controller = new AbortController();
    listNotes(topic.id, controller.signal).then(setNotes).catch(() => {
      if (!controller.signal.aborted) setError("暂时无法读取笔记。");
    });
    return () => controller.abort();
  }, [topic.id, panel]);

  function setPanel(next: Panel) {
    // Earlier turns can gain hundreds of pixels when the reading pane narrows.
    const area = scroll.current;
    if (area && ((panel && !next) || (!panel && typeof next === "string"))) {
      const top = area.getBoundingClientRect().top;
      const blocks = area.querySelectorAll<HTMLElement>(
        ".study-question,.study-progress summary,.study-progress [open] li,.study-output > summary,.study-output[open] :is(.study-tabs,.study-prose article,tbody tr,footer)"
      );
      const element = Array.from(blocks).find(el => el.getBoundingClientRect().bottom > top + 4);
      if (element) readingPosition.current = {element,y:element.getBoundingClientRect().y};
    }
    displayPanel(next);
  }
  useLayoutEffect(() => {
    const position = readingPosition.current;
    if (position && scroll.current && position.element.isConnected) {
      scroll.current.scrollTop += position.element.getBoundingClientRect().y - position.y;
    }
    readingPosition.current = null;
    const main = scroll.current?.parentElement;
    if (!main) return;
    if (!panel) {
      const origin = opener.current;
      opener.current = null;
      if (origin?.isConnected && document.activeElement === document.body) {
        origin.focus({preventScroll:true});
        origin.scrollIntoView?.({block:"nearest",inline:"nearest"});
      }
      return;
    }
    const source = main.querySelector<HTMLElement>(".study-output button[aria-pressed=true][aria-label],.study-output button[data-annotating=true]");
    opener.current = source ?? main.querySelector<HTMLElement>(".study-top [aria-expanded=true], :focus");
    const row = source?.closest("tr");
    if (row && row.clientHeight < (scroll.current?.clientHeight ?? 0) - 50) row.scrollIntoView?.({block:"start"});
    else source?.scrollIntoView?.({block:"center",inline:"nearest"});
    main.parentElement?.querySelector<HTMLElement>(comment ? ".study-annotation textarea" : ".study-panel header button")?.focus({preventScroll:true});
    const close = (e: KeyboardEvent) => { if (e.key === "Escape" && !e.isComposing) setPanel(null); };
    window.addEventListener("keydown",close);
    return () => window.removeEventListener("keydown",close);
  }, [panel]);

  async function submit(retry?: StudyTurn, action: "retry" | "advance" | "resume" = "retry") {
    if (busy || (!retry && (comment ? !remark.trim() : !query.trim() || invalidReference))) return;
    const advance = action === "advance";
    const request: StudyRequest = retry ? {
      question:retry.question, parent_id:advance ? retry.job.id : retry.parent_id,
      stage:(retry.stage ?? 0) + Number(advance), paragraph:retry.paragraph, anchor:retry.anchor,
      ranks:retry.ranks?.length === topic.paper_ids.length ? retry.ranks : ranks
    } : comment ? {question:remark.trim(), parent_id:comment.turn.job.id, paragraph:comment.paragraph, ranks}
      : {question:query.trim(), parent_id:parent?.job.id, paragraph:edit?.paragraph, anchor:edit?.anchor, ranks};
    if (retry ? retry.allow_abstracts : !comment && multiStep && allowAbstracts) request.allow_abstracts = true;
    setSending(true);
    setError("");
    try {
      const job = retry && action==="resume" ? await resumeStudy(topic.id,retry.job.id) : await askStudy(topic.id,request);
      setViewId("");
      setBundleId("");
      setTurns(list => [...(list ?? []),{...request,sequence:retry?.sequence,job,events:[],result:null}]);
      if (!retry && comment) setDrafts(d => ({...d,[comment.key]:""}));
      else if (!retry) { setQuery(""); setEdit(null); setAllowAbstracts(false); }
      setPanel(null);
      reload();
    } catch (err) {
      setError(err instanceof Error ? err.message : "研究指令未能发送。");
      reload();
    } finally { setSending(false); }
  }
  async function cancel(turn: StudyTurn) {
    try {
      let job = await cancelResearchJob(turn.job.id);
      // A stage can finish between the last progress poll and the cancellation reaching the app.
      for (let i = (turn.stage ?? 0) + 1; (job.state === "COMPLETED" || job.state === "PARTIAL") && turn.sequence?.[i]; i++) {
        const history = await studyHistory(topic.id);
        const child = history.find(t => t.parent_id === job.id && t.stage === i);
        if (!child) break;
        job = await cancelResearchJob(child.job.id);
      }
      reload();
    } catch { setError("暂时无法取消，请检查连接。"); }
  }
  function prepare(value: string, target: Edit | null = null) {
    setQuery(value);
    setEdit(target);
    setPanel(null);
    input.current?.focus();
  }
  async function saveNote() {
    const target = comment ?? edit;
    const text = (comment ? remark : query).trim();
    if (!target || !text || sending) return;
    setSending(true);
    try {
      const location = target.paragraph ? ` · 第 ${target.paragraph} 段` : "";
      await createNote(topic.id,`V${version(target.turn)}${location}\n${text}`);
      if (comment) setDrafts(d => ({...d,[comment.key]:""}));
      else prepare("");
      setPanel("notes");
    } catch { setError("笔记未保存，批注已保留。"); } finally { setSending(false); }
  }

  const activeSource = panel && typeof panel === "object" && "group" in panel ? panel : null;
  return <main className="study-dialog" data-large={large}>
    {writing && <StudyManuscript topicId={topic.id} {...writing} onClose={()=>setWriting(undefined)}/>}
    <div className="study-main">
      <header className="study-top">
        <h1 className={bundle?.sequence?.length ? "sr-only" : undefined} title={topic.title}>
          {(viewing ?? manuscript ?? versions.at(-1))?.result?.title || topic.title}</h1>
        {!!bundle?.sequence?.length && <nav className="study-sequence" aria-label="本次研究进度">
          {bundle.sequence.map((kind,i) => {
            const step = series[i];
            const state = step?.job.state;
            return <button key={kind} type="button" disabled={!step || (!step.result && !viewing)}
              aria-current={(viewing ?? bundle) === step ? "step" : undefined}
              title={state ? JOB_STATE_LABEL[state] : "待执行"}
              data-state={state} onClick={() => showVersion(step)}>
              {i > 0 && <ChevronRight className="sequence-arrow"/>}
              <span aria-hidden="true">{state === "COMPLETED" ? <Check/> :
                state && !isTerminal(state) ? <i className="study-spinner"/> : state ? <CircleAlert/> : i+1}</span>
              {outputs[kind]}{step?.result && <small>V{version(step)}</small>}
            </button>;
          })}
          {series.length === bundle.sequence.length && series.every(t => t.result && t.result.evidence_start!==0) &&
            <a href={studyExportUrl(bundle.job.id,"zip")} aria-label="打包导出" title="打包导出" download>
              <Download/><span>打包导出</span></a>}
        </nav>}
        <button type="button" aria-expanded={panel === "papers"} onClick={() => setPanel(panel === "papers" ? null : "papers")}>
          <Icon name="book"/>{papers.length} 篇论文</button>
        <button type="button" aria-expanded={panel === "versions"} onClick={() => setPanel(panel === "versions" ? null : "versions")}>
          <History/>成果{versions.length > 0 ? ` · ${versions.length}` : ""}</button>
        <details className="study-tools" onBlur={e => {
          if (!e.currentTarget.contains(e.relatedTarget)) e.currentTarget.open = false;
        }} onKeyDown={e => {
          if (e.key === "Escape") {
            e.stopPropagation();
            e.currentTarget.open = false;
            e.currentTarget.querySelector("summary")?.focus();
          }
        }}>
          <summary aria-label="研究工具" title="研究工具"><Ellipsis/></summary>
          <nav aria-label="专题导航" onClick={e => e.currentTarget.closest("details")!.open = false}>
            <button type="button" onClick={() => setPanel("notes")}><NotebookPen/>研究笔记</button>
            <button type="button" onClick={()=>{setPanel(null);setWriting({title:topic.title});}}><CodeXml/>本地草稿</button>
            <button type="button" aria-pressed={large} onClick={()=>{
              setLarge(!large);
              localStorage.setItem("scholarowl.study.large",large?"0":"1");
            }}><Type/>{large?"标准字号":"大字号"}</button>
            {tools}
          </nav>
        </details>
      </header>
      <div ref={scroll} className="study-scroll">
        {turns === null && !error && <p role="status">正在读取研究对话…</p>}
        {turns?.length === 0 && <section className="study-empty">
          <div className="assistant-signature"><i aria-hidden="true"/>ScholarOwl</div>
          <h2>{papers.length ? "从这些论文开始研究" : "选择研究论文"}</h2>
          {papers.length === 0 ? <button type="button" className="btn ghost" onClick={onChoose}>从论文库选择</button> :
            <button type="button" onClick={()=>setPanel("papers")} className="text-button">{papers.length} 篇论文 · 查看范围</button>}
        </section>}
        {turns?.map((turn,i) => {
          const {job,result} = turn;
          const showTable = evidence === job.id;
          const paperNumber = (id: string) => result?.paper_numbers?.[id] ??
            turn.ranks?.[topic.paper_ids.indexOf(id)] ?? rankOf(id);
          const base = versions.findIndex(t => t.job.id === turn.parent_id) + 1;
          const original = turn.paragraph && versions[base-1]?.result?.paragraphs[turn.paragraph-1];
          const failed = isTerminal(job.state) && !result;
          const abstracts = result?.gaps.length && result.gaps.every(g => g.startsWith("仅依据摘要 · "))
            ? result.gaps.length : 0;
          const matrix = result?.matrix;
          const missing = matrix && !turn.paragraph && job.state==="PARTIAL"
            ? matrix.paper_ids.length * matrix.columns.length - result.paragraphs.length : 0;
          const split = result?.evidence_start;
          const body = result?.paragraphs.slice(0,split ?? undefined) ?? [];
          const appendix = split == null ? [] : result!.paragraphs.slice(split);
          const cited = (blocks: StudyParagraph[]) => new Set(blocks.flatMap(p => p.citations.map(c => c.paper_id))).size;
          const content = (block: StudyParagraph, b: number) => {
            const rank = paperNumber(block.citations[0].paper_id);
            const isRow = split != null && b >= split;
            const commentKey = job.id + ":" + b;
            const previous = result?.paragraphs[b-1];
            const continuation = !matrix && !isRow && !!block.heading && previous?.heading === block.heading
              && previous.inference === block.inference;
            const pen = <button type="button" title="批注并改写" disabled={busy}
              aria-label={matrix ? `批注论文 ${rank} 的${block.heading}` : `批注第 ${b+1} 段`}
              data-annotating={comment?.key===commentKey}
              onClick={() => setPanel({turn,paragraph:b+1,key:commentKey})}><Icon name="pen"/></button>;
            const inference = block.inference && <span className="study-inference">推论</span>;
            return <article key={b} className={continuation ? "study-continuation" : undefined}>
              {!matrix && <header>
                {!continuation && <>{inference}<h3>{isRow ? `[${rank}] ${papers.find(p=>p.id===block.citations[0].paper_id)?.candidate.title ?? block.heading}`
                  : block.heading || `第 ${b+1} 段`}</h3></>}
                {pen}
              </header>}
              <p>{(matrix || continuation) && inference}{block.text}</p>
              {original && b+1 === turn.paragraph && <details className="study-diff">
                <summary>对照 V{base} {matrix ? "原值" : "原段"}</summary>
                <blockquote>{original.text}</blockquote>
              </details>}
              <div className="study-citations">{sourceGroups(block.citations).map((group,k) => {
                const c = group[0];
                const paper = papers.find(p => p.id === c.paper_id);
                const label = locationLabel(c);
                const key = [job.id,b,k].join("-");
                if (!paper) return <span key={key}>来源暂不可用</span>;
                return <button type="button" key={key} title={paper.candidate.title}
                  aria-label={`${paper.candidate.title} · ${label}`} aria-pressed={key === activeSource?.key}
                  onClick={() => setPanel(key === activeSource?.key ? null : {group,paper,key,turn})}>
                  {!matrix && <span>{paperNumber(paper.id)}</span>}{label}
                </button>;
              })}{matrix && pen}</div>
            </article>;
          };
          return <section className="study-turn" key={job.id} id={"study-"+job.id}>
            {!turn.stage && <div className="study-question">
              {base > 0 && <small>基于 V{base}{turn.paragraph && ` · ${editLabel(versions[base-1],turn.paragraph)}`}</small>}
              <p>{turn.question}</p>
              {turn.anchor && <blockquote>{turn.anchor.quote}</blockquote>}
            </div>}
            <header className="study-author">
              <Progress turn={turn} base={base} onCancel={() => void cancel(turn)}/>
            </header>
            {turn === recent && job.state === "PARTIAL" && !!turn.sequence?.length && (next || !abstracts) && <div className="study-pause">
              <span>{abstracts ? `${abstracts} 篇仅有摘要，已暂停` : next ? "证据不全，已暂停" : "部分内容缺少依据"}</span>
              {!missing && <button type="button" disabled={busy} onClick={() => void submit(turn)}>重新核对本步</button>}
              {next && result?.evidence_start !== 0 && <button type="button" disabled={busy} onClick={() => void submit(turn,"advance")}>
                继续生成{outputs[next]}</button>}
            </div>}
            {failed && <div className="study-failed" role={turn === recent ? "status" : undefined}>
              <span>{job.state === "CANCELLED" ? "本轮已取消" : job.state === "INTERRUPTED" ? "上次研究中断" :
                job.state === "BUDGET_EXHAUSTED" ? "已达到本轮研究限额，请缩小论文范围再试。" :
                failures[job.error_code ?? ""] ?? "未能完成这次研究。"}</span>
              {onModelSettings && ["STUDY_MODEL_UNAVAILABLE","MODEL_MISMATCH","MODEL_HTTP_ERROR"].includes(job.error_code ?? "") &&
                <button type="button" onClick={onModelSettings}><Icon name="settings"/>模型设置</button>}
              {!!turn.processed && <button type="button" disabled={busy} onClick={()=>void submit(turn,"resume")}>
                继续研究 · 已处理 {turn.processed} 篇</button>}
              <button type="button" onClick={() => void submit(turn)} disabled={busy}>{turn.processed ? "从头重试" : "重试"}</button>
              {papers.length > 0 && <button type="button" onClick={() => onRead(papers[0].id)}>精读原文</button>}
            </div>}
            {result && <details className="study-output" open={i === turns.length-1}>
              <summary onClick={e => {
                if (!e.currentTarget.parentElement?.hasAttribute("open")) selectVersion(turn);
              }}><span>V{version(turn)} · {formats[result.format]}</span><strong>{result.title}</strong>
                <ChevronDown/></summary>
              <div className="study-tabs">
                <button type="button" aria-pressed={!showTable} onClick={() => setEvidence("")}>
                  {matrix ? <><Table2/>对照表</> : <><FileText/>正文</>}</button>
                <button type="button" aria-pressed={showTable} onClick={() => setEvidence(job.id)}><Files/>证据表</button>
                {!matrix && <button type="button" onClick={()=>{
                  setPanel(null);setWriting({jobId:job.id,title:result.title});
                }}><CodeXml/>LaTeX 写作</button>}
                {missing>0 && <button type="button" className="study-coverage" disabled={busy}
                  onClick={()=>void submit(turn,"resume")}>补核 {missing} 个空项</button>}
                {!!result.gaps.length && <button type="button" className="study-limit" onClick={()=>{
                  const gaps = document.querySelector<HTMLDetailsElement>(`#study-${job.id} .study-gaps`);
                  if (gaps) { gaps.open = true; gaps.scrollIntoView?.({block:"nearest"}); }
                }}>{abstracts ? `${abstracts} 篇仅有摘要` : `部分完成 · ${result.gaps.length} 项限制`}</button>}
                <span>{appendix.length ? `正文引用 ${cited(body)} 篇` : `${cited(body)} 篇引用`}</span>
                {!showTable && !!appendix.length && <button type="button" className="study-coverage"
                  aria-label={`查看 ${cited(appendix)} 篇逐篇依据`} onClick={()=>{
                    const list=document.querySelector<HTMLDetailsElement>(`#study-${job.id} .study-appendix`);
                    if (list) { list.open=true; list.scrollIntoView?.({block:"start"}); }
                  }}>逐篇依据 {cited(appendix)} 篇<ChevronDown/></button>}
                {showTable && <a download aria-label={`导出 V${version(turn)} CSV`}
                  href={studyExportUrl(job.id,"csv")}><Download/>导出 CSV</a>}
                {!showTable && matrix && <a download aria-label={`导出 V${version(turn)} 对照表 CSV`}
                  href={studyExportUrl(job.id,"matrix")}><Download/>导出对照表</a>}
              </div>
              {showTable ? <table className="study-evidence" aria-label={`V${version(turn)} 证据表`}>
                <thead><tr><th>论点</th><th>文献</th><th>原文依据</th></tr></thead>
                <tbody>{result.paragraphs.flatMap((block,b) =>
                  sourceGroups(block.citations).map((group,k) => {
                    const c = group[0];
                    const paper = papers.find(p => p.id === c.paper_id);
                    const key = [job.id,b,k].join("-");
                    return <tr key={key}>
                      <td><strong>{block.heading || `第 ${b+1} 段`}</strong>
                        <small title={block.text}>{block.inference && "推论 · "}{block.text}</small></td>
                      <td>{paper ? <button type="button" aria-pressed={key === activeSource?.key}
                        aria-label={`${paper.candidate.title} · ${locationLabel(c)}`}
                        onClick={() => setPanel({group,paper,key,turn})}>
                        <span>{paperNumber(c.paper_id)} · {locationLabel(c)}</span>
                        <small title={paper.candidate.title}>{paper.candidate.title}</small></button>
                        : "来源暂不可用"}</td>
                      <td><button type="button" disabled={!paper} onClick={() => paper && setPanel({group,paper,key,turn})}
                        title="查看原文"><span>{group.map(q=>q.quote).join(" … ")}</span></button></td>
                    </tr>;
                  })
                )}</tbody>
              </table> : matrix ? <div className="study-matrix">
                <table aria-label={`V${version(turn)} 论文对照表`}>
                  <thead><tr><th scope="col">论文</th>
                    {matrix.columns.map(c=><th key={c} scope="col">{c}</th>)}</tr></thead>
                  <tbody>{matrix.paper_ids.map(pid => {
                    const paper = papers.find(p=>p.id===pid)?.candidate;
                    return <tr key={pid}>
                      <th scope="row" title={paper?.title}>
                        <small>{paperNumber(pid)}{paper?.year && ` · ${paper.year}`}</small>
                        <span>{paper?.title.split(/[:：]/)[0] || "论文"}</span>
                      </th>
                      {matrix.columns.map(c=>{
                        const b = result.paragraphs.findIndex(p=>p.heading===c && p.citations[0]?.paper_id===pid);
                        return <td key={c} data-column={c}>{b < 0 ? <small>未核实</small> : content(result.paragraphs[b],b)}</td>;
                      })}
                    </tr>;
                  })}</tbody>
                </table>
              </div> : <div className="study-prose">{body.map(content)}
                {!!appendix.length && <details className="study-appendix" open={split === 0 || undefined}>
                  <summary>逐篇依据 · {cited(appendix)} 篇<ChevronDown/></summary>
                  {appendix.map((block,i)=>content(block,body.length+i))}
                </details>}
              </div>}
              {!!result.gaps.length && <details className="study-gaps"><summary>证据范围 · {abstracts ?
                `${abstracts} 篇仅有摘要` : `${result.gaps.length} 项限制`}</summary>
                {result.gaps.map((gap,g) => <p key={g}>{gap}</p>)}
                {turn===recent && !!abstracts && !next &&
                  <button type="button" disabled={busy} onClick={()=>void submit(turn)}>重新核对本步</button>}
              </details>}
              <footer>
                <button type="button" disabled={busy} onClick={() => prepare("", {turn})}><Icon name="pen"/>基于此版修改</button>
                {(["pdf","md","tex","bib"] as const).map(ext => <a key={ext} download
                  aria-label={`导出 V${version(turn)} ${ext.toUpperCase()}`}
                  href={studyExportUrl(job.id,ext)}>{({pdf:"PDF",md:"Markdown",tex:"LaTeX",bib:"BibTeX"})[ext]}</a>)}
              </footer>
            </details>}
          </section>;
        })}
      </div>
      {!comment && <div className="study-composer">
        {error && <div role="alert" className="study-failed">{error}
          <button type="button" onClick={() => {setError("");reload();}}>重新连接</button>
        </div>}
        <form onSubmit={e => {e.preventDefault();void submit();}}>
          {edit && <div className="study-target">
            <span title={edit.anchor?.quote}>V{version(edit.turn)} {edit.anchor
              ? ` · ${locationLabel(edit.anchor)} · “${edit.anchor.quote}”`
              : edit.paragraph ? ` · ${editLabel(edit.turn,edit.paragraph)}` : " · 全文"}</span>
            {!edit.anchor && <button type="button" disabled={!query.trim()} onClick={() => void saveNote()}>存为笔记</button>}
            <button type="button" aria-label="取消批注" onClick={() => setEdit(null)}><Icon name="close"/></button>
          </div>}
          <textarea ref={input} rows={2} maxLength={4000} value={query} aria-label="研究指令"
            placeholder={edit ? "写下修改意见…" : "继续提问，或描述希望生成的研究成果…"}
            onChange={e => setQuery(e.target.value)}
            onKeyDown={e => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing && e.nativeEvent.keyCode !== 229) {
                e.preventDefault();
                if (papers.length) void submit();
              }
            }}/>
          {multiStep && <div className="study-intent">
            <label><input type="checkbox" checked={allowAbstracts} disabled={busy}
              onChange={e=>setAllowAbstracts(e.target.checked)}/>缺全文时用摘要继续</label>
          </div>}
          <div className="study-send">
            <button type="button" onClick={onChoose} disabled={busy || papers.length >= MAX_TOPIC_PAPERS} title="从论文库添加论文">
              <Icon name="add"/>添加论文</button>
            {invalidReference ? <span role="alert">没有对应的研究版本</span>
              : parent && <span>基于 V{version(parent)}</span>}
            {!busy && !edit && !query && papers.length > 0 && <div className="study-prompts">
              {prompts.map(([label,question]) => <button type="button" key={label} title={question}
                onClick={() => prepare(question)}>{label}</button>)}
            </div>}
            <button type="submit" className="search-button" aria-label="发送研究指令"
              disabled={!papers.length || !query.trim() || busy || invalidReference}>
              <ArrowUp/>
            </button>
          </div>
        </form>
      </div>}
    </div>
    {panel && <div className="study-backdrop" aria-hidden="true" onClick={() => setPanel(null)}/>}
    {comment && <aside className="study-panel study-annotation" aria-label="段落批注">
      <header><h2><NotebookPen/>批注</h2>
        <button type="button" aria-label="关闭批注" onClick={()=>setPanel(null)}><Icon name="close"/></button>
      </header>
      <div>
        <strong>V{version(comment.turn)} · {editLabel(comment.turn,comment.paragraph)}</strong>
        <blockquote>{comment.turn.result!.paragraphs[comment.paragraph-1].text}</blockquote>
        <textarea rows={6} maxLength={4000} disabled={sending} aria-label="研究指令" placeholder="写下批注或修改要求…"
          value={remark} onChange={e=>setDrafts({...drafts,[comment.key]:e.target.value})}/>
        {error && <p role="alert">{error}</p>}
        <footer>
          <button type="button" disabled={sending || !remark.trim()} onClick={()=>void saveNote()}>保存批注</button>
          <button type="button" aria-label="发送研究指令" className="text-button" disabled={busy || !remark.trim()}
            onClick={()=>void submit()}>按批注改写<ArrowUp/></button>
        </footer>
      </div>
    </aside>}
    {activeSource && <StudySourcePanel key={activeSource.key} paper={activeSource.paper} citations={activeSource.group}
      onClose={() => setPanel(null)} onQuote={anchor => {
        prepare(query || "请结合上下文解释这段原文。", {turn:activeSource.turn,anchor});
      }}/>}
    {typeof panel === "string" && <aside className="study-panel study-list" aria-label="研究资料">
      <header><h2>{panel === "papers" ? <Icon name="book"/> : panel === "versions" ? <History/> : <NotebookPen/>}
        {{papers:"研究论文", versions:"研究成果",notes:"研究笔记"}[panel]}</h2>
        <button type="button" className="icon-btn" aria-label="关闭资料" onClick={() => setPanel(null)}><Icon name="close"/></button></header>
      {panel === "papers" && <>
        {papers.map(p => <button type="button" key={p.id} onClick={() => onRead(p.id)}>
          <small>第 {rankOf(p.id)} 篇 · 精读 ↗</small><strong>{p.candidate.title}</strong>
        </button>)}
        <button type="button" disabled={busy || papers.length >= MAX_TOPIC_PAPERS} onClick={onChoose}>＋ 从论文库添加</button>
      </>}
      {panel === "versions" && (!versions.length ? <p>还没有已完成的成果</p> :
        [...versions].reverse().map(turn => <button type="button" key={turn.job.id}
          aria-current={turn === (viewing ?? versions.at(-1)) ? "true" : undefined} onClick={() => showVersion(turn)}>
          <small>V{version(turn)} · {formats[turn.result!.format]} · {new Date(turn.job.updated_at).toLocaleDateString()}</small>
          <strong>{turn.result?.title}</strong>
        </button>))}
      {panel === "notes" && (!notes.length ? <p>还没有保存的批注</p> : [...notes].reverse().map(note =>
        <button key={note.id} type="button" onClick={() => {
          const match = note.text.match(/^V(\d+)(?: · 第 (\d+) 段)?\n/);
          const turn = match && versions[Number(match[1])-1];
          const paragraph=Number(match?.[2]);
          const value=match ? note.text.slice(match[0].length) : note.text;
          if (turn && turn.result?.paragraphs[paragraph-1]) {
            const key=turn.job.id+":"+(paragraph-1);
            const root=document.getElementById("study-"+turn.job.id);
            root?.querySelector(".study-output")?.setAttribute("open","");
            if (paragraph>(turn.result.evidence_start ?? Infinity)) root?.querySelector(".study-appendix")?.setAttribute("open","");
            setEvidence("");
            setDrafts(d=>({...d,[key]:d[key] || value}));
            setPanel({turn,paragraph,key});
          } else prepare(value,turn ? {turn} : null);
        }}>{note.text}</button>))}
    </aside>}
  </main>;
}
