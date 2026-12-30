// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { StudyDialog } from "./StudyDialog";
import type { ResearchPaper, TopicRead } from "./api";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

it("opens matrix sources, edits the correct cell and exports the sheet independently of evidence", async () => {
  const papers: ResearchPaper[] = ["Alpha: A test","Beta: Another study"].map((title, i) => ({
    id:"p"+i,aliases:[],created_at:"2026-01-01",
    candidate:{id:"p"+i,title,authors:[],year:2024,abstract:"Original paper evidence",
      venue:null,doi:null,source_url:"https://example.org/"+i}
  }));
  const topic = { id:"t", paper_ids:papers.map(p=>p.id),title:"Reader" } as TopicRead;
  const cite = {paper_id:"p1",document_id:null,page:null,start:0,end:8,quote:"Original"};
  const first = {job:{id:"draft",state:"PARTIAL",usage:{elapsed_ms:1100}},events:[],question:"生成对照表",
    ranks:[2,6],result:{title:"Reader",format:"comparison",gaps:["未核实"],paper_numbers:{p0:2,p1:6},
      matrix:{columns:["实验方法","评价指标"],paper_ids:["p0","p1"]},
      paragraphs:[{heading:"实验方法",text:"对照实验",inference:false,citations:[cite]}]}};
  const sent:unknown[] = [];
  vi.stubGlobal("fetch",vi.fn(async (input:string, init?:RequestInit) => {
    expect(String(input)).toMatch(/topics\/t\/dialog$/);
    if (init?.method === "POST") sent.push(JSON.parse(String(init.body)));
    return new Response(JSON.stringify(init?.method==="POST"?{id:"reply",state:"QUEUED"}:[first]));
  }));
  render(<StudyDialog topic={topic} papers={papers} tools={null} onComplete={vi.fn()}
    onRead={vi.fn()} onChoose={vi.fn()}/>);
  const table = await screen.findByRole("table",{name:"V1 论文对照表"});
  expect(screen.getByRole("button",{name:"补核 3 个空项"})).toBeTruthy();
  expect(within(table).getAllByRole("row")).toHaveLength(3);
  expect(within(table).getAllByText("未核实")).toHaveLength(3);
  expect(screen.getByRole("link",{name:"导出 V1 对照表 CSV"}).getAttribute("href")).toContain("format=matrix");
  const origin = within(table).getByRole("button",{name:/Beta.*摘要/});
  origin.focus();
  fireEvent.click(origin);
  await waitFor(()=>expect(document.querySelector("mark")?.textContent).toBe("Original"));
  expect(document.activeElement).toBe(screen.getByRole("button",{name:"关闭原文"}));
  fireEvent.keyDown(document.activeElement!,{key:"Escape"});
  expect(document.activeElement).toBe(origin);
  expect(origin.getAttribute("aria-pressed")).toBe("false");
  fireEvent.click(screen.getByRole("button",{name:"证据表"}));
  expect(screen.getByRole("link",{name:"导出 V1 CSV"}).getAttribute("href")).toContain("format=csv");
  fireEvent.click(screen.getByRole("button",{name:"对照表"}));
  fireEvent.click(screen.getByRole("button",{name:"批注论文 6 的实验方法"}));
  expect(screen.getByRole("complementary",{name:"段落批注"}).textContent).toContain("对照实验");
  expect(screen.getByText(/V1 · 论文 6 · 实验方法/)).toBeTruthy();
  fireEvent.change(screen.getByRole("textbox",{name:"研究指令"}),{target:{value:"请简化"}});
  fireEvent.click(screen.getByRole("button",{name:"发送研究指令"}));
  await waitFor(()=>expect(sent[0]).toMatchObject({paragraph:1,parent_id:"draft",ranks:[2,6]}));
});

const sequenceTopic = {id:"t",paper_ids:["p0"],title:"Reader"} as TopicRead;
const sequencePapers = [{id:"p0",candidate:{title:"Paper"}}] as ResearchPaper[];

it("keeps coverage separate and saves the original appendix index without overwriting the question", async()=>{
  const papers = [...sequencePapers, {id:"p1",candidate:{title:"Other paper"}} as ResearchPaper];
  const paragraphs = ["p0","p0","p1"].map((paper_id,i)=>({
    heading:i===0?"正文":"逐篇依据",text:"段落 "+i,inference:false,
    citations:[{paper_id,document_id:null,page:null,start:0,end:5,quote:"Paper"}]
  }));
  const turn={job:{id:"draft",state:"COMPLETED",usage:{elapsed_ms:100}},events:[],question:"写综述",
    result:{title:"综述",format:"review",paragraphs,evidence_start:1,gaps:[]}};
  const notes:{id:string;text:string}[]=[];
  vi.stubGlobal("fetch",vi.fn(async(input:string,init?:RequestInit)=>{
    if (!input.endsWith("/notes")) return Response.json([turn]);
    if (init?.method!=="POST") return Response.json(notes);
    notes.push({id:"n",text:JSON.parse(String(init.body)).text});
    return Response.json(notes[0]);
  }));
  render(<StudyDialog topic={{...sequenceTopic,paper_ids:["p0","p1"]}} papers={papers} tools={null}
    onComplete={vi.fn()} onRead={vi.fn()} onChoose={vi.fn()}/>);
  await screen.findByText("正文引用 1 篇");
  fireEvent.change(screen.getByLabelText("研究指令"),{target:{value:"下一个问题"}});
  const appendix = screen.getByText("逐篇依据 · 2 篇").closest("details")!;
  expect(appendix.open).toBe(false);
  fireEvent.click(screen.getByRole("button",{name:"查看 2 篇逐篇依据"}));
  expect(appendix.open).toBe(true);
  expect(within(appendix).getByRole("heading",{name:/Other paper/})).toBeTruthy();
  fireEvent.click(screen.getByRole("button",{name:"批注第 3 段"}));
  fireEvent.change(screen.getByLabelText("研究指令"),{target:{value:"核实原句"}});
  fireEvent.click(screen.getByRole("button",{name:"保存批注"}));
  await screen.findByRole("button",{name:/核实原句/});
  expect(notes[0].text).toBe("V1 · 第 3 段\n核实原句");
  expect((screen.getByLabelText("研究指令") as HTMLTextAreaElement).value).toBe("下一个问题");
  appendix.open=false;
  fireEvent.click(screen.getByRole("button",{name:/核实原句/}));
  expect(appendix.open).toBe(true);
  expect(screen.getByRole("complementary",{name:"段落批注"}).textContent).toContain("段落 2");
  expect((screen.getByLabelText("研究指令") as HTMLTextAreaElement).value).toBe("核实原句");
  fireEvent.click(screen.getByRole("button",{name:"关闭批注"}));
  expect((screen.getByLabelText("研究指令") as HTMLTextAreaElement).value).toBe("下一个问题");
});

it("groups consecutive prose headings without merging citations, inference labels or edit targets", async()=>{
  const cite={paper_id:"p0",document_id:null,page:null,start:0,end:5,quote:"Paper"};
  const paragraphs=["文献依据","文献依据","文献依据","对照","文献依据"].map((heading,i)=>({
    heading,text:"段落 "+i,inference:i===2,citations:[cite]
  }));
  const turn={job:{id:"draft",state:"COMPLETED",usage:{elapsed_ms:100}},events:[],question:"写研究方案",
    result:{title:"方案",format:"proposal",paragraphs,gaps:[]}};
  vi.stubGlobal("fetch",vi.fn(async()=>Response.json([turn])));
  render(<StudyDialog topic={sequenceTopic} papers={sequencePapers} tools={null}
    onComplete={vi.fn()} onRead={vi.fn()} onChoose={vi.fn()}/>);
  await screen.findByRole("heading",{name:"方案"});
  expect(screen.getAllByRole("heading",{name:"文献依据"})).toHaveLength(3);
  expect(screen.getAllByRole("button",{name:/Paper.*摘要/})).toHaveLength(5);
  expect(screen.getByText("推论")).toBeTruthy();
  fireEvent.click(screen.getByRole("button",{name:"批注第 2 段"}));
  expect(screen.getByText(/V1 · 第 2 段 · 文献依据/)).toBeTruthy();
});

const instruction = "先生成对照表，再写综述，最后给出研究方案。";
function stage(n: number, state: string) {
  const sequence = ["matrix","review","proposal"];
  return {question:instruction,job:{id:"job"+n,state,usage:{elapsed_ms:1000}},stage:n,sequence,
    parent_id:n ? "job"+(n-1) : null,ranks:[4],events:[],result:!["COMPLETED","PARTIAL"].includes(state)?null:{
      paragraphs:[],gaps:state==="PARTIAL"?["仅依据摘要"]:[],format:["comparison","review","proposal"][n],title:"稿件 "+n}};
}

it("keeps tracking the requested outputs across jobs and shows the user's message only once",async()=>{
  let current=0;
  vi.stubGlobal("fetch",vi.fn(async(input:string)=>{
    const url=String(input);
    if(url.endsWith("/dialog")) return Response.json(Array.from({length:Math.min(3,current+1)},(_,i)=>
      stage(i,i===current?"RUNNING":"COMPLETED")));
    if(url.includes("/events?"))return Response.json([]);
    expect(url).toMatch(/\/jobs\/job[012]$/);
    return Response.json(stage(current++,"COMPLETED").job);
  }));
  render(<StudyDialog topic={sequenceTopic} papers={sequencePapers} tools={null}
    onComplete={vi.fn()} onRead={vi.fn()} onChoose={vi.fn()}/>);
  const bar=await screen.findByRole("navigation",{name:"本次研究进度"});
  await waitFor(()=>expect(current).toBe(3));
  await screen.findByRole("heading",{name:"稿件 2"});
  expect(screen.getAllByText(instruction)).toHaveLength(1);
  expect(within(bar).getAllByRole("button").map(b=>(b as HTMLButtonElement).disabled)).toEqual([false,false,false]);
  expect(screen.getByRole("link",{name:"打包导出"}).getAttribute("href")).toContain("jobs/job2/export?format=zip");
  const scroll = vi.fn();
  Object.defineProperty(document.querySelector(".study-author"),"scrollIntoView",{value:scroll});
  fireEvent.click(within(bar).getAllByRole("button")[0]);
  expect(scroll).toHaveBeenCalled();
  expect(screen.getByRole("heading",{name:"稿件 0"})).toBeTruthy();
  expect(screen.getByText("基于 V1",{selector:".study-send span"})).toBeTruthy();
  fireEvent.change(screen.getByRole("textbox",{name:"研究指令"}),{target:{value:"基于 V2 再写一段"}});
  expect(screen.getByText("基于 V2",{selector:".study-send span"})).toBeTruthy();
});

it("marks the selected output in the archive and restores focus after closing it",async()=>{
  vi.stubGlobal("fetch",vi.fn(async()=>Response.json([0,1,2].map(i=>stage(i,"COMPLETED")))));
  render(<StudyDialog topic={sequenceTopic} papers={sequencePapers} tools={null}
    onComplete={vi.fn()} onRead={vi.fn()} onChoose={vi.fn()}/>);
  const opener=await screen.findByRole("button",{name:"成果 · 3"});
  opener.focus();
  fireEvent.click(opener);
  expect(opener.getAttribute("aria-expanded")).toBe("true");
  const panel=within(screen.getByRole("complementary",{name:"研究资料"}));
  expect(panel.getByRole("button",{name:/稿件 2/}).getAttribute("aria-current")).toBe("true");
  fireEvent.click(panel.getByRole("button",{name:"关闭资料"}));
  expect(opener.getAttribute("aria-expanded")).toBe("false");
  expect(document.activeElement).toBe(opener);
});

it("offers the model settings for an unconfigured service without submitting a retry",async()=>{
  const open = vi.fn();
  const failed=stage(0,"FAILED");
  const fetch = vi.fn(async()=>Response.json([{...failed,job:{...failed.job,error_code:"STUDY_MODEL_UNAVAILABLE"}}]));
  vi.stubGlobal("fetch",fetch);
  render(<StudyDialog topic={sequenceTopic} papers={sequencePapers} tools={null}
    onComplete={vi.fn()} onRead={vi.fn()} onChoose={vi.fn()} onModelSettings={open}/>);
  fireEvent.click(await screen.findByRole("button",{name:"模型设置"}));
  expect(open).toHaveBeenCalledOnce();
  expect(fetch).toHaveBeenCalledOnce();
});

it("resumes a saved batch without resending the question or the selected papers",async()=>{
  const sent:string[]=[];
  const failed={...stage(0,"INTERRUPTED"),processed:6};
  vi.stubGlobal("fetch",vi.fn(async(url:string,init?:RequestInit)=>{
    if (init?.method!=="POST") return Response.json([failed]);
    sent.push(url);
    return Response.json({...failed.job,id:"later",state:"QUEUED"});
  }));
  render(<StudyDialog topic={sequenceTopic} papers={sequencePapers} tools={null}
    onComplete={vi.fn()} onRead={vi.fn()} onChoose={vi.fn()}/>);
  fireEvent.click(await screen.findByRole("button",{name:"继续研究 · 已处理 6 篇"}));
  await waitFor(()=>expect(sent).toEqual(["/api/v1/research/topics/t/dialog/job0/resume"]));
});

it("shows the actual plan and source while reading, without expanding the entire log",async()=>{
  const job = stage(0,"RUNNING");
  const events = [
    {seq:1,kind:"PLAN_UPDATED",payload:{label:"研究计划",detail:"阅读 → 逐段核对"}},
    {seq:2,kind:"EVIDENCE_ADDED",payload:{label:"原文 · 第 4 页",detail:"实际返回的题名"}},
    {seq:3,kind:"TOOL_COMPLETED",payload:{label:"已处理 6 / 50 篇",processed:6,total:50}},
    {seq:4,kind:"TOOL_STARTED",payload:{label:"撰写论文对照表"}}
  ];
  vi.stubGlobal("fetch",vi.fn(async(input:string)=>{
    if(String(input).endsWith("/dialog"))return Response.json([{...job,events}]);
    return new Promise(()=>{});
  }));
  render(<StudyDialog topic={sequenceTopic} papers={sequencePapers} tools={null}
    onComplete={vi.fn()} onRead={vi.fn()} onChoose={vi.fn()}/>);
  const live=await screen.findByRole("region",{name:"本轮进展"});
  expect(live.textContent).toContain("阅读 → 逐段核对");
  expect(live.textContent).toContain("实际返回的题名");
  expect(live.textContent).toContain("原文 · 第 4 页");
  const bar=within(live).getByRole("progressbar",{name:"逐篇核读进度"}) as HTMLProgressElement;
  expect([bar.value,bar.max]).toEqual([6,50]);
  expect(screen.getByRole("status").textContent).toContain("撰写论文对照表");
});

it.each([true,false])("cancels across a step change only in the same sequence (%s)",async linked=>{
  const calls:string[]=[];
  vi.stubGlobal("fetch",vi.fn(async(input:string)=>{
    const url=String(input);
    if(url.endsWith("/dialog")){
      if(!calls.length)return Response.json([stage(0,"RUNNING")]);
      const next={...stage(1,calls.length===2?"CANCELLED":"RUNNING"),parent_id:linked?"job0":"other"};
      return Response.json([stage(0,"COMPLETED"),next]);
    }
    if(url.includes("/events?"))return Response.json([]);
    const n=url.includes("job1")?1:0;
    if(!url.endsWith("/cancel"))return Response.json(stage(n,"RUNNING").job);
    calls.push("job"+n);
    return Response.json(stage(n,n===0?"COMPLETED":"CANCELLED").job);
  }));
  render(<StudyDialog topic={sequenceTopic} papers={sequencePapers} tools={null}
    onComplete={vi.fn()} onRead={vi.fn()} onChoose={vi.fn()}/>);
  fireEvent.click(await screen.findByRole("button",{name:"取消研究"}));
  await screen.findByRole("heading",{name:"稿件 0"});
  expect(calls).toEqual(linked?["job0","job1"]:["job0"]);
});

it("keeps the completed set downloadable after a follow-up",async()=>{
  const next = {...stage(0,"COMPLETED"),job:{...stage(0,"COMPLETED").job,id:"later"},sequence:[]};
  vi.stubGlobal("fetch",vi.fn(async()=>Response.json([0,1,2].map(i=>stage(i,"COMPLETED")).concat(next))));
  render(<StudyDialog topic={sequenceTopic} papers={sequencePapers} tools={null}
    onComplete={vi.fn()} onRead={vi.fn()} onChoose={vi.fn()}/>);
  fireEvent.click(await screen.findByText("稿件 2"));
  expect(screen.getByText("基于 V3",{selector:".study-send span"})).toBeTruthy();
  expect(screen.getByRole("link",{name:"打包导出"}).getAttribute("href")).toContain("jobs/job2/export?format=zip");
});

it("exports the selected branch and keeps its predecessors linked to that branch",async()=>{
  const retry={...stage(2,"COMPLETED"),job:{...stage(2,"COMPLETED").job,id:"retry"}};
  const chain=[stage(0,"COMPLETED"),stage(1,"COMPLETED"),stage(2,"PARTIAL"),retry];
  vi.stubGlobal("fetch",vi.fn(async()=>Response.json(chain)));
  render(<StudyDialog topic={sequenceTopic} papers={sequencePapers} tools={null}
    onComplete={vi.fn()} onRead={vi.fn()} onChoose={vi.fn()}/>);
  const nav=within(await screen.findByRole("navigation",{name:"本次研究进度"}));
  expect(nav.getByRole("link").getAttribute("href")).toContain("jobs/retry/export");
  fireEvent.click(document.querySelectorAll(".study-output > summary")[2]);
  expect(nav.getByRole("link").getAttribute("href")).toContain("jobs/job2/export");
  Object.defineProperty(document.querySelector(".study-author"),"scrollIntoView",{value:vi.fn()});
  fireEvent.click(nav.getAllByRole("button")[0]);
  expect(nav.getByRole("link").getAttribute("href")).toContain("jobs/job2/export");
  expect(screen.getByText("基于 V1",{selector:".study-send span"})).toBeTruthy();
});

it("distinguishes a finished run with approved abstract-only papers from unsupported findings",async()=>{
  const last={...stage(2,"PARTIAL"),allow_abstracts:true};
  last.result!.gaps=["仅依据摘要 · 没有公开 PDF · Paper"];
  vi.stubGlobal("fetch",vi.fn(async()=>Response.json([stage(0,"COMPLETED"),stage(1,"COMPLETED"),last])));
  render(<StudyDialog topic={sequenceTopic} papers={sequencePapers} tools={null}
    onComplete={vi.fn()} onRead={vi.fn()} onChoose={vi.fn()}/>);
  expect(await screen.findByRole("button",{name:"1 篇仅有摘要"})).toBeTruthy();
  expect(screen.queryByText(/部分内容缺少依据/)).toBeNull();
  expect(screen.getByRole("link",{name:"打包导出"})).toBeTruthy();
});

it("can retry only the last incomplete output without redoing the earlier work",async()=>{
  const sent:unknown[]=[];
  const turns = [stage(0,"COMPLETED"),stage(1,"COMPLETED"),stage(2,"PARTIAL")];
  vi.stubGlobal("fetch",vi.fn(async(_input:string,init?:RequestInit)=>{
    if(init?.method==="POST")sent.push(JSON.parse(String(init.body)));
    return Response.json(init?.method==="POST"?{...stage(2,"QUEUED").job,id:"retry"}:turns);
  }));
  render(<StudyDialog topic={sequenceTopic} papers={sequencePapers} tools={null}
    onComplete={vi.fn()} onRead={vi.fn()} onChoose={vi.fn()}/>);
  fireEvent.click(await screen.findByRole("button",{name:"重新核对本步"}));
  await waitFor(()=>expect(sent).toEqual([{parent_id:"job1",ranks:[4],stage:2,question:instruction}]));
});

it("pauses on partial evidence and continues from the checked result with its exact selection",async()=>{
  const sent:unknown[]=[];
  vi.stubGlobal("fetch",vi.fn(async(_input:string,init?:RequestInit)=>{
    if(init?.method==="POST")sent.push(JSON.parse(String(init.body)));
    return Response.json(init?.method==="POST"?stage(1,"QUEUED").job:[stage(0,"PARTIAL")]);
  }));
  render(<StudyDialog topic={sequenceTopic} papers={sequencePapers} tools={null}
    onComplete={vi.fn()} onRead={vi.fn()} onChoose={vi.fn()}/>);
  const button=await screen.findByRole("button",{name:"继续生成文献综述"});
  expect(screen.getByRole("button",{name:"重新核对本步"})).toBeTruthy();
  expect(sent).toEqual([]);
  fireEvent.click(button);
  await waitFor(()=>expect(sent[0]).toMatchObject({parent_id:"job0",ranks:[4],stage:1,question:instruction}));
});
