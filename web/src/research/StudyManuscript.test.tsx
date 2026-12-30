// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { StudyManuscript, locateQuote } from "./StudyManuscript";

afterEach(()=>{ cleanup(); vi.unstubAllGlobals(); });

it("previews the selected passage alone and applies it only on acceptance",async()=>{
  HTMLDialogElement.prototype.showModal = function(){this.open=true;};
  const tex="私有前文\n原文段落。\n原文段落。\n其余内容";
  const requests:unknown[]=[], writes:unknown[]=[];
  vi.stubGlobal("fetch",vi.fn(async(url:string,init?:RequestInit)=>{
    if (url.endsWith("/suggestion")) {
      requests.push(JSON.parse(String(init?.body)));
      return Response.json({text:"精简版。"});
    }
    if (init?.method==="PUT") {
      const data=JSON.parse(String(init.body));
      writes.push(data);
      return Response.json({...data,revision:2});
    }
    return Response.json({revision:1,tex,comments:[]});
  }));
  render(<StudyManuscript topicId="t" title="研究稿" onClose={vi.fn()}/>);
  const input=await screen.findByRole("textbox",{name:"LaTeX 源码"}) as HTMLTextAreaElement;
  const start=tex.lastIndexOf("原文");
  input.setSelectionRange(start,start+5);
  fireEvent.mouseUp(input);
  fireEvent.change(screen.getByLabelText("批注内容"),{target:{value:"精简一下"}});
  expect(requests).toHaveLength(0);
  fireEvent.click(screen.getByRole("button",{name:"生成改写"}));
  await screen.findByText("精简版。");
  expect(requests).toEqual([{quote:"原文段落。",instruction:"精简一下"}]);
  expect(writes).toHaveLength(0);
  expect(input.value).toBe(tex);
  fireEvent.click(screen.getByRole("button",{name:"放弃建议"}));
  expect(input.value).toBe(tex);
  fireEvent.click(screen.getByRole("button",{name:"生成改写"}));
  fireEvent.click(await screen.findByRole("button",{name:"采纳并保存"}));
  await screen.findByText("本机已保存 · R2");
  expect(input.value).toBe("私有前文\n原文段落。\n精简版。\n其余内容");
  expect(writes).toEqual([{revision:1,tex:input.value,comments:[]}]);
});

it("does not strand an unsaved annotation when saving source edits or reselecting a changed quote",async()=>{
  HTMLDialogElement.prototype.showModal = function(){this.open=true;};
  const initial={tex:"原文段落",revision:1,comments:[]};
  vi.stubGlobal("fetch",vi.fn(async(_url:string,init?:RequestInit)=>init?.method==="PUT"
    ? Response.json({...JSON.parse(String(init.body)),revision:2}) : Response.json(initial)));
  render(<StudyManuscript topicId="t" title="研究稿" onClose={vi.fn()}/>);
  const input=await screen.findByRole("textbox",{name:"LaTeX 源码"}) as HTMLTextAreaElement;
  input.setSelectionRange(0,2);
  fireEvent.select(input);
  fireEvent.change(screen.getByLabelText("批注内容"),{target:{value:"写具体"}});
  fireEvent.change(input,{target:{value:"新段落"}});
  input.setSelectionRange(0,3);
  fireEvent.select(input);
  fireEvent.keyDown(input,{metaKey:true,key:"s"});
  await screen.findByText("本机已保存 · R2");
  expect(document.querySelector("blockquote")?.textContent).toBe("新段落");
  expect((screen.getByLabelText("批注内容") as HTMLTextAreaElement).value).toBe("写具体");
});

it("locates a moved quote but never chooses a changed or ambiguous passage",()=>{
  const ref = {quote:"三组对照",start:2};
  expect(locateQuote("😀三组对照",ref)).toBe(2);
  expect(locateQuote("补充说明 · 三组对照",ref)).toBe(7);
  expect(locateQuote("三组对照 / 三组对照",ref)).toBe(-1);
  expect(locateQuote("两组对照",ref)).toBe(-1);
});

it("saves an exact annotation to the local version and preserves edits on a stale write",async()=>{
  HTMLDialogElement.prototype.showModal = function(){this.open=true;};
  const onClose=vi.fn(), saved:unknown[]=[];
  vi.stubGlobal("fetch",vi.fn(async(url:string,init?:RequestInit)=>{
    expect(url).toBe("/api/v1/research/topics/t/manuscript?job_id=abc");
    if (init?.method === "PUT") {
      const input=JSON.parse(String(init.body));
      saved.push(input);
      if (saved.length>1) return Response.json({detail:{message:"版本冲突"}},{status:409});
      return Response.json({...input,revision:1});
    }
    return Response.json({revision:0,comments:[],tex:"正文\n研究方法"});
  }));
  render(<StudyManuscript topicId="t" jobId="abc" title="实验报告" onClose={onClose}/>);
  const editor=await screen.findByRole("textbox",{name:"LaTeX 源码"}) as HTMLTextAreaElement;
  editor.setSelectionRange(3,7);
  fireEvent.select(editor);
  fireEvent.change(screen.getByLabelText("批注内容"),{target:{value:"需要实验依据"}});
  fireEvent.click(screen.getByRole("button",{name:"保存批注"}));
  await screen.findByText("需要实验依据");
  expect(saved[0]).toMatchObject({revision:0,comments:[{start:3,quote:"研究方法",text:"需要实验依据"}]});
  fireEvent.change(editor,{target:{value:"正文\n数据范围"}});
  expect(screen.getByText("原文已改动")).toBeTruthy();
  fireEvent.keyDown(editor,{ctrlKey:true,key:"s"});
  await screen.findByText("版本冲突");
  expect(editor.value).toBe("正文\n数据范围");
  fireEvent.click(screen.getByRole("button",{name:"关闭写作"}));
  expect(onClose).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button",{name:"继续编辑"}));
  expect(editor.value).toBe("正文\n数据范围");
});
