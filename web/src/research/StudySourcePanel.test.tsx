// @vitest-environment jsdom
import { afterEach, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { StudySourcePanel } from "./StudySourcePanel";
import type { ResearchPaper } from "./api";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

const paper = {id:"p",candidate:{title:"Test",abstract:"🌿甲乙丙丁"}} as ResearchPaper;
const first = {paper_id:"p",document_id:null,page:null,start:1,end:3,quote:"甲乙"};
const second = {...first,start:2,end:5,quote:"乙丙丁"};

it("quotes the active overlapping passage in reading order, preserving Unicode offsets",async()=>{
  const quote = vi.fn();
  render(<StudySourcePanel paper={paper} citations={[second,first]} onClose={vi.fn()} onQuote={quote}/>);
  await waitFor(()=>expect(document.querySelector("mark")?.textContent).toBe("甲乙"));
  fireEvent.click(screen.getByRole("button",{name:"下一处引文"}));
  expect(document.querySelector("mark")?.textContent).toBe("乙丙丁");
  expect(document.querySelector(".source-text")?.textContent).toBe("🌿甲乙丙丁");
  fireEvent.click(screen.getByRole("button",{name:"引用到对话"}));
  expect(quote).toHaveBeenLastCalledWith(second);
  fireEvent.click(screen.getByRole("button",{name:"上一处引文"}));
  fireEvent.click(screen.getByRole("button",{name:"引用到对话"}));
  expect(quote).toHaveBeenLastCalledWith(first);
});

it("never shows a page-one fallback under a failed page two",async()=>{
  vi.stubGlobal("fetch",vi.fn(async(input:string)=>String(input).endsWith("/pages/2")
    ? new Response("",{status:404}) : Response.json({page_count:2,normalized_text:"🌿甲乙丙丁"})));
  render(<StudySourcePanel paper={paper} citations={[{...first,document_id:"d",page:1}]}
    onClose={vi.fn()} onQuote={vi.fn()}/>);
  await waitFor(()=>expect(document.querySelector("mark")?.textContent).toBe("甲乙"));
  fireEvent.click(screen.getByRole("button",{name:"下一页"}));
  await screen.findByText(/无法读取本地原文/);
  expect(document.querySelector("mark")).toBeNull();
  fireEvent.click(screen.getByRole("button",{name:"返回引文"}));
  await waitFor(()=>expect(document.querySelector("mark")?.textContent).toBe("甲乙"));
});
