// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import App from "./App";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); localStorage.clear(); sessionStorage.clear(); });

function setupResearchSearch(count?: number, recommended?: number) {
  const results = ["Alpha reader", "Beta reader", "Gamma reader"].map((title, i) => ({
    id: `p${i + 1}`, title, year: 2025, authors: ["Author"], venue: "Venue", provenance: [], match_reasons: [],
    source_url: `https://example.org/${i}`, evidence_level: "ABSTRACT", abstract: "An abstract",
    recommendation_note: recommended === i + 1 ? "主题相关 · 待核验" : undefined
  }));
  const requests: Record<string, unknown>[] = [], registrations: unknown[] = [], searches:string[]=[];
  let topics: Record<string, unknown>[] = [];
  const response = (data: unknown) => Promise.resolve(new Response(JSON.stringify(data)));
  vi.stubGlobal("fetch", vi.fn((input: string, init?: RequestInit) => {
    const url = String(input), method = init?.method ?? "GET";
    const body = init?.body ? JSON.parse(String(init.body)) : null;
    if (url.endsWith("/search-jobs")) {
      searches.push(body.query);
      return response({ id: "job", status: "completed", search_id: "search", stages: [
        {key:"citation_explorer",status:"waiting",summary:"等待执行",elapsed_ms:null}
      ] });
    }
    if (url.endsWith("/results")) return response({ items: results, additional_items: [] });
    if (url.includes("/summaries")) return response({items: []});
    if (url.endsWith("/searches/search")) return response({id: "search", status: "COMPLETED",requested_count:count});
    if (url.endsWith("/settings")) return response({model_provider_configured:true, providers:[]});
    if (url.endsWith("/capabilities")) return response({providers:[], chat_configured:true, text_rag_available:true});
    if (url.endsWith("/research/papers")) {
      if (body.search_id) registrations.push(body);
      return response({id:body.paper_id, candidate:results.find(r=>r.id===body.paper_id)});
    }
    if (url.endsWith("/research/topics") && method === "POST") {
      topics = [{...body, id:"topic"}];
      return response(topics[0]);
    }
    if (url.endsWith("/research/topics")) return response(topics);
    if (url.endsWith("/topics/topic")) return response(topics[0]);
    if (url.endsWith("/topics/topic/dialog")) {
      if (method === "POST") {
        requests.push(body);
        if (requests.length === 2) topics[0].dialog_title = "修订后的研究成果";
        return response({id:"study",state:"QUEUED"});
      }
      return response(requests.map((request,i) => ({
        ...request, job:{id:`study${i}`,state:"COMPLETED",usage:{elapsed_ms:8751},updated_at:"2026-01-02T00:00:00Z"},
        events:[],result:{format:"review",title:"论文精读结果",gaps:[],paragraphs:[
          {heading:"机制",text:i ? "修改后的结论" : "只依据原文的结论",citations:[
            {paper_id:"p3",document_id:"doc",page:4,start:6,end:13,quote:"support"}]}
        ]}
      })));
    }
    if (url.endsWith("/documents/doc/pages/4")) return response({page:4,normalized_text:"Claim support here."});
    return response([]);
  }));
  const {container}=render(<App/>);
  const input = screen.getByRole("textbox",{name:"研究问题或论文条件"});
  return {container,input,requests,registrations,searches};
}

it("starts research from one instruction using this search's IDs and only the requested papers",async()=>{
  const {input,requests,registrations,searches}=setupResearchSearch(2);
  const prompt="找两篇关于检索的论文，然后写一篇综述";
  fireEvent.change(input,{target:{value:prompt}});
  const allow = screen.getByRole("checkbox",{name:"缺全文时用摘要继续"});
  expect((allow as HTMLInputElement).checked).toBe(false);
  fireEvent.click(allow);
  const submit = screen.getByRole("button",{name:"提交检索"});
  await waitFor(()=>expect(submit.hasAttribute("disabled")).toBe(false));
  fireEvent.click(submit);
  await screen.findByText("只依据原文的结论");
  expect(searches).toEqual(["找两篇关于检索的论文"]);
  expect(registrations).toEqual([{paper_id:"p1",search_id:"search"},{paper_id:"p2",search_id:"search"}]);
  expect(requests).toEqual([{ranks:[1,2],question:prompt,allow_abstracts:true}]);
});

it("stops short of a requested count without dropping the pending instruction or inventing results",async()=>{
  const {input,requests}=setupResearchSearch(5);
  fireEvent.change(input,{target:{value:"找五篇关于检索的论文，并写一篇综述"}});
  const submit=screen.getByRole("button",{name:"提交检索"});
  await waitFor(()=>expect(submit.hasAttribute("disabled")).toBe(false));
  fireEvent.click(submit);
  await screen.findByText(/只找到 3 篇/);
  expect(requests).toHaveLength(0);
  expect((input as HTMLTextAreaElement).value).toBe("写一篇综述");
});

it("keeps unverified recommendations out of the default scope and allows a smaller study with one click",async()=>{
  const {input,requests,registrations}=setupResearchSearch(3,2);
  fireEvent.change(input,{target:{value:"找三篇关于检索的论文，然后写一篇综述"}});
  fireEvent.click(screen.getByRole("checkbox",{name:"缺全文时用摘要继续"}));
  const submit=screen.getByRole("button",{name:"提交检索"});
  await waitFor(()=>expect(submit.hasAttribute("disabled")).toBe(false));
  fireEvent.click(submit);
  await screen.findByText(/只找到 2 篇/);
  expect(requests).toHaveLength(0);
  expect(screen.getByText(/本轮研究 · 2 篇/)).toBeTruthy();
  expect((screen.getByRole("checkbox",{name:"缺全文时用摘要继续"}) as HTMLInputElement).checked).toBe(true);
  expect(screen.queryByText("等待执行")).toBeNull();
  fireEvent.click(screen.getByRole("button",{name:"先用这 2 篇研究"}));
  await screen.findByText("只依据原文的结论");
  expect(requests[0]).toMatchObject({ranks:[1,3],question:"写一篇综述",allow_abstracts:true});
  expect(registrations).toHaveLength(2);
});

it("honors an explicit paper name even when the search asks for several hits",async()=>{
  const {input,requests}=setupResearchSearch(3);
  fireEvent.change(input,{target:{value:"找三篇关于检索的论文，然后根据 Beta reader 写一篇综述"}});
  const submit=screen.getByRole("button",{name:"提交检索"});
  await waitFor(()=>expect(submit.hasAttribute("disabled")).toBe(false));
  fireEvent.click(submit);
  await screen.findByText("只依据原文的结论");
  expect(requests[0]).toMatchObject({ranks:[2]});
});

it("researches specified results, opens the cited page and sends feedback on the chosen paragraph", async () => {
  const {container,input,requests,registrations}=setupResearchSearch();
  fireEvent.change(input,{target:{value:"test search"}});
  const search = screen.getByRole("button",{name:"提交检索"});
  await waitFor(()=>expect(search.hasAttribute("disabled")).toBe(false));
  fireEvent.click(search);
  await screen.findByText("检索结果");
  await waitFor(()=>expect(container.querySelectorAll(".paper-card").length).toBe(3));
  fireEvent.change(input,{target:{value:"对比第一篇和第三篇的方法"}});
  fireEvent.click(screen.getByRole("button",{name:"发送研究指令"}));
  await screen.findByText("只依据原文的结论");
  expect(registrations).toEqual([{paper_id:"p1",search_id:"search"},{paper_id:"p3",search_id:"search"}]);
  expect(requests[0]).toMatchObject({ranks:[1,3], question:"对比第一篇和第三篇的方法"});
  fireEvent.click(screen.getByRole("button",{name:"证据表"}));
  expect(screen.getByRole("table",{name:"V1 证据表"}).textContent).toContain("support");
  expect(screen.getByRole("link",{name:"导出 V1 CSV"}).getAttribute("href")).toContain("format=csv");
  fireEvent.click(screen.getByRole("button",{name:/Gamma reader.*第 4 页/}));
  await waitFor(()=>expect(container.querySelector("mark")?.textContent).toBe("support"));
  fireEvent.click(screen.getByRole("button",{name:"关闭原文"}));
  fireEvent.click(screen.getByRole("button",{name:"正文"}));
  fireEvent.click(screen.getByRole("button",{name:/Gamma reader.*第 4 页/}));
  await waitFor(()=>expect(container.querySelector("mark")?.textContent).toBe("support"));
  fireEvent.click(screen.getByRole("button",{name:"关闭原文"}));
  fireEvent.click(screen.getByRole("button",{name:"批注第 1 段"}));
  fireEvent.change(screen.getByRole("textbox",{name:"研究指令"}),{target:{value:"请缩短这段"}});
  fireEvent.click(screen.getByRole("button",{name:"发送研究指令"}));
  await screen.findByText("修改后的结论");
  await waitFor(()=>expect(container.querySelector(".research-navigation [aria-current]")?.textContent)
    .toBe("修订后的研究成果"));
  expect(requests[1]).toMatchObject({question:"请缩短这段",paragraph:1,parent_id:"study0"});
  expect(screen.getAllByText("只依据原文的结论")).toHaveLength(2);
  const diff = screen.getByText("对照 V1 原段");
  fireEvent.click(diff);
  expect(diff.parentElement?.textContent).toContain("只依据原文的结论");
  fireEvent.click(screen.getAllByRole("button",{name:/Gamma reader.*第 4 页/}).at(-1)!);
  await waitFor(()=>expect(container.querySelector("mark")?.textContent).toBe("support"));
  fireEvent.click(screen.getByRole("button",{name:"引用到对话"}));
  fireEvent.click(screen.getByRole("button",{name:"发送研究指令"}));
  await waitFor(()=>expect(requests[2]).toMatchObject({
    parent_id:"study1",anchor:{paper_id:"p3",document_id:"doc",page:4,start:6,end:13,quote:"support"}
  }));
  await waitFor(()=>expect(screen.getAllByText("修改后的结论").length).toBeGreaterThan(1));
  fireEvent.change(screen.getByRole("textbox",{name:"研究指令"}),{target:{value:"基于 V1 重新提炼结论"}});
  fireEvent.click(screen.getByRole("button",{name:"发送研究指令"}));
  await waitFor(()=>expect(requests[3]).toMatchObject({parent_id:"study0"}));
});
