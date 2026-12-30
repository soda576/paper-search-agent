import { expect, it } from "vitest";
import { isStudyRequest, searchStudyIntent, selectForStudy, studyReference } from "./studyIntent";

it("separates a requested deliverable from a fresh literature search without changing ordinary searches",()=>{
  expect(searchStudyIntent("请找十篇语音抑郁识别的论文，并写一篇中文综述")).toEqual({
    query:"请找十篇语音抑郁识别的论文", instruction:"写一篇中文综述"
  });
  expect(searchStudyIntent("检索 5 篇关于稀疏注意力的论文，然后按方法整理成对照表，再写研究方案")?.instruction)
    .toBe("按方法整理成对照表，再写研究方案");
  expect(searchStudyIntent("调研语音情感识别近五年的文献，起草一篇综述。")?.query).toBe("调研语音情感识别近五年的文献");
  expect(searchStudyIntent("查找高效注意力论文并生成综述")?.query).toBe("查找高效注意力论文");
  expect(searchStudyIntent("find 3 papers on efficient attention and write a literature review")?.instruction)
    .toBe("write a literature review");
  for(const text of ["检索语音情感综述论文","搜索可以总结多篇论文的模型","根据检索到的论文写一篇综述",
    "查找时序预测综述的对比表","找5篇论文，不要写综述","查找五篇论文，先不用写综述，等我确认",
    "检索语音情感识别，排除综述和研究方案","先搜索论文再筛选一下", "回顾这几篇，写综述"]) {
    expect(searchStudyIntent(text),text).toBeNull();
  }
});

const search = Array.from({ length: 21 }, (_, i) => ({
  id: String(i + 1), title: i === 17 ? "LongT5: Efficient Text-To-Text Transformer" : "Paper " + (i + 1)
}));

it("lets a user refer to a previous manuscript without accidentally rewriting a later quote answer", () => {
  const formats = ["comparison","review","review","answer"];
  expect(studyReference("把刚才的综述精简一下",formats)).toBe(3);
  expect(studyReference("根据第二版，再改写得简单一些",formats)).toBe(2);
  expect(studyReference("基于 V1 重新提炼方法",formats)).toBe(1);
  expect(studyReference("继续解释一下这句话",formats)).toBe(4);
  expect(studyReference("为什么 DeepSeek V4 比 V3 要快？",formats)).toBe(4);
  expect(studyReference("回到 V81 继续写",formats)).toBe(81);
  expect(studyReference("把刚才的对照表补充一下",formats)).toBe(1);
  expect(studyReference("先根据上面的对照表，再写一篇中文综述",formats)).toBe(1);
  expect(studyReference("根据这篇综述生成实验方案",formats)).toBe(3);
  expect(studyReference("基于这篇综述生成实验方案",formats,2)).toBe(2);
  expect(studyReference("根据 V1 对照表撰写综述",formats,2)).toBe(1);
});

it("matches a named paper without selecting all papers that start with the same name", () => {
  expect(selectForStudy("精读 Paper 10",search).map(p=>p.id)).toEqual(["10"]);
});

it("resolves arXiv titles and a mix of displayed numbers and names", () => {
  const papers = [...search, {id:"22", title:"[1706.03762] Attention Is All You Need"}];
  expect(selectForStudy("精读 Attention Is All You Need",papers).map(p=>p.id)).toEqual(["22"]);
  expect(selectForStudy("对照第三篇和 LongT5 的方法",papers).map(p=>p.id)).toEqual(["3","18"]);
});

it("keeps search refinement separate from a request to research previous results", () => {
  for (const text of ["再找五篇相关综述", "只保留 2024 年以后", "检索对比学习的论文", "找几篇对比两种网络的研究", "再搜基于注意力的文章"]) {
    expect(isStudyRequest(text), text).toBe(false);
  }
  for (const text of ["对比第1和第3篇的方法", "根据这几篇写一篇综述", "第一篇的主要发现是什么？", "提炼一下这些论文的局限性", "Compare these papers", "基于上面的论文设计实验"]) {
    expect(isStudyRequest(text), text).toBe(true);
  }
});

it("resolves references in displayed rank order, including a result outside the first page", () => {
  expect(selectForStudy("比较第1和第3篇的方法", search).map(p => p.id)).toEqual(["1", "3"]);
  expect(selectForStudy("总结第二篇、第四篇", search).map(p => p.id)).toEqual(["2", "4"]);
  expect(selectForStudy("对比第 2 到 4 篇", search).map(p => p.id)).toEqual(["2", "3", "4"]);
  expect(selectForStudy("精读 LongT5", search).map(p => p.id)).toEqual(["18"]);
  expect(selectForStudy("对比前两篇", search).map(p => p.id)).toEqual(["1", "2"]);
  expect(selectForStudy("写一份综述", search)).toHaveLength(5);
  expect(selectForStudy("用第18篇写一段总结", search)[0].id).toBe("18");
});

it("never silently substitutes other papers for an absent or oversized explicit selection", () => {
  expect(() => selectForStudy("比较第2篇与第99篇", search)).toThrow(/99/);
  expect(selectForStudy("用所有论文写综述", search)).toHaveLength(21);
  expect(selectForStudy("比较前12篇", search)).toHaveLength(12);
  const many = Array.from({length:51},(_,i)=>({title:"Article " + i}));
  expect(selectForStudy("对照前五十篇", many)).toEqual(many.slice(0,50));
  expect(selectForStudy("根据这四十五篇写综述", many)).toHaveLength(45);
  expect(() => selectForStudy("比较前51篇", many)).toThrow(/50/);
  expect(() => selectForStudy("使用全部论文", many)).toThrow(/50/);
  expect(() => selectForStudy("总结前5篇", search.slice(0, 2))).toThrow(/2/);
});

it("takes the explicit number in 这五篇 before any fallback count", () => {
  expect(selectForStudy("逐篇对比这五篇论文",search).map(p=>p.id)).toEqual(["1","2","3","4","5"]);
  expect(selectForStudy("根据这两篇总结",search).map(p=>p.id)).toEqual(["1","2"]);
});

it("keeps explicit paper numbers or titles when a later clause says 这两篇", () => {
  expect(selectForStudy("先根据第 2 篇和第 4 篇论文写一段综述，再针对这两篇提出研究方案",search)
    .map(p=>p.id)).toEqual(["2","4"]);
  expect(selectForStudy("比较 Paper 10 和 LongT5，针对上述两篇写综述",search)
    .map(p=>p.id)).toEqual(["10","18"]);
  expect(selectForStudy("前两篇和第4篇分别用了什么方法",search).map(p=>p.id)).toEqual(["1","2","4"]);
});

it("routes a request about already retrieved papers and keeps a new search separate", () => {
  for (const text of ["根据检索到的论文写一篇综述", "比较刚才的检索结果", "解读上面搜索到的五篇论文",
    "这些论文的区别在哪", "帮我看看第一篇讲了什么", "用这批文章做一份文献综述"]) {
    expect(isStudyRequest(text), text).toBe(true);
  }
  for (const text of ["再检索一下新的综述论文", "请检索所有关于摘要生成的文章", "在这些论文中再筛选2025年以后的",
    "搜索可以总结多篇论文的模型", "按检索结果查找相关论文"]) {
    expect(isStudyRequest(text),text).toBe(false);
  }
});

it("recognizes a direct paper comparison, table or page question while leaving new searches alone", () => {
  for (const text of ["把这五篇按方法和结果整理成对照表，每篇一行", "按方法制成表格", "把检索结果转成 CSV",
    "第 2 篇第 2 页写了什么？", "把这几篇论文按硬件列个表", "这几篇能按吞吐量排名吗？"]) {
    expect(isStudyRequest(text),text).toBe(true);
  }
  for (const text of ["再找十篇表格问答论文","查找时序预测综述的对比表","搜索 CSV 格式相关数据集"]) {
    expect(isStudyRequest(text),text).toBe(false);
  }
});
