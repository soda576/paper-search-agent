export const MAX_TOPIC_PAPERS = 50;

// A request for papers about a survey is not a request to write one.
export function searchStudyIntent(text: string) {
  text = text.trim();
  if (!/^(?:(?:请|给我|帮我|我想|先|再|麻烦|你|可以|直接|please)\s*)*(?:查找|搜(?:索)?|找|检索|调研|查询|find\b|search\b)/i.test(text)
    || /不要|不用|无需|不需要|先[不别]|只[找搜]|等我|确认后|暂不|以后再|do not\b|don't\b/i.test(text)) return null;
  const join = /(?:[，,；;。\n]\s*(?:然后|接着|随后|并且|并|再)?|然后|并且|并|再| (?:and then|and|then) )\s*/gi;
  for (const match of text.matchAll(join)) {
    const instruction = text.slice(match.index + match[0].length).trim();
    if (!/^(?:再|请|帮我|根据|按|用|对|把|基于|为我|给我|生成|写|做|起草|撰写|整理|制作|总结|归纳|对比|比较|设计|提炼|write\b|draft\b|compare\b|summarize\b|generate\b)/i.test(instruction)) continue;
    if (!/(?:综述|论文对照|对照表|对比表|表格|研究方案|实验设计|比较方法|对比.{0,10}方法|总结.{0,10}方法|\b(?:review|comparison|proposal|table|summarize)\b)/i.test(instruction)) continue;
    const query = text.slice(0,match.index).trim();
    if (query.length >= 4) return {query,instruction};
  }
  return null;
}

// Route only clear follow-up instructions. Explicit new-topic searches always stay searches.
export function isStudyRequest(text: string): boolean {
  text = text.replace(/(?:检索|搜索|搜|查找|找)(?:到的|出来的|结果)/g,"上述");
  if (/检索|搜[索一下]|再找|查找|筛选|只保留|限制为|(?:想|帮我|请)?找.{0,8}[篇份]|\b(?:find|search)\b/i.test(text)) return false;
  if (/(?:对照|汇总|分析|提取|整理)表|(?:列|制|做|生成|整理|输出|转成|以|用).{0,5}表格?(?:[，。\s、]|$|形式|展示|列出)|每篇一行|\b(?:csv|comparison table|as a table)\b/i.test(text)) return true;
  if (/(?:第|这|上面|上述).{0,16}(?:篇|文献|论文).{0,22}(?:排名|可比|写了什么|说了什么|第\s*\d+\s*页)/.test(text)) return true;
  return /(?:对比(?!学习)|比较|总结|归纳|提炼|精读|解读|解析|撰写|生成综述|[写做].{0,6}综述|设计实验|实验设计|研究方案|梳理|解释)|(?:这|上述|上面|第).{0,16}(?:论文|篇|文献|文章).{0,20}(?:区别|创新|贡献|局限|方法|结果|是什么|讲了什么|如何|为什么)|\b(?:compare|summari[sz]e|synthesi[sz]e|explain|review these)\b/i.test(text);
}

function ordinal(raw: string) {
  if (/^\d+$/.test(raw)) return Number(raw);
  const digits = "零一二三四五六七八九";
  const [tens, ones] = raw.replace("两", "二").split("十");
  return ones === undefined ? digits.indexOf(tens) : (tens ? digits.indexOf(tens) : 1) * 10 + digits.indexOf(ones);
}

export function studyReference(text: string, formats: string[], selected = formats.length): number {
  const version = text.match(/(?:^|基于|根据|回到|修改|用|沿用|从|参照|参照着)\s*v(\d{1,5})(?![\d.])|第\s*([0-9一二两三四五六七八九十]+)\s*版/i);
  if (version) return ordinal(version[1] ?? version[2]);
  const source = text.match(/(?:根据|基于|参考|沿用|复用|按照|先用)(?:这|那|上面的?|前面的?|已有的?|之前的?|刚才的?)?一?[份张篇个本]?\s*((?:文献)?综述|(?:研究|实验)方案|(?:方法)?(?:对照|对比|汇总|比较)表|表格)/)?.[1];
  if (source || /刚才|原来|上面|上次|这篇|改|精简|缩短|扩写|润色|补充/.test(text)) {
    const target = source ?? text;
    const format = /综述/.test(target) ? "review" : /(?:研究|实验)方案/.test(target) ? "proposal"
      : /方法对照|(?:对照|对比|汇总|比较)表|表格/.test(target) ? "comparison" : "";
    if (formats[selected - 1] === format) return selected;
    const index = formats.lastIndexOf(format);
    if (index >= 0) return index + 1;
  }
  return selected;
}

export function selectForStudy<T extends { title: string }>(text: string, papers: T[], defaults = papers.slice(0,5)): T[] {
  const ranks = new Set<number>();
  const number = "[0-9一二两三四五六七八九十]+";
  const top = text.match(new RegExp("前\\s*(" + number + ")\\s*篇"));
  function range(a: number, b: number) {
    if (b < a || a < 1 || b > papers.length) throw new Error(`本轮只有 ${papers.length} 篇，无法选择第 ${b} 篇。`);
    if (b - a >= MAX_TOPIC_PAPERS) throw new Error(`一次研究最多选择 ${MAX_TOPIC_PAPERS} 篇论文。`);
    for (let n = a; n <= b; n++) ranks.add(n);
  }
  if (top) range(1, ordinal(top[1]));
  const group = new RegExp("第\\s*" + number + "(?:\\s*篇?\\s*[、,，和及与到至~—-]\\s*第?\\s*" + number + ")*\\s*篇", "g");
  for (const part of text.match(group) ?? []) {
    const values = (part.match(new RegExp(number, "g")) ?? []).map(ordinal);
    if (values.length === 2 && /[到至~—-]/.test(part)) range(values[0], values[1]);
    else values.forEach(n => range(n, n));
  }
  const query = text.toLowerCase();
  papers.forEach(({ title }, i) => {
    const name = title.toLowerCase().replace(/^\[\d{4}\.\d{4,5}(?:v\d+)?\]\s*/, "").split(/[:：]/)[0].trim();
    const start = query.indexOf(name);
    if (name.length >= 4 && start >= 0 && !/[a-z0-9]/.test(query[start + name.length] ?? "")
      && !/[a-z0-9]/.test(query[start - 1] ?? "")) ranks.add(i + 1);
  });
  const count = text.match(new RegExp("(?:这|上述|以上)\\s*(" + number + ")\\s*篇"));
  if (count && !ranks.size) range(1, ordinal(count[1]));
  const all = /所有|全部|每一?篇|逐篇|\ball\b/i.test(text);
  const selected = ranks.size ? papers.filter((_, i) => ranks.has(i + 1)) : all ? papers : defaults;
  if (selected.length > MAX_TOPIC_PAPERS) throw new Error(`一次研究最多选择 ${MAX_TOPIC_PAPERS} 篇论文，请调整研究范围。`);
  return selected;
}
