import { useEffect, useState } from "react";

import {
  createComparison,
  getResearchResult,
  getTopicComparison,
  JOB_STATE_LABEL,
  pollResearchJob,
  type Citation,
  type ComparisonCell,
  type ComparisonField,
  type ComparisonRead,
  type DocumentScope,
  type ResearchPaper
} from "./api";

const FIELDS: Array<[ComparisonField, string]> = [
  ["RESEARCH_QUESTION", "研究问题"],
  ["METHOD", "方法"],
  ["DATASET", "数据集"],
  ["EXPERIMENT_SETUP", "实验设置"],
  ["RESULT", "结果"],
  ["AUTHOR_LIMITATION", "作者局限"]
];

/** 06 Multi-paper comparison. Every populated cell carries a citation. */
export function ComparisonTable({
  topicId,
  documentOwners,
  scope,
  papers,
  onOpenCitation
}: {
  topicId: string;
  documentOwners: ReadonlyMap<string, string>;
  scope: DocumentScope[];
  papers: ResearchPaper[];
  onOpenCitation: (citation: Citation) => void;
}) {
  const [comparison, setComparison] = useState<ComparisonRead | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [activeCell, setActiveCell] = useState<{ paperId: string; citation: Citation } | null>(null);

  const comparedPapers = comparison ? papers.filter((paper) =>
    comparison.scope.some((document) => documentOwners.get(document.document_id) === paper.id) ||
    comparison.cells.some((cell) => cell.paper_id === paper.id)
  ) : [];

  useEffect(() => {
    const controller = new AbortController();
    getTopicComparison(topicId, controller.signal)
      .then((saved) => { if (!controller.signal.aborted) setComparison(saved); })
      .catch(() => { if (!controller.signal.aborted) setError("无法读取上次比较结果。"); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [topicId]);

  function selectCitation(citation: Citation) {
    setActiveCell({ paperId: citation.paper_id, citation });
    if (matchMedia("(max-width: 900px)").matches) {
      document.getElementById("comparison-sources")?.scrollIntoView({ block: "start" });
    }
  }

  async function run() {
    if (busy) return;
    if (scope.length < 2) {
      setError("比较需要至少两篇已导入全文的论文。");
      return;
    }
    setBusy(true);
    setError("");
    try {
      const { job } = await createComparison(scope, topicId, FIELDS.map(([field]) => field));
      const finished = await pollResearchJob(job.id, () => undefined, () => undefined);
      if (!finished || !isDone(finished.state)) {
        setError(`比较任务未完成（${finished ? JOB_STATE_LABEL[finished.state] : "未知"}）。`);
        return;
      }
      const result = await getResearchResult<ComparisonRead>(job.id);
      setComparison(result.result);
      setActiveCell(null);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "比较任务失败");
    } finally {
      setBusy(false);
    }
  }

  function cellFor(field: ComparisonField, paperId: string): ComparisonCell | undefined {
    return comparison?.cells.find(
      (item) => item.field === field && item.paper_id === paperId
    );
  }

  const selectedPaper = activeCell
    ? papers.find((item) => item.id === activeCell.paperId)
    : undefined;

  return (
    <div className="split research-result-layout">
      <section className="split-main pane-main">
        <div className="section-head">
          <h2>比较论文</h2>
          <button className="btn accent" type="button" onClick={run} disabled={busy || loading || scope.length < 2 || scope.length > 5}>
            {busy ? "比较中…" : comparison ? "重新比较" : "开始比较"}
          </button>
        </div>

        {error ? (
          <div className="notice error" role="alert">
            {error}
          </div>
        ) : null}
        {busy || loading ? <div className="empty-state" role="status">{busy ? "正在比较全文…" : "正在读取比较结果…"}</div> : null}
        {!loading && !busy && !comparison ? <div className="empty-state">
          {scope.length < 2 ? "导入至少 2 篇论文全文后可比较。" : scope.length > 5 ? "全文超过 5 篇，请在较小的专题中比较。" : "尚无比较结果"}
        </div> : null}

        {comparison ? (
          <>
            <div className="table-scroll">
              <table className="compare-table">
                <thead>
                  <tr>
                    <th scope="col">比较维度</th>
                    {comparedPapers.map((paper) => (
                      <th key={paper.id} scope="col">
                        {paper.candidate.title}
                        {paper.candidate.year ? ` · ${paper.candidate.year}` : ""}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {FIELDS.map(([field, label]) => (
                    <tr key={field}>
                      <th scope="row">{label}</th>
                      {comparedPapers.map((paper) => {
                        const cell = cellFor(field, paper.id);
                        return (
                          <td key={paper.id}>
                            {cell && cell.status === "SUPPORTED" ? (
                              <>
                                {cell.value}
                                <div style={{ marginTop: "5px" }}>
                                  {cell.citations.map((citation) => (
                                    <button
                                      key={citation.id}
                                      type="button"
                                      className="cite"
                                      aria-pressed={activeCell?.citation.id === citation.id}
                                      onClick={() => selectCitation(citation)}
                                    >
                                      [{citation.page} 页]
                                    </button>
                                  ))}
                                </div>
                              </>
                            ) : (
                              <span className="cell-missing">证据不足</span>
                            )}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {comparison.relationship_claims?.map((claim) => (
              <div className="notice info" key={claim.id}>
                <strong>跨论文推断</strong><p>{claim.text}</p>
                {comparison.relationship_citations?.filter((citation) => claim.citation_ids.includes(citation.id))
                  .map((citation) => <button key={citation.id} type="button" className="cite" onClick={() => selectCitation(citation)}>{papers.find((paper) => paper.id === citation.paper_id)?.candidate.title} [{citation.page} 页]</button>)}
              </div>
            ))}
            {comparison.comparability_notes.length ? (
              <div className="notice">
                <strong>不可直接排名</strong>
                <ul style={{ margin: "6px 0 0", paddingLeft: "18px" }}>
                  {comparison.comparability_notes.map((note) => (
                    <li key={note}>{note}</li>
                  ))}
                </ul>
              </div>
            ) : null}

            {comparison.missing_evidence.length ? (
              <details className="notice info">
                <summary>未取得证据的单元格（{comparison.missing_evidence.length}）</summary>
                <ul style={{ margin: "6px 0 0", paddingLeft: "18px" }}>
                  {comparison.missing_evidence.map((item, index) => (
                    <li key={`${item}-${index}`}>{item}</li>
                  ))}
                </ul>
              </details>
            ) : null}
          </>
        ) : null}
      </section>

      <aside id="comparison-sources" className="split-side pane-side" aria-live="polite">
        <h2 className="pane-title">来源证据</h2>
        {activeCell ? (
          <>
            <p className="section-dek">
              {selectedPaper?.candidate.title ?? "论文"} · 第 {activeCell.citation.page} 页
            </p>
            <div className="source-item">
              <div className="action-head">
                <span>第 {activeCell.citation.page} 页</span>
                <span className="dot-sep">·</span>
                <span>{activeCell.citation.source_kind === "PAGE_IMAGE" ? "页面图像" : "正文段落"}</span>
              </div>
              {activeCell.citation.quoted_span ? (
                <blockquote className="quote">{activeCell.citation.quoted_span}</blockquote>
              ) : null}
            </div>
            <button className="btn ghost small" type="button" onClick={() => onOpenCitation(activeCell.citation)}>打开原文</button>
          </>
        ) : <p className="cell-muted">选择一处引用</p>}
      </aside>
    </div>
  );
}

function isDone(state: string): boolean {
  return state === "COMPLETED" || state === "PARTIAL";
}
