import { ReportDraft } from "./ReportDraft";
import { useEffect, useMemo, useState, type ReactNode } from "react";

import {
  getReport,
  reportExportUrl,
  type Citation,
  type Claim,
  type ReportRead,
  type ResearchPaper,
  type TopicRead
} from "./api";

/**
 * 09 Research report.
 *
 * The report is rendered from stored sections, not from model prose, so author
 * facts, author limitations, system inferences and unresolved questions stay
 * visibly separate. The status line is computed from the data, not hard-coded.
 */
export function ReportView({
  topic,
  papers = [],
  reportId,
  onOpenCitation,
  showReport = true,
  runContent,
  overview
}: {
  topic: TopicRead;
  papers?: ResearchPaper[];
  reportId: string | null;
  onOpenCitation: (citation: Citation) => void;
  showReport?: boolean;
  runContent?: ReactNode;
  overview?: ReactNode;
}) {
  const [report, setReport] = useState<ReportRead | null>(null);
  const [error, setError] = useState("");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [showOverview, setShowOverview] = useState(false);
  const evidenceVisible = showReport && (!showOverview || !overview);

  useEffect(() => {
    if (!reportId || !showReport) {
      setReport(null);
      return;
    }
    const controller = new AbortController();
    setReport(null);
    setSelectedId(null);
    setError("");
    getReport(reportId, controller.signal)
      .then((next) => {
        if (!controller.signal.aborted) setReport(next);
      })
      .catch(() => {
        if (!controller.signal.aborted) setError("无法读取报告。");
      });
    return () => controller.abort();
  }, [reportId, showReport]);

  const grouped = useMemo(() => {
    if (!report) return null;
    return {
      facts: report.claims.filter((claim) => claim.kind === "PAPER_FACT"),
      limitations: report.claims.filter((claim) => claim.kind === "AUTHOR_LIMITATION"),
      inferences: report.claims.filter((claim) => claim.kind === "SYSTEM_INFERENCE")
    };
  }, [report]);

  const status = useMemo(() => {
    if (!report) return { text: "尚无报告", tone: "pending" as const };
    const facts = report.claims.filter((claim) => claim.kind === "PAPER_FACT").length;
    if (!facts) return { text: "部分完成", tone: "pending" as const };
    if (report.missing_evidence.length) return { text: "部分完成", tone: "pending" as const };
    return { text: "完整", tone: "ready" as const };
  }, [report]);

  const paperTitles = new Map(report?.paper_coverage?.map((paper) => [paper.paper_id, paper.title]));
  for (const item of papers) paperTitles.set(item.id, item.candidate.title);
  const paperNote = (text: string) => {
    for (const [id, title] of paperTitles) text = text.replaceAll(id, title);
    return text;
  };
  const sourceName = (citation: Citation) => paperTitles.get(citation.paper_id) || `文档 ${citation.document_id}`;
  const citationIndex = new Map(report?.citations.map((item, index) => [item.id, index + 1]) ?? []);
  const sectionIds = new Set(report?.sections?.flatMap((section) => section.claim_ids));
  const facts = grouped?.facts.filter((claim) => !sectionIds.has(claim.id)) ?? [];
  const claimsById = new Map(grouped?.facts.map((claim) => [claim.id, claim]));

  const selected = report?.citations.find((citation) => citation.id === selectedId) ?? report?.citations[0];

  function claimEvidence(claim: Claim) {
    return claim.citation_ids.map((citationId) => {
      const number = citationIndex.get(citationId);
      const citation = report?.citations.find((item) => item.id === citationId);
      if (!number || !citation) return null;
      const label = `[${number}] ${sourceName(citation)} · 第 ${citation.page} 页`;
      return (
        <button key={citationId} type="button" className="cite"
          aria-label={label} title={`${label}\n${citation.quoted_span || "未记录精确引文"}`}
          aria-pressed={selected?.id === citation.id}
          onClick={() => {
            setSelectedId(citation.id);
            setShowOverview(false);
            if (window.matchMedia?.("(max-width: 900px)").matches) {
              document.getElementById("report-sources")?.scrollIntoView({ block: "start" });
            }
          }}>
          [{number}] 第 {citation.page} 页
        </button>
      );
    });
  }

  function findings(claims: Claim[]) {
    return claims.length ? (
      <ol>{claims.map((claim) => <li key={claim.id}>{claim.text}{claimEvidence(claim)}</li>)}</ol>
    ) : <p className="cell-muted">暂无可引用的结论</p>;
  }

  return (
    <div className="split research-result-layout">
      <section className="split-main pane-main pane-active">
        {showReport && runContent ? <details className="research-gaps"><summary>研究过程</summary>{runContent}</details> : runContent}
        {showReport ? <div className="research-report">
        <div className="section-head">
          <h2>研究报告</h2>
          <div className="action-row">
            {report?.citations.length ? (
              <a className="btn ghost" href="#report-sources" onClick={() => setShowOverview(false)}>查看来源</a>
            ) : null}
            {report?.markdown && <ReportDraft key={report.id} report={report}/>}
            {report ? (
              <a className="btn accent" href={reportExportUrl(report.id)} download>
                导出 Markdown
              </a>
            ) : null}
          </div>
        </div>

        {error ? (
          <div className="notice error" role="alert">
            {error}
          </div>
        ) : null}

        {report ? (
          <>
            <p className="report-status">
              <span className={`status ${status.tone}`}>{status.text}</span>
            </p>

        <nav className="report-toc" aria-label="报告目录">
          <a href="#scope">研究范围</a>
          <a href="#findings">主要发现</a>
          <a href="#limits">比较与限制</a>
          <a href="#open">未解决问题</a>
        </nav>
            <article className="report-body">
              <section id="scope">
                <h2>研究范围</h2>
                {topic.goal ? <p>{topic.goal}</p> : null}
                <p>{report.citations.length} 处引用</p>
                {report.paper_coverage?.length ? (
                  <details>
                    <summary>论文覆盖</summary>
                    <ul>{report.paper_coverage.map((paper) => (
                      <li key={paper.paper_id}>{paper.title} · {paper.full_text_ready ? `${paper.citation_count} 处引用` : "缺少可检索全文"}</li>
                    ))}</ul>
                  </details>
                ) : null}
              </section>

              <section id="findings">
                <h2>主要发现</h2>
                {report.sections?.map((section, index) => (
                  <div key={`${section.title}-${index}`}>
                    <h3>{section.title}</h3>
                    {findings(section.claim_ids.flatMap((id) => claimsById.get(id) ?? []))}
                  </div>
                ))}
                {facts.length || !report.sections?.length ? findings(facts) : null}
              </section>

              <section id="limits">
                <h2>比较与限制</h2>
                {grouped && grouped.limitations.length ? (
                  <>
                    <h3 className="pane-title">作者局限</h3>
                    <ul>
                      {grouped.limitations.map((claim) => (
                        <li key={claim.id}>{claim.text}{claimEvidence(claim)}</li>
                      ))}
                    </ul>
                  </>
                ) : null}
                {grouped && grouped.inferences.length ? (
                  <>
                    <h3 className="pane-title">系统推断</h3>
                    <div className="notice info">
                      <ul style={{ margin: "6px 0 0", paddingLeft: "18px" }}>
                        {grouped.inferences.map((claim) => (
                          <li key={claim.id}>{claim.text}{claimEvidence(claim)}</li>
                        ))}
                      </ul>
                    </div>
                  </>
                ) : null}
                {!grouped?.limitations.length && !grouped?.inferences.length ? (
                  <p className="cell-muted">无</p>
                ) : null}
              </section>

              <section id="open">
                <h2>未解决问题</h2>
                {report.missing_evidence.length ? (
                  <ul>
                    {report.missing_evidence.map((item, index) => (
                      <li key={`${item}-${index}`}>{paperNote(item)}</li>
                    ))}
                  </ul>
                ) : (
                  <p className="cell-muted">无</p>
                )}
              </section>
            </article>
          </>
        ) : !error ? (
          <div className="empty-state" role="status">
            {reportId ? "正在读取报告…" : "尚无报告"}
          </div>
        ) : null}
        </div> : null}
      </section>

      <aside id="report-sources" className="split-side pane-side pane-active" aria-live="polite">
        {showReport && overview ? (
          <div className="inspector-tabs" role="group" aria-label="研究侧栏">
            <button type="button" aria-pressed={showOverview} onClick={() => setShowOverview(true)}>概览</button>
            <button type="button" aria-pressed={!showOverview} onClick={() => setShowOverview(false)}>证据</button>
          </div>
        ) : null}
        {evidenceVisible ? <>
        <h2 className="pane-title">来源证据</h2>
        {!selected ? (
          <p className="cell-muted">暂无可引用的来源。</p>
        ) : (
          <>
            <label className="sr-only" htmlFor="report-citation">选择引用</label>
            <select id="report-citation" value={selected.id} onChange={(event) => setSelectedId(event.target.value)}>
              {report?.citations.map((citation, index) => <option key={citation.id} value={citation.id}>
                [{index + 1}] {sourceName(citation)} · 第 {citation.page} 页
              </option>)}
            </select>
            <div className="citation-card" aria-live="polite">
              <div className="action-head">
                <span>[{citationIndex.get(selected.id)}] {sourceName(selected)} · 第 {selected.page} 页</span>
                <button
                  className="btn ghost small"
                  type="button"
                  onClick={() => onOpenCitation(selected)}
                >
                  打开原文
                </button>
              </div>
              {selected.quoted_span ? <blockquote className="quote">{selected.quoted_span}</blockquote> : null}
            </div>
          </>
        )}
        </> : overview}
      </aside>
    </div>
  );
}
