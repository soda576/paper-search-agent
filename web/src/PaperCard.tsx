import type { LibraryFolder, PaperCandidate, PaperSummary } from "./api";

function paperIdentifier(paper: PaperCandidate): string {
  if (paper.doi) return `DOI ${paper.doi}`;
  if (paper.arxiv_id) return `arXiv:${paper.arxiv_id}`;
  if (paper.pmid) return `PMID ${paper.pmid}`;
  if (paper.openalex_id) return `OpenAlex ${paper.openalex_id}`;
  return "来源记录";
}

export function cleanAbstract(value: string | null): string {
  if (!value) return "当前来源未提供摘要，请前往论文原站核验正文。";
  return value.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
}

export function PaperCard({
  paper,
  rank,
  summary,
  summarizing,
  onSummarize,
  saved,
  saving,
  onSave,
  folders,
  folderId,
  onMove,
  onRemove
}: {
  paper: PaperCandidate;
  rank?: number;
  summary?: PaperSummary | null;
  summarizing?: boolean;
  onSummarize?: () => void;
  saved?: boolean;
  saving?: boolean;
  onSave?: () => void;
  folders?: LibraryFolder[];
  folderId?: number;
  onMove?: (folderId: number) => void;
  onRemove?: () => void;
}) {
  const providers = [...new Set(paper.provenance.map((item) => item.provider))];
  const sourceUrl = paper.landing_url ?? paper.source_url;
  const summaryClass = summary?.status.toLowerCase() ?? (summarizing ? "loading" : "idle");
  return (
    <article className="paper-card">
      {rank ? <div className="paper-rank">{String(rank).padStart(2, "0")}</div> : null}
      <div className="paper-content">
        <div className="paper-meta">
          <span>{paper.year ?? "年份未知"}</span>
          <span>{paper.venue ?? "出版来源未知"}</span>
          <span>{paperIdentifier(paper)}</span>
        </div>
        <h2>{paper.title}</h2>
        <p className="paper-authors">
          {paper.authors.length ? paper.authors.join("、") : "作者信息未提供"}
        </p>
        <div className={`summary-box summary-${summaryClass}`}>
          <span>AI 摘要总结</span>
          {summary?.status === "COMPLETED" ? (
            <p>{summary.summary}</p>
          ) : summary?.status === "ABSTRACT_UNAVAILABLE" ? (
            <p>摘要不足，无法生成总结。</p>
          ) : summary?.status === "FAILED" ? (
            <p>总结暂时不可用；你仍可查看摘要原文。</p>
          ) : summarizing ? (
            <p>正在基于论文摘要生成…</p>
          ) : !paper.abstract?.trim() ? (
            <p>摘要不足，无法生成总结。</p>
          ) : (
            <div className="summary-idle-copy">
              <p>尚未生成中文总结。</p>
              {onSummarize ? (
                <button type="button" onClick={onSummarize}>生成摘要</button>
              ) : null}
            </div>
          )}
          <small>基于论文摘要</small>
        </div>
        <details className="abstract-details">
          <summary>查看摘要原文</summary>
          <p>{cleanAbstract(paper.abstract)}</p>
        </details>
        <div className="reason-list" aria-label="匹配依据">
          {(paper.match_reasons.length
            ? paper.match_reasons
            : [`${paper.evidence_level} 证据`, paper.relevance_band ?? "待核验"]
          ).map((reason) => (
            <span key={reason}>{reason}</span>
          ))}
        </div>
        <div className="paper-footer">
          <div className="provider-list">
            {providers.map((provider) => (
              <span key={provider}>{provider}</span>
            ))}
          </div>
          <div className="paper-actions">
            {onMove && folders ? (
              <select
                aria-label={`移动《${paper.title}》`}
                value={folderId}
                onChange={(event) => onMove(Number(event.target.value))}
              >
                {folders.map((folder) => (
                  <option key={folder.id} value={folder.id}>
                    {folder.name}
                  </option>
                ))}
              </select>
            ) : null}
            {onRemove ? (
              <button className="text-button danger" type="button" onClick={onRemove}>
                移除
              </button>
            ) : null}
            <a href={sourceUrl} target="_blank" rel="noreferrer">
              查看论文原站
            </a>
            {onSave ? (
              <button className="save-button" type="button" onClick={onSave} disabled={saved || saving}>
                {saved ? "已入库" : saving ? "保存中…" : "加入知识库"}
              </button>
            ) : null}
          </div>
        </div>
      </div>
    </article>
  );
}
