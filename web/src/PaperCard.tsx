import type { LibraryFolder, PaperCandidate, PaperSummary } from "./api";

function identifiers(paper: PaperCandidate): string[] {
  return [
    paper.doi ? `DOI ${paper.doi}` : null,
    paper.arxiv_id ? `arXiv:${paper.arxiv_id}` : null,
    paper.pmid ? `PMID ${paper.pmid}` : null,
    paper.openalex_id ? `OpenAlex ${paper.openalex_id}` : null
  ].filter((value): value is string => Boolean(value));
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
  const score = typeof paper.ranking_score === "number" ? paper.ranking_score : null;
  const reasons = paper.match_reasons.length
    ? paper.match_reasons
    : [`${paper.evidence_level} 证据`, paper.relevance_band ?? "待核验"];
  return (
    <article className="paper-card">
      {rank ? <div className="paper-rank" aria-hidden="true">{String(rank).padStart(2, "0")}</div> : null}
      <div className="paper-content">
        <h2>{paper.title}</h2>
        <p className="paper-authors">
          {paper.authors.length ? paper.authors.join("、") : "作者信息未提供"}
        </p>
        <p className="paper-id">
          {identifiers(paper).length ? (
            identifiers(paper).map((value, index) => (
              <span key={value}>
                {index ? <i>·</i> : null}
                {value}
              </span>
            ))
          ) : (
            <span>来源记录 · 无公开标识符</span>
          )}
        </p>
        <div className={`summary-box summary-${summaryClass}`}>
          <div className="summary-head">
            <span className="summary-badge">中文摘要</span>
          </div>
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
        </div>
        <details className="abstract-details">
          <summary>查看摘要原文</summary>
          <p>{cleanAbstract(paper.abstract)}</p>
        </details>
        <div className="reason-list" aria-label="匹配依据">
          {reasons.map((reason) => (
            <span key={reason}>{reason}</span>
          ))}
        </div>
      </div>
      <aside className="paper-aside">
        <dl className="paper-meta">
          {paper.venue ? (
            <>
              <dt>出处</dt>
              <dd>{paper.venue}</dd>
            </>
          ) : null}
          <dt>年份</dt>
          <dd>{paper.year ?? "未知"}</dd>
          {paper.citation_count ? (
            <>
              <dt>被引</dt>
              <dd>{paper.citation_count}</dd>
            </>
          ) : null}
          <dt>证据</dt>
          <dd>{paper.evidence_level}</dd>
        </dl>
        {score !== null ? (
          <div className="paper-score">
            <span className="score-value">{score.toFixed(2)}</span>
            <span className="score-meter" aria-hidden="true">
              <i style={{ width: `${Math.max(0, Math.min(1, score)) * 100}%` }} />
            </span>
            <span className="score-note">重排相关性</span>
          </div>
        ) : null}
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
      </aside>
    </article>
  );
}
