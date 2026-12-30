import { BookCover } from "./BookCover";
import { ChoiceMenu } from "./ChoiceMenu";
import { useId, useRef, useState } from "react";

import type { LibraryFolder, PaperCandidate, PaperSummary } from "./api";
import { AbstractText } from "./AbstractText";
import { FolderPicker } from "./FolderPicker";
import { flyPaperToLibrary } from "./paperFlight";

function identifiers(paper: PaperCandidate): string[] {
  return [
    paper.doi ? `DOI ${paper.doi}` : null,
    paper.arxiv_id ? `arXiv:${paper.arxiv_id}` : null,
    paper.pmid ? `PMID ${paper.pmid}` : null,
    paper.openalex_id ? `OpenAlex ${paper.openalex_id}` : null
  ].filter((value): value is string => Boolean(value));
}

export function PaperCard({
  paper,
  rank,
  recommendation,
  summary,
  summarizing,
  onSummarize,
  onOpenFolder,
  saving,
  onSave,
  folders,
  folderId,
  onMove,
  onRemove,
  onOpenReader,
  onTranslate
}: {
  paper: PaperCandidate;
  rank?: number;
  recommendation?: string;
  summary?: PaperSummary | null;
  summarizing?: boolean;
  onSummarize?: () => void;
  onOpenFolder?: (id: number) => void;
  saving?: boolean;
  onSave?: (destination: number | string) => Promise<void>;
  folders?: LibraryFolder[];
  folderId?: number;
  onMove?: (folderId: number) => void;
  onRemove?: () => void;
  onOpenReader?: () => void;
  onTranslate?: () => Promise<string>;
}) {
  const [abstractOpen, setAbstractOpen] = useState(false);
  const detailsId = useId();
  const card = useRef<HTMLElement>(null);
  const providers = [...new Set(paper.provenance.map((item) => item.provider))];
  const sourceUrl = paper.landing_url ?? paper.source_url;
  const score = typeof paper.ranking_score === "number" ? paper.ranking_score.toFixed(2) : null;
  const ids = identifiers(paper);
  const hasAbstract = Boolean(paper.abstract?.trim());
  const authors = paper.authors.join("、");
  const abstractLabel = hasAbstract ? "摘要原文与来源" : "来源详情";

  return (
    <article className="paper-card" ref={card}>
      <button className="paper-abstract-icon" type="button" aria-label={abstractLabel}
        title={abstractLabel} aria-expanded={abstractOpen} aria-controls={detailsId}
        onClick={() => setAbstractOpen((open) => !open)}>
        <BookCover paper={paper}/>
      </button>
      <div className="paper-content">
        <div className="paper-title-row">
          {rank && <small className="result-rank" aria-label={`第 ${rank} 名`}>{rank}</small>}
          <h2>{paper.title}</h2>
          {rank && score && <button type="button" className="paper-score" aria-expanded={abstractOpen}
            onClick={() => setAbstractOpen(!abstractOpen)} title="查看相关度计算和匹配依据">相关度 {score}</button>}
        </div>
        {authors ? <p className="paper-authors" title={authors}>{authors}</p> : null}
        <p className="paper-meta">
          {recommendation && <span>{recommendation}</span>}
          {paper.venue ? <span className="paper-venue" title={paper.venue}>{paper.venue}</span> : null}
          <span>{paper.year ?? "年份未知"}</span>
          {paper.citation_count ? <span>被引 {paper.citation_count}</span> : null}
        </p>
        <div className="paper-actions">
          {!summary && !summarizing && hasAbstract && onSummarize ? (
            <button className="text-button" type="button" onClick={onSummarize}>生成摘要</button>
          ) : null}
          {onMove && folders ? (
            <ChoiceMenu label={`移动《${paper.title}》`} value={String(folderId)}
              options={folders.map((f) => ({ value: String(f.id), label: f.name }))}
              onChange={(id) => onMove(Number(id))} />
          ) : null}
          {onRemove ? (
            <button className="text-button danger" type="button" onClick={onRemove}>
              移除
            </button>
          ) : null}
          <a href={sourceUrl} target="_blank" rel="noreferrer">
            查看论文原站
          </a>
          {onOpenReader ? (
            <button className="text-button" type="button" onClick={onOpenReader}>
              精读
            </button>
          ) : null}
          {onSave && folders && onOpenFolder ? (
            <FolderPicker folders={folders} savedFolderId={folderId} onOpenFolder={onOpenFolder} saving={saving}
              onSave={async (destination) => {
                await onSave(destination);
                if (card.current) flyPaperToLibrary(card.current);
              }} />
          ) : null}
        </div>
        {summary || summarizing ? (
          <div className="summary-box">
            {summary?.status === "COMPLETED" ? (
              <>
                <span className="summary-badge">中文摘要</span>
                <p>{summary.summary}</p>
              </>
            ) : summary?.status === "FAILED" ? (
              <p>摘要生成失败</p>
            ) : summary?.status === "ABSTRACT_UNAVAILABLE" ? (
              <p>暂无摘要</p>
            ) : (
              <p>生成摘要中…</p>
            )}
          </div>
        ) : null}
        <div id={detailsId} hidden={!abstractOpen}>
          <div className="paper-details">
            {hasAbstract && paper.abstract ? <AbstractText abstract={paper.abstract} onTranslate={onTranslate} /> : null}
            {score && paper.ranking_components ? <div className="score-explanation">
              <strong>相关度 {score}</strong> = 检索分 {paper.ranking_components.retrieval.toFixed(3)} × 65%
              + 题名、摘要及元数据核验分 {paper.ranking_components.verification.toFixed(3)} × 35%
              <p>检索分综合题名与摘要的查询词覆盖、来源排名、跨来源命中、年份及元数据。按描述寻找原作时，还会参考摘要中的作者贡献陈述及有上限的被引量权重。核验分综合查询条件的支持程度与文本匹配。先按证据等级分组，组内按分数降序。</p>
              {paper.criterion_judgements?.length ? <ul>
                {paper.criterion_judgements.map((item) => <li key={item.criterion_id}>{item.value} · {{
                  SUPPORT: "符合", PARTIAL_SUPPORT: "部分符合", UNKNOWN: "待核验", CONTRADICT: "冲突",
                }[item.verdict]}</li>)}
              </ul> : null}
            </div> : score ? <p className="paper-id">重排相关性 {score}</p> : null}
            {authors ? <p>{authors}</p> : null}
            {paper.venue ? <p>{paper.venue}</p> : null}
            <p className="paper-id">{[...ids, ...providers, paper.evidence_level].join(" · ")}</p>
            {paper.match_reasons.length ? (
              <ul className="reason-list" aria-label="匹配依据">
                {paper.match_reasons.map((reason) => <li key={reason}>{reason}</li>)}
              </ul>
            ) : null}
          </div>
        </div>
      </div>
    </article>
  );
}
