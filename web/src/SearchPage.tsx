import type { FormEvent } from "react";

import type { PaperCandidate, PaperSummary, SearchHistoryItem, SearchJob } from "./api";
import { PaperCard } from "./PaperCard";
import { SearchHistory } from "./SearchHistory";
import { SearchProgress } from "./SearchProgress";

export function SearchPage({
  query,
  onQueryChange,
  onSubmit,
  state,
  job,
  progressExpanded,
  onToggleProgress,
  history,
  historyExpanded,
  historyLoadingId,
  onToggleHistory,
  onRestoreHistory,
  papers,
  additionalPapers,
  additionalExpanded,
  onToggleAdditional,
  summaries,
  summarizingIds,
  summaryState,
  savedIds,
  savingIds,
  onSave,
  onSummarize,
  errorMessage,
  connected
}: {
  query: string;
  onQueryChange: (value: string) => void;
  onSubmit: (event: FormEvent<HTMLFormElement>) => void;
  state: "ready" | "loading" | "complete" | "empty" | "error";
  job: SearchJob | null;
  progressExpanded: boolean;
  onToggleProgress: () => void;
  history: SearchHistoryItem[];
  historyExpanded: boolean;
  historyLoadingId: string | null;
  onToggleHistory: () => void;
  onRestoreHistory: (item: SearchHistoryItem) => void;
  papers: PaperCandidate[];
  additionalPapers: PaperCandidate[];
  additionalExpanded: boolean;
  onToggleAdditional: () => void;
  summaries: Record<string, PaperSummary>;
  summarizingIds: Set<string>;
  summaryState: "idle" | "running" | "completed" | "failed";
  savedIds: Set<string>;
  savingIds: Set<string>;
  onSave: (paper: PaperCandidate) => void;
  onSummarize: (paper: PaperCandidate) => void;
  errorMessage: string;
  connected: boolean;
}) {
  return (
    <main>
      <section className="search-hero" aria-label="论文检索">
        <div>
          <span className="eyebrow">RESEARCH RETRIEVAL</span>
          <h1>找到真正相关的论文。</h1>
          <p>描述研究问题、方法、数据集或时间范围。系统会展示可审计的检索阶段与来源证据。</p>
        </div>
        <form className="search-form" onSubmit={onSubmit}>
          <label htmlFor="research-query">研究问题或论文条件</label>
          <textarea
            id="research-query"
            value={query}
            onChange={(event) => onQueryChange(event.target.value)}
            rows={3}
          />
          <button className="search-button" disabled={!query.trim() || state === "loading" || !connected}>
            {state === "loading" ? "检索中…" : "开始检索"}
          </button>
        </form>
      </section>

      <SearchHistory
        items={history}
        expanded={historyExpanded}
        loadingId={historyLoadingId}
        onToggle={onToggleHistory}
        onRestore={onRestoreHistory}
      />

      <SearchProgress
        job={job}
        expanded={progressExpanded}
        onToggle={onToggleProgress}
        summaryStatus={summaryState}
      />

      <section className="results-panel" aria-live="polite">
        <div className="results-heading">
          <div>
            <span className="eyebrow">PAPERS</span>
            <h2>检索结果</h2>
          </div>
          {state === "complete" ? <span>{papers.length} 篇正式结果</span> : null}
        </div>
        {state === "ready" ? (
          <div className="empty-state">
            <strong>从一个具体的研究问题开始</strong>
            <p>结果将在这里出现；每篇论文都可保存到本地知识库。</p>
          </div>
        ) : state === "loading" ? (
          <div className="loading-state" role="status">
            <span className="loading-line" />
            <span className="loading-line short" />
            <p>正在连接学术来源并整理候选论文</p>
          </div>
        ) : state === "error" ? (
          <div className="feedback-state error" role="alert">
            <strong>检索未完成</strong>
            <p>{errorMessage}</p>
          </div>
        ) : state === "empty" ? (
          <div className="feedback-state">
            <strong>没有找到可展示论文</strong>
            <p>请减少限定条件或调整研究主题后重试。</p>
          </div>
        ) : (
          <div className="paper-list">
            {papers.map((paper, index) => (
              <PaperCard
                key={paper.id}
                paper={paper}
                rank={index + 1}
                summary={summaries[paper.id]}
                summarizing={summarizingIds.has(paper.id)}
                onSummarize={() => onSummarize(paper)}
                saved={savedIds.has(paper.id)}
                saving={savingIds.has(paper.id)}
                onSave={() => onSave(paper)}
              />
            ))}
            {additionalPapers.length ? (
              <>
                {additionalExpanded ? (
                  <div className="additional-results">
                    {additionalPapers.map((paper, index) => (
                      <PaperCard
                        key={paper.id}
                        paper={paper}
                        rank={papers.length + index + 1}
                        summary={summaries[paper.id]}
                        summarizing={summarizingIds.has(paper.id)}
                        onSummarize={() => onSummarize(paper)}
                        saved={savedIds.has(paper.id)}
                        saving={savingIds.has(paper.id)}
                        onSave={() => onSave(paper)}
                      />
                    ))}
                  </div>
                ) : null}
                <button className="more-button" type="button" onClick={onToggleAdditional}>
                  {additionalExpanded ? "收起更多相关论文" : "展开更多相关论文"}
                </button>
              </>
            ) : null}
          </div>
        )}
      </section>
    </main>
  );
}
