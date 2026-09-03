import type { FormEvent } from "react";

import type { PaperCandidate, PaperSummary, SearchHistoryItem, SearchJob } from "./api";
import { PaperCard } from "./PaperCard";
import { SearchHistory } from "./SearchHistory";
import { SearchProgress } from "./SearchProgress";

const exampleQueries = [
  "低资源场景的中文医学大模型指令微调方法",
  "RAG 幻觉抑制的最新方法",
  "图神经网络在药物发现中的应用，2023 年后"
];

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
        <p className="eyebrow">研究问题 · Research Question</p>
        <h1>
          把一句研究问题，
          <br />
          变成<em>十篇可追溯</em>的论文。
        </h1>
        <p className="hero-dek">
          解析时间与主题约束 · 多源检索 · <b>一次查询演化与一跳引用扩展</b> · 大模型集合级重排
        </p>
        <form className="search-card" onSubmit={onSubmit}>
          <label className="visually-hidden" htmlFor="research-query">
            研究问题或论文条件
          </label>
          <textarea
            id="research-query"
            value={query}
            placeholder="例：查找 2017 年提出 Transformer 架构、使用自注意力替代循环网络的论文"
            onChange={(event) => onQueryChange(event.target.value)}
            onKeyDown={(event) => {
              if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
                event.preventDefault();
                event.currentTarget.form?.requestSubmit();
              }
            }}
            rows={3}
          />
          <div className="search-card-bar">
            <span className="search-hint">
              <kbd>⌘</kbd> <kbd>↵</kbd> 开始检索
            </span>
            <button className="search-button" disabled={!query.trim() || state === "loading" || !connected}>
              {state === "loading" ? "检索中…" : "开始检索"}
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <path d="M5 12h14m-6-6 6 6-6 6" />
              </svg>
            </button>
          </div>
        </form>
        <div className="search-examples">
          {exampleQueries.map((example) => (
            <button key={example} type="button" onClick={() => onQueryChange(example)}>
              {example}
            </button>
          ))}
        </div>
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
          <div className="results-heading-copy">
            <h2>检索结果</h2>
            <span className="results-sub">基于多源候选重排 · 附加匹配原因与来源证据</span>
          </div>
          {state === "complete" ? <span className="results-count">{papers.length} 篇正式结果</span> : null}
        </div>
        {state === "complete" ? (
          <div className="ledger-head" aria-hidden="true">
            <span>编号</span>
            <span>题名 · 作者 · 中文摘要</span>
            <span>出处 / 评分</span>
          </div>
        ) : null}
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
