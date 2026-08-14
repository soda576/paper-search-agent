import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";

import {
  ApiError,
  addLibraryPaper,
  createFolder,
  deleteFolder,
  getCachedSummaries,
  getCapabilities,
  getFolders,
  getLibraryPapers,
  getSearch,
  getSearchHistory,
  getSearchResults,
  moveLibraryPaper,
  removeLibraryPaper,
  renameFolder,
  runSearch,
  summarizePapers,
  type LibraryFolder,
  type LibraryPaper,
  type PaperCandidate,
  type PaperSummary,
  type SearchHistoryItem,
  type SearchJob
} from "./api";
import { KnowledgeLibraryPage } from "./KnowledgeLibraryPage";
import { SearchPage } from "./SearchPage";
import { SettingsPanel } from "./SettingsPanel";

type SearchState = "ready" | "loading" | "complete" | "empty" | "error";
const exampleQuery = "查找 2017 年提出 Transformer 架构、使用自注意力替代循环网络的论文";

export default function App() {
  const [page, setPage] = useState<"search" | "library">("search");
  const [connected, setConnected] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [query, setQuery] = useState(exampleQuery);
  const [searchState, setSearchState] = useState<SearchState>("ready");
  const [searchId, setSearchId] = useState<string | null>(null);
  const [job, setJob] = useState<SearchJob | null>(null);
  const [progressExpanded, setProgressExpanded] = useState(true);
  const [papers, setPapers] = useState<PaperCandidate[]>([]);
  const [additionalPapers, setAdditionalPapers] = useState<PaperCandidate[]>([]);
  const [additionalExpanded, setAdditionalExpanded] = useState(false);
  const [summaries, setSummaries] = useState<Record<string, PaperSummary>>({});
  const [summarizingIds, setSummarizingIds] = useState<Set<string>>(new Set());
  const [summaryState, setSummaryState] = useState<"idle" | "running" | "completed" | "failed">("idle");
  const [history, setHistory] = useState<SearchHistoryItem[]>([]);
  const [historyExpanded, setHistoryExpanded] = useState(false);
  const [historyLoadingId, setHistoryLoadingId] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState("");
  const [folders, setFolders] = useState<LibraryFolder[]>([]);
  const [libraryPapers, setLibraryPapers] = useState<LibraryPaper[]>([]);
  const [savedIds, setSavedIds] = useState<Set<string>>(new Set());
  const [selectedFolder, setSelectedFolder] = useState<number | undefined>();
  const [filter, setFilter] = useState("");
  const [libraryLoading, setLibraryLoading] = useState(false);
  const [savingIds, setSavingIds] = useState<Set<string>>(new Set());
  const activeRequest = useRef<AbortController | null>(null);

  async function refreshFolders() {
    const nextFolders = await getFolders();
    setFolders(nextFolders);
  }

  async function reconnectAfterSettingsSave() {
    setConnected(false);
    for (let attempt = 0; attempt < 20; attempt += 1) {
      await new Promise((resolve) => window.setTimeout(resolve, 300));
      try {
        await getCapabilities();
        setConnected(true);
        return;
      } catch {
        // The CLI restarts the API after the local settings file changes.
      }
    }
  }

  async function refreshHistory() {
    try {
      setHistory(await getSearchHistory());
    } catch {
      // Search results remain usable when the optional local history refresh fails.
    }
  }

  async function refreshLibrary(folderId = selectedFolder, titleFilter = filter) {
    setLibraryLoading(true);
    try {
      const [nextFolders, nextPapers, allPapers] = await Promise.all([
        getFolders(),
        getLibraryPapers(folderId, titleFilter),
        getLibraryPapers()
      ]);
      setFolders(nextFolders);
      setLibraryPapers(nextPapers);
      setSavedIds(new Set(allPapers.map((item) => item.paper.id)));
    } catch {
      setLibraryPapers([]);
    } finally {
      setLibraryLoading(false);
    }
  }

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([
      getCapabilities(controller.signal),
      getFolders(controller.signal),
      getLibraryPapers(),
      getSearchHistory(8, controller.signal).catch(() => [])
    ])
      .then(([, nextFolders, nextPapers, nextHistory]) => {
        setConnected(true);
        setFolders(nextFolders);
        setLibraryPapers(nextPapers);
        setSavedIds(new Set(nextPapers.map((item) => item.paper.id)));
        setHistory(nextHistory);
      })
      .catch(() => setConnected(false));
    return () => controller.abort();
  }, []);

  useEffect(() => () => activeRequest.current?.abort(), []);

  async function loadSummaries(id: string, targets: PaperCandidate[]) {
    if (!targets.length) return;
    const targetIds = targets.map((paper) => paper.id);
    setSummarizingIds((current) => new Set([...current, ...targetIds]));
    setSummaryState("running");
    try {
      const batch = await summarizePapers(id, targets.map((paper) => paper.id));
      setSummaries((current) => ({
        ...current,
        ...Object.fromEntries(batch.items.map((item) => [item.paper_id, item]))
      }));
      setSummaryState(batch.items.some((item) => item.status === "FAILED") ? "failed" : "completed");
    } catch {
      setSummaries((current) => ({
        ...current,
        ...Object.fromEntries(targets.map((paper) => [paper.id, {
          paper_id: paper.id,
          summary: null,
          basis: "ABSTRACT" as const,
          status: "FAILED" as const,
          cached: false,
          error_code: "SUMMARY_REQUEST_FAILED"
        }]))
      }));
      setSummaryState("failed");
    } finally {
      setSummarizingIds((current) => {
        const next = new Set(current);
        for (const paperId of targetIds) next.delete(paperId);
        return next;
      });
    }
  }

  async function submitSearch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!query.trim() || searchState === "loading" || !connected) return;
    activeRequest.current?.abort();
    const controller = new AbortController();
    activeRequest.current = controller;
    setSearchState("loading");
    setSearchId(null);
    setJob(null);
    setProgressExpanded(true);
    setPapers([]);
    setAdditionalPapers([]);
    setAdditionalExpanded(false);
    setSummaries({});
    setSummarizingIds(new Set());
    setSummaryState("idle");
    setErrorMessage("");
    try {
      const result = await runSearch(query.trim(), setJob, controller.signal);
      setSearchId(result.search.id);
      setPapers(result.papers);
      setAdditionalPapers(result.additionalPapers);
      if (result.search.status === "FAILED") {
        setErrorMessage(`后端返回失败状态：${result.search.error?.code ?? "ALL_SOURCES_FAILED"}`);
        setSearchState("error");
        return;
      }
      setSearchState(result.papers.length ? "complete" : "empty");
      await refreshHistory();
      window.setTimeout(() => setProgressExpanded(false), 650);
      await loadSummaries(result.search.id, result.papers.slice(0, 5));
    } catch (error) {
      if (controller.signal.aborted) return;
      const code = error instanceof ApiError ? error.code : undefined;
      setErrorMessage(code ? `后端返回失败状态：${code}` : "无法连接检索后端，请确认 API 服务已经启动。");
      setSearchState("error");
    } finally {
      if (activeRequest.current === controller) activeRequest.current = null;
    }
  }

  async function toggleAdditional() {
    const next = !additionalExpanded;
    setAdditionalExpanded(next);
    if (next && searchId) {
      const missing = additionalPapers.filter(
        (paper) => !summaries[paper.id] && !summarizingIds.has(paper.id)
      );
      if (missing.length) await loadSummaries(searchId, missing);
    }
  }

  async function restoreSearch(item: SearchHistoryItem) {
    if (historyLoadingId || searchState === "loading") return;
    activeRequest.current?.abort();
    const controller = new AbortController();
    activeRequest.current = controller;
    setHistoryLoadingId(item.id);
    setQuery(item.query);
    setSearchState("loading");
    setSearchId(null);
    setJob(null);
    setProgressExpanded(false);
    setPapers([]);
    setAdditionalPapers([]);
    setAdditionalExpanded(false);
    setSummaries({});
    setSummarizingIds(new Set());
    setSummaryState("idle");
    setErrorMessage("");
    try {
      const [search, results] = await Promise.all([
        getSearch(item.id, controller.signal),
        getSearchResults(item.id, controller.signal)
      ]);
      const allPapers = [...results.items, ...results.additional_items];
      const cached = allPapers.length
        ? await getCachedSummaries(search.id, allPapers.map((paper) => paper.id), controller.signal)
        : null;
      setSearchId(search.id);
      setPapers(results.items);
      setAdditionalPapers(results.additional_items);
      setSummaries(Object.fromEntries((cached?.items ?? []).map((summary) => [summary.paper_id, summary])));
      setSearchState(search.status === "FAILED" ? "error" : results.items.length ? "complete" : "empty");
      if (search.status === "FAILED") {
        setErrorMessage(`后端返回失败状态：${search.error?.code ?? "ALL_SOURCES_FAILED"}`);
      }
    } catch (error) {
      if (controller.signal.aborted) return;
      const code = error instanceof ApiError ? error.code : undefined;
      setErrorMessage(code ? `历史结果读取失败：${code}` : "无法读取这次历史检索。");
      setSearchState("error");
    } finally {
      setHistoryLoadingId(null);
      if (activeRequest.current === controller) activeRequest.current = null;
    }
  }

  async function summarizePaper(paper: PaperCandidate) {
    if (!searchId || summarizingIds.has(paper.id)) return;
    await loadSummaries(searchId, [paper]);
  }

  async function savePaper(paper: PaperCandidate) {
    if (!searchId || savingIds.has(paper.id)) return;
    setSavingIds((current) => new Set(current).add(paper.id));
    try {
      await addLibraryPaper(searchId, paper.id);
      await refreshLibrary();
    } finally {
      setSavingIds((current) => {
        const next = new Set(current);
        next.delete(paper.id);
        return next;
      });
    }
  }

  async function handleCreateFolder(name: string) {
    await createFolder(name);
    await refreshFolders();
  }

  async function handleRenameFolder(folder: LibraryFolder, name: string) {
    if (!name.trim() || name.trim() === folder.name) return;
    await renameFolder(folder.id, name);
    await refreshLibrary();
  }

  async function handleDeleteFolder(folder: LibraryFolder) {
    await deleteFolder(folder.id);
    if (selectedFolder === folder.id) setSelectedFolder(undefined);
    await refreshLibrary(selectedFolder === folder.id ? undefined : selectedFolder, filter);
  }

  async function selectFolder(folderId?: number) {
    setSelectedFolder(folderId);
    await refreshLibrary(folderId, filter);
  }

  async function updateFilter(value: string) {
    setFilter(value);
    await refreshLibrary(selectedFolder, value);
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <button className="brand" type="button" onClick={() => setPage("search")}>
          <span aria-hidden="true">文</span><strong>论文研读</strong>
        </button>
        <nav aria-label="主导航">
          <button className={page === "search" ? "active" : ""} type="button" onClick={() => setPage("search")}>论文检索</button>
          <button className={page === "library" ? "active" : ""} type="button" onClick={() => { setPage("library"); void refreshLibrary(); }}>知识库</button>
        </nav>
        <div className="topbar-actions">
          <span className={`connection ${connected ? "ready" : "error"}`}>{connected ? "后端已连接" : "后端未连接"}</span>
          <button className="settings-trigger" type="button" onClick={() => setSettingsOpen(true)} aria-label="打开运行设置" title="运行设置">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 8.7a3.3 3.3 0 1 0 0 6.6 3.3 3.3 0 0 0 0-6.6Zm8 3.3-1.8-1 .1-2.1-2.2-1.3-1.7 1.2-1.8-1-.2-2.1H9.8l-.2 2.1-1.8 1-1.7-1.2-2.2 1.3.1 2.1-1.8 1v2.6l1.8 1-.1 2.1L6.1 19l1.7-1.2 1.8 1 .2 2.1h2.6l.2-2.1 1.8-1 1.7 1.2 2.2-1.3-.1-2.1 1.8-1V12Z" /></svg>
          </button>
        </div>
      </header>
      {page === "search" ? (
        <SearchPage
          query={query}
          onQueryChange={setQuery}
          onSubmit={submitSearch}
          state={searchState}
          job={job}
          progressExpanded={progressExpanded}
          onToggleProgress={() => setProgressExpanded((current) => !current)}
          history={history}
          historyExpanded={historyExpanded}
          historyLoadingId={historyLoadingId}
          onToggleHistory={() => setHistoryExpanded((current) => !current)}
          onRestoreHistory={(item) => void restoreSearch(item)}
          papers={papers}
          additionalPapers={additionalPapers}
          additionalExpanded={additionalExpanded}
          onToggleAdditional={() => void toggleAdditional()}
          summaries={summaries}
          summarizingIds={summarizingIds}
          summaryState={summaryState}
          savedIds={savedIds}
          savingIds={savingIds}
          onSave={(paper) => void savePaper(paper)}
          onSummarize={(paper) => void summarizePaper(paper)}
          errorMessage={errorMessage}
          connected={connected}
        />
      ) : (
        <KnowledgeLibraryPage
          folders={folders}
          papers={libraryPapers}
          selectedFolder={selectedFolder}
          filter={filter}
          loading={libraryLoading}
          onSelectFolder={(id) => void selectFolder(id)}
          onFilter={(value) => void updateFilter(value)}
          onCreateFolder={(name) => void handleCreateFolder(name)}
          onRenameFolder={(folder, name) => void handleRenameFolder(folder, name)}
          onDeleteFolder={(folder) => void handleDeleteFolder(folder)}
          onMovePaper={(paperId, folderId) => void moveLibraryPaper(paperId, folderId).then(() => refreshLibrary())}
          onRemovePaper={(paperId) => void removeLibraryPaper(paperId).then(() => refreshLibrary())}
        />
      )}
      <SettingsPanel open={settingsOpen} onClose={() => setSettingsOpen(false)} onSaved={() => void reconnectAfterSettingsSave()} />
    </div>
  );
}
