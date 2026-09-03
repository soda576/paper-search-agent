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
  getRuntimeSettings,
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
  type RuntimeConfigStatus,
  type SearchHistoryItem,
  type SearchJob
} from "./api";
import { KnowledgeLibraryPage } from "./KnowledgeLibraryPage";
import { SearchPage } from "./SearchPage";
import { SettingsPanel } from "./SettingsPanel";
import {
  applyAccentPreference,
  applyThemePreference,
  loadAccentPreference,
  loadThemePreference,
  saveThemePreference,
  type AccentPreference,
  type ThemePreference
} from "./theme";

type SearchState = "ready" | "loading" | "complete" | "empty" | "error";
type SettingsPane = "model" | "sources" | "appearance" | "data";
const exampleQuery = "查找 2017 年提出 Transformer 架构、使用自注意力替代循环网络的论文";

export default function App() {
  const [page, setPage] = useState<"search" | "library">("search");
  const [connected, setConnected] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settingsPane, setSettingsPane] = useState<SettingsPane>("model");
  const [runtimeStatus, setRuntimeStatus] = useState<RuntimeConfigStatus | null>(null);
  const [themePreference, setThemePreference] = useState<ThemePreference>(() => loadThemePreference());
  const [accentPreference, setAccentPreference] = useState<AccentPreference>(() => loadAccentPreference());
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
  const onboarded = useRef(false);

  useEffect(() => {
    applyThemePreference(themePreference);
    applyAccentPreference(accentPreference);
    if (themePreference !== "auto") return;
    const media = globalThis.matchMedia("(prefers-color-scheme: dark)");
    const listener = () => applyThemePreference("auto");
    media.addEventListener("change", listener);
    return () => media.removeEventListener("change", listener);
  }, [accentPreference, themePreference]);

  function toggleTheme() {
    const next: ThemePreference = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    saveThemePreference(next);
    setThemePreference(next);
    applyThemePreference(next);
  }

  function openSettings(pane: SettingsPane = "model") {
    setSettingsPane(pane);
    setSettingsOpen(true);
  }

  async function refreshRuntimeStatus() {
    try {
      setRuntimeStatus(await getRuntimeSettings());
    } catch {
      // The status chip stays on its last known value when the API restarts.
    }
  }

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
        await refreshRuntimeStatus();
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
      getSearchHistory(8, controller.signal).catch(() => []),
      getRuntimeSettings(controller.signal).catch(() => null)
    ])
      .then(([, nextFolders, nextPapers, nextHistory, nextStatus]) => {
        setConnected(true);
        setFolders(nextFolders);
        setLibraryPapers(nextPapers);
        setSavedIds(new Set(nextPapers.map((item) => item.paper.id)));
        setHistory(nextHistory);
        if (nextStatus) setRuntimeStatus(nextStatus);
      })
      .catch(() => setConnected(false));
    return () => controller.abort();
  }, []);

  // First-run onboarding: without a configured model, walk the user into settings once.
  useEffect(() => {
    if (onboarded.current || !connected || !runtimeStatus) return;
    if (!runtimeStatus.model_provider_configured) {
      onboarded.current = true;
      openSettings("model");
    }
  }, [connected, runtimeStatus]);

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

  const activeProviderLabel = runtimeStatus?.providers.find(
    (provider) => provider.id === runtimeStatus.selector_provider
  )?.label;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <button className="brand" type="button" onClick={() => setPage("search")}>
            <span className="brand-mark" aria-hidden="true">
              <svg viewBox="0 0 1024 1024" focusable="false">
                <rect x="92" y="92" width="840" height="840" rx="186" fill="#f4efe3" stroke="#2b2823" strokeWidth="16" strokeOpacity=".55" />
                <g fill="none" stroke="#2b2823" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M302 274L258 156L390 234" strokeWidth="48" />
                  <path d="M722 274L766 156L634 234" strokeWidth="48" />
                  <path d="M512 196C352 196 262 322 268 470C274 646 372 806 512 806C652 806 750 646 756 470C762 322 672 196 512 196Z" strokeWidth="56" />
                  <circle cx="400" cy="428" r="66" fill="#f4efe3" strokeWidth="32" />
                  <circle cx="624" cy="428" r="66" fill="#f4efe3" strokeWidth="32" />
                  <circle cx="400" cy="428" r="30" fill="#2b2823" stroke="none" />
                  <circle cx="624" cy="428" r="30" fill="#2b2823" stroke="none" />
                  <path d="M512 486L466 566L558 566Z" strokeWidth="34" />
                  <path d="M214 818L810 818" strokeWidth="52" />
                </g>
              </svg>
            </span>
            <span className="brand-text">
              <strong>学术鸮</strong>
              <small>本地论文检索工作台</small>
            </span>
          </button>
          <nav className="nav" aria-label="主导航">
            <button className={page === "search" ? "active" : ""} type="button" onClick={() => setPage("search")}>论文检索</button>
            <button className={page === "library" ? "active" : ""} type="button" onClick={() => { setPage("library"); void refreshLibrary(); }}>知识库</button>
          </nav>
          <div className="topbar-actions">
            <span className={`connection ${connected ? "ready" : "error"}`}>{connected ? "后端已连接" : "后端未连接"}</span>
            <button
              className="model-chip"
              type="button"
              onClick={() => openSettings("model")}
              title="当前模型服务 · 点击配置"
            >
              <span className="dot" aria-hidden="true" />
              {runtimeStatus?.model_provider_configured
                ? runtimeStatus.selector_model ?? "已配置模型"
                : "配置模型服务"}
              {activeProviderLabel ? <span className="who">· {activeProviderLabel}</span> : null}
            </button>
            <button
              className="icon-btn theme-toggle"
              type="button"
              onClick={toggleTheme}
              aria-label="切换深浅主题"
              title="切换深浅主题"
            >
              <svg className="icon-moon" viewBox="0 0 24 24" aria-hidden="true"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8Z" /></svg>
              <svg className="icon-sun" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4" /><path d="M12 2v2m0 16v2M4.9 4.9l1.4 1.4m11.4 11.4 1.4 1.4M2 12h2m16 0h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" /></svg>
            </button>
            <button
              className="icon-btn settings-trigger"
              type="button"
              onClick={() => openSettings("model")}
              aria-label="打开运行设置"
              title="运行设置"
            >
              <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 8.7a3.3 3.3 0 1 0 0 6.6 3.3 3.3 0 0 0 0-6.6Zm8 3.3-1.8-1 .1-2.1-2.2-1.3-1.7 1.2-1.8-1-.2-2.1H9.8l-.2 2.1-1.8 1-1.7-1.2-2.2 1.3.1 2.1-1.8 1v2.6l1.8 1-.1 2.1L6.1 19l1.7-1.2 1.8 1 .2 2.1h2.6l.2-2.1 1.8-1 1.7 1.2 2.2-1.3-.1-2.1 1.8-1V12Z" /></svg>
            </button>
          </div>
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
      <SettingsPanel
        open={settingsOpen}
        initialPane={settingsPane}
        themePreference={themePreference}
        accentPreference={accentPreference}
        onThemeChange={setThemePreference}
        onAccentChange={(preference) => {
          setAccentPreference(preference);
          applyAccentPreference(preference);
        }}
        onClose={() => setSettingsOpen(false)}
        onSaved={() => void reconnectAfterSettingsSave()}
      />
    </div>
  );
}
