import { Icon } from "./WorkspaceIcons";
import { Avatar } from "./Avatar";
import { useEffect, useLayoutEffect, useReducer, useRef, useState } from "react";
import type { FormEvent } from "react";

import {
  ApiError,
  addLibraryPaper,
  createFolder,
  deleteFolder,
  editSearchHistory,
  saveAvatar,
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
  translatePaperAbstract,
  type LibraryFolder,
  type LibraryPaper,
  type PaperCandidate,
  type PaperSummary,
  type SearchHistoryItem,
  type SearchJob
} from "./api";
import { KnowledgeLibraryPage, type LibraryTopicSelection } from "./KnowledgeLibraryPage";
import { ResearchNavigation, ResearchWorkspace, type ResearchSection } from "./research/ResearchWorkspace";
import { TopicListPage } from "./research/TopicListPage";
import { MAX_TOPIC_PAPERS, searchStudyIntent, selectForStudy } from "./research/studyIntent";
import {
  createTopic,
  askStudy,
  addLibraryPapersToTopic,
  getCapabilities as getResearchCapabilities,
  registerResearchPaper,
  type ResearchCapabilities
} from "./research/api";
import { SearchPage, type SearchAction } from "./SearchPage";
import { SearchHistory } from "./SearchHistory";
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
type Page = "search" | "library" | "topics" | "topic";
type SearchTurn = SearchHistoryItem & { prompt: string; requestedCount?: number | null; allowAbstracts?: boolean };

function loadResearchNavigation(): { page: Page; topicId: string | null; section: ResearchSection } {
  try {
    const saved = JSON.parse(sessionStorage.getItem("research-navigation") ?? "null");
    if (saved && typeof saved.topicId === "string" &&
        /^[0-9a-f-]{36}$/i.test(saved.topicId) &&
        ["dialog", "reader", "comparison", "plan", "execution", "report"].includes(saved.section)) {
      return { page: "topic", topicId: saved.topicId, section: saved.section };
    }
  } catch {
    // 无效存储或浏览器禁止存储时，仍可从首页进入专题。
  }
  return { page: "search", topicId: null, section: "reader" };
}

export default function App() {
  const [initialNavigation] = useState(loadResearchNavigation);
  const [page, setPage] = useState<Page>(initialNavigation.page);
  const [topicId, setTopicId] = useState<string | null>(initialNavigation.topicId);
  const [researchSection, setResearchSection] = useState<ResearchSection>(initialNavigation.section);
  const [topicRevision, refreshTopics] = useReducer(n => n + 1, 0);

  useEffect(() => {
    try {
      if (page === "topic" && topicId) {
        sessionStorage.setItem("research-navigation", JSON.stringify({ topicId, section: researchSection }));
      } else {
        sessionStorage.removeItem("research-navigation");
      }
    } catch {
      // 存储不可用不阻止当前页面交互。
    }
  }, [page, topicId, researchSection]);
  const [researchCapabilities, setResearchCapabilities] = useState<ResearchCapabilities | null>(null);
  const [connected, setConnected] = useState(false);
  const [connecting, setConnecting] = useState(true);
  const [connectionError, setConnectionError] = useState("");
  const [avatar, setAvatar] = useState(0);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const settingsReturnFocus = useRef<HTMLElement | null>(null);
  const [settingsPane, setSettingsPane] = useState<SettingsPane>("model");
  const [themePreference, setThemePreference] = useState<ThemePreference>(() => loadThemePreference());
  const [accentPreference, setAccentPreference] = useState<AccentPreference>(() => loadAccentPreference());
  const [query, setQuery] = useState("");
  const [searchState, setSearchState] = useState<SearchState>("ready");
  const [searchId, setSearchId] = useState<string | null>(null);
  const [job, setJob] = useState<SearchJob | null>(null);
  const [papers, setPapers] = useState<PaperCandidate[]>([]);
  const [additionalPapers, setAdditionalPapers] = useState<PaperCandidate[]>([]);
  const [additionalVisibleCount, setAdditionalVisibleCount] = useState(0);
  const [summaries, setSummaries] = useState<Record<string, PaperSummary>>({});
  const [summarizingIds, setSummarizingIds] = useState<Set<string>>(new Set());
  const [history, setHistory] = useState<SearchHistoryItem[]>([]);
  const [historyLoadingId, setHistoryLoadingId] = useState<string | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(() => !window.matchMedia?.("(max-width: 760px)").matches);
  const [currentTurn, setCurrentTurn] = useState<SearchTurn | null>(null);
  const [previousTurns, setPreviousTurns] = useState<SearchTurn[]>([]);
  const [errorMessage, setErrorMessage] = useState("");
  const [flashAvailable, setFlashAvailable] = useState(false);
  const [flashAssist, setFlashAssist] = useState(true);
  const [deepSearch, setDeepSearch] = useState(false);
  const [localSearchAvailable, setLocalSearchAvailable] = useState(false);
  const [localSearchResult, setLocalSearchResult] = useState(false);
  const [folders, setFolders] = useState<LibraryFolder[]>([]);
  const [libraryPapers, setLibraryPapers] = useState<LibraryPaper[]>([]);
  const [selectedFolder, setSelectedFolder] = useState<number | undefined>();
  const [filter, setFilter] = useState("");
  const [libraryLoading, setLibraryLoading] = useState(false);
  const [librarySelection, setLibrarySelection] = useState<LibraryTopicSelection | null>(null);
  const [savingIds, setSavingIds] = useState<Set<string>>(new Set());
  const activeRequest = useRef<AbortController | null>(null);
  const [attachments, setAttachments] = useState<LibraryPaper[]>([]);
  const [creating, setCreating] = useState(false);
  const [materials, setMaterials] = useState(false);
  const [historyFilter, setHistoryFilter] = useState(false);
  const [libraryIntent, setLibraryIntent] = useState<"read" | "review" | null>(null);

  useEffect(() => {
    const narrow = window.matchMedia?.("(max-width: 760px)");
    const adaptSidebar = () => setSidebarOpen(!narrow?.matches);
    narrow?.addEventListener?.("change", adaptSidebar);
    return () => narrow?.removeEventListener?.("change", adaptSidebar);
  }, []);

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
    if (!settingsOpen && document.activeElement instanceof HTMLElement) {
      settingsReturnFocus.current = document.activeElement;
    }
    setSettingsPane(pane);
    setSettingsOpen(true);
  }

  function closeSettings() {
    setSettingsOpen(false);
    requestAnimationFrame(() => settingsReturnFocus.current?.focus());
  }

  async function loadConnection(signal?: AbortSignal) {
    const [capabilities, nextFolders, allPapers, nextHistory, nextStatus, nextResearch] = await Promise.all([
      getCapabilities(signal), getFolders(signal), getLibraryPapers(),
      getSearchHistory(50, signal), getRuntimeSettings(signal),
      getResearchCapabilities(signal)
    ]);
    if (signal?.aborted) return;
    setLocalSearchAvailable(Boolean(capabilities.local_search_available));
    setFolders(nextFolders);
    setLibraryPapers(allPapers);
    setHistory(nextHistory);
    setFlashAvailable(nextStatus.model_provider_configured && nextStatus.selector_model === "deepseek-v4-flash"
      && /^https:\/\/api\.deepseek\.com(\/v1)?\/?$/.test(nextStatus.selector_base_url ?? ""));
    setAvatar(nextStatus.avatar ?? 0);
    setResearchCapabilities(nextResearch);
    setConnected(true);
    setConnectionError("");
  }

  async function retryConnection(signal?: AbortSignal) {
    setConnecting(true);
    setConnected(false);
    setConnectionError("");
    try {
      await loadConnection(signal);
    } catch {
      if (!signal?.aborted) setConnectionError("无法连接本地后端或读取启动数据。请稍候重试；若持续失败，请重新打开学术鸮桌面版。");
    } finally {
      if (!signal?.aborted) setConnecting(false);
    }
  }

  async function refreshFolders() {
    const nextFolders = await getFolders();
    setFolders(nextFolders);
  }

  async function reconnectAfterSettingsSave() {
    setConnected(false);
    setConnecting(true);
    setConnectionError("");
    for (let attempt = 0; attempt < 20; attempt += 1) {
      await new Promise((resolve) => window.setTimeout(resolve, 300));
      try {
        await loadConnection();
        setConnecting(false);
        return;
      } catch {
        // The desktop restarts the API after the local settings file changes.
      }
    }
    setConnecting(false);
    setConnectionError("无法连接本地后端或读取启动数据。请重试连接，或重新打开学术鸮桌面版。");
  }

  async function refreshHistory() {
    try {
      setHistory(await getSearchHistory(50));
    } catch {
      // Search results remain usable when the optional local history refresh fails.
    }
  }

  async function refreshLibrary() {
    setLibraryLoading(true);
    try {
      const [nextFolders, allPapers] = await Promise.all([getFolders(), getLibraryPapers()]);
      setFolders(nextFolders);
      setLibraryPapers(allPapers);
    } catch {
      // Keep the cached library visible during a temporary restart.
    } finally {
      setLibraryLoading(false);
    }
  }

  useEffect(() => {
    const controller = new AbortController();
    void retryConnection(controller.signal);
    return () => controller.abort();
  }, []);

  /**
   * Register a paper into the research store and open a fresh topic on it.
   * The reader is always reached through a topic so the scope is explicit.
   */
  async function openReaderForPaper(paperId: string, fromSearchId?: string) {
    try {
      const researchPaper = await registerResearchPaper(paperId, fromSearchId);
      const topic = await createTopic({
        title: researchPaper.candidate.title,
        goal: "",
        paper_ids: [researchPaper.id],
        scope: []
      });
      setTopicId(topic.id);
      setResearchSection("reader");
      setPage("topic");
    } catch {
      setErrorMessage("无法为这篇论文建立研究专题，请确认后端已启动。");
    }
  }

  useEffect(() => () => activeRequest.current?.abort(), []);

  async function loadSummaries(id: string, targets: PaperCandidate[]) {
    if (!targets.length) return;
    const targetIds = targets.map((paper) => paper.id);
    setSummarizingIds((current) => new Set([...current, ...targetIds]));
    try {
      const batch = await summarizePapers(id, targets.map((paper) => paper.id));
      setSummaries((current) => ({
        ...current,
        ...Object.fromEntries(batch.items.map((item) => [item.paper_id, item]))
      }));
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
    } finally {
      setSummarizingIds((current) => {
        const next = new Set(current);
        for (const paperId of targetIds) next.delete(paperId);
        return next;
      });
    }
  }

  async function loadCachedSummaries(id: string, papers: PaperCandidate[], signal: AbortSignal) {
    if (!papers.length) return;
    try {
      const cached = await getCachedSummaries(id, papers.map((paper) => paper.id), signal);
      if (!signal.aborted) {
        setSummaries((current) => ({
          ...Object.fromEntries(cached.items.map((item) => [item.paper_id, item])),
          ...current
        }));
      }
    } catch {
      // Cached summaries are optional once the results are visible.
    }
  }

  async function submitResearch(selected?: PaperCandidate[], allowAbstracts=false,
    origin?: { id:string; papers:PaperCandidate[]; question:string }) {
    const question = origin?.question ?? query.trim();
    if (creating || !question) return;
    setCreating(true);
    setErrorMessage("");
    try {
      const source = selected ?? attachments.map(({paper}) => paper);
      const from = origin?.id ?? searchId ?? undefined;
      const registered = await Promise.all(source.map(p => registerResearchPaper(p.id, selected ? from : undefined)));
      const all = origin?.papers ?? [...papers, ...additionalPapers];
      const ids = [...new Set(registered.map(p => p.id))];
      const ranks = selected ? ids.map(id => {
        const original = selected[registered.findIndex(p => p.id === id)];
        return all.findIndex(p => p.id === original.id) + 1;
      }) : undefined;
      const topic = await createTopic({
        title: question.slice(0, 200), goal: question.slice(0,2000), paper_ids: ids, scope: []
      });
      await askStudy(topic.id, {question, ranks, allow_abstracts:allowAbstracts || undefined});
      setTopicId(topic.id);
      setResearchSection("dialog");
      setMaterials(false);
      setAttachments([]);
      setQuery("");
      setPage("topic");
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "无法创建研究专题，请重试。");
    } finally {
      setCreating(false);
    }
  }

  async function submitSearch(event: FormEvent<HTMLFormElement>, action: SearchAction, editIndex?: number, allowAbstracts=false) {
    event.preventDefault();
    if (attachments.length) return submitResearch(undefined,allowAbstracts);
    const refreshing = action === "refresh" && currentTurn;
    const prompt = refreshing ? refreshing.prompt : query.trim();
    if (!prompt || searchState === "loading" || !connected) return;
    const prefix = editIndex === undefined ? previousTurns : previousTurns.slice(0, editIndex);
    const parent = action === "followup" ? (editIndex === undefined ? currentTurn : prefix[prefix.length - 1]) : null;
    const plan = !refreshing && action !== "local" ? searchStudyIntent(prompt) : null;
    const subject = plan?.query ?? prompt;
    const combined = refreshing ? refreshing.query : parent ? `${parent.query}\n追加条件：${subject}` : subject;
    if (combined.length > 1000) {
      setErrorMessage("检索条件超过 1000 字，请缩短条件或新建检索。");
      return;
    }
    activeRequest.current?.abort();
    const controller = new AbortController();
    activeRequest.current = controller;
    setSearchState("loading");
    setSearchId(null);
    setJob(null);
    setPapers([]);
    setAdditionalPapers([]);
    setAdditionalVisibleCount(0);
    setSummaries({});
    setSummarizingIds(new Set());
    setErrorMessage("");
    setPreviousTurns(refreshing ? previousTurns : parent ? (editIndex === undefined ? [...previousTurns, parent] : prefix) : []);
    setCurrentTurn(null);
    try {
      setLocalSearchResult(action === "local");
      const result = await runSearch(combined, setJob, controller.signal,
        action === "local" ? "local" : deepSearch ? "deep" : "balanced", action === "refresh",
        flashAvailable && !deepSearch && action !== "local" ? flashAssist : undefined);
      if (controller.signal.aborted) return;
      setSearchId(result.search.id);
      setPapers(result.papers);
      setAdditionalPapers(result.additionalPapers);
      setAdditionalVisibleCount(Math.min(result.additionalPapers.length, Math.max(0, 5 - result.papers.length)));
      setCurrentTurn({
        id: result.search.id, query: combined, prompt, requestedCount: result.search.requested_count, status: result.search.status,
        allowAbstracts: !!plan && allowAbstracts,
        result_count: result.papers.length + result.additionalPapers.length,
        created_at: result.search.created_at,
      });
      if (result.search.status === "FAILED") {
        setErrorMessage(`后端返回失败状态：${result.search.error?.code ?? "ALL_SOURCES_FAILED"}`);
        setSearchState("error");
        return;
      }
      const available = [...result.papers,...result.additionalPapers];
      setQuery(plan && available.length ? plan.instruction : "");
      setSearchState(available.length ? "complete" : "empty");
      void refreshHistory();
      if (plan && available.length) {
        const confirmed = result.papers.filter(p=>!p.recommendation_note);
        const count = result.search.requested_count;
        if (count && count > MAX_TOPIC_PAPERS) {
          setErrorMessage("已完成检索，请从结果中选择最多 " + MAX_TOPIC_PAPERS + " 篇开展研究。");
        } else if (!confirmed.length || (count && count > confirmed.length)) {
          setErrorMessage("只找到 " + confirmed.length + " 篇符合条件的论文。请确认研究范围。");
        } else {
          try {
            const pool = confirmed.slice(0,count ?? undefined);
            const selected = selectForStudy(plan.instruction,pool,count ? pool : undefined);
            await submitResearch(selected,allowAbstracts,{id:result.search.id,papers:available,question:prompt});
            return;
          } catch (error) { setErrorMessage((error as Error).message); }
        }
      }
      await loadCachedSummaries(result.search.id,available,controller.signal);
    } catch (error) {
      if (controller.signal.aborted) return;
      if (parent || refreshing) {
        setCurrentTurn(currentTurn);
        setPreviousTurns(previousTurns);
      }
      const code = error instanceof ApiError ? error.code : undefined;
      setErrorMessage(code === "INVALID_PAPER_COUNT" ? "请选择 1 至 250 篇论文。"
        : code === "CITATION_UNAVAILABLE" ? "引用未核实，请确认题名或稍后重试。"
        : code === "LOCAL_EMBEDDING_UNAVAILABLE" ? "本地向量模型未就绪，请稍后重试。"
        : code ? `后端返回失败状态：${code}` : "无法连接检索后端，请确认 API 服务已经启动。");
      setSearchState("error");
    } finally {
      if (activeRequest.current === controller) activeRequest.current = null;
    }
  }

  async function restoreSearch(item: SearchHistoryItem, threadIndex?: number) {
    if (historyLoadingId || searchState === "loading") return;
    activeRequest.current?.abort();
    const controller = new AbortController();
    activeRequest.current = controller;
    setHistoryLoadingId(item.id);
    setDeepSearch(false);
    setSearchState("loading");
    setSearchId(null);
    setJob(null);
    setPapers([]);
    setAdditionalPapers([]);
    setAdditionalVisibleCount(0);
    setSummaries({});
    setSummarizingIds(new Set());
    setErrorMessage("");
    setCurrentTurn(null);
    setAttachments([]);
    const parts = item.query.split("\n追加条件：");
    const ancestors: SearchTurn[] = [];
    if (threadIndex === undefined) {
      for (let i = 0; i < parts.length - 1; i++) {
        const prefix = parts.slice(0, i + 1).join("\n追加条件：");
        const entry = history.find((row) => row.query === prefix && row.created_at <= item.created_at);
        if (!entry) break;
        ancestors.push({...entry, prompt: parts[i]});
      }
    }
    const restoredPrompt = threadIndex !== undefined ? previousTurns[threadIndex].prompt
      : parts.slice(ancestors.length).join("\n追加条件：");
    setPreviousTurns(threadIndex === undefined ? ancestors : previousTurns.slice(0, threadIndex));
    try {
      const [search, results] = await Promise.all([
        getSearch(item.id, controller.signal),
        getSearchResults(item.id, controller.signal)
      ]);
      setSearchId(search.id);
      const desktopTrace = search.execution_trace?.desktop_search as { profile?: string } | undefined;
      setLocalSearchResult(desktopTrace?.profile === "local");
      setPapers(results.items);
      setAdditionalPapers(results.additional_items);
      setAdditionalVisibleCount(Math.min(results.additional_items.length, Math.max(0, 5 - results.items.length)));
      setCurrentTurn({
        ...item, prompt: restoredPrompt, requestedCount: search.requested_count,
        result_count: results.items.length + results.additional_items.length,
      });
      setSearchState(search.status === "FAILED" ? "error" : results.items.length || results.additional_items.length ? "complete" : "empty");
      if (search.status === "FAILED") {
        setErrorMessage(search.error?.code === "CITATION_UNAVAILABLE" ? "引用未核实，请确认题名或稍后重试。" : `后端返回失败状态：${search.error?.code ?? "ALL_SOURCES_FAILED"}`);
      }
      setQuery("");
      setHistoryLoadingId(null);
      await loadCachedSummaries(search.id, [...results.items, ...results.additional_items], controller.signal);
    } catch (error) {
      if (controller.signal.aborted) return;
      const code = error instanceof ApiError ? error.code : undefined;
      setErrorMessage(code ? `历史结果读取失败：${code}` : "无法读取这次历史检索。");
      setSearchState("error");
    } finally {
      if (activeRequest.current === controller) {
        setHistoryLoadingId(null);
        activeRequest.current = null;
      }
    }
  }

  function startSearch() {
    if (creating) return;
    setDeepSearch(false);
    setAttachments([]);
    setMaterials(false);
    activeRequest.current?.abort();
    activeRequest.current = null;
    setPage("search");
    setQuery("");
    setSearchId(null);
    setSearchState("ready");
    setJob(null);
    setPapers([]);
    setAdditionalPapers([]);
    setAdditionalVisibleCount(0);
    setSummaries({});
    setSummarizingIds(new Set());
    setHistoryLoadingId(null);
    setErrorMessage("");
    setCurrentTurn(null);
    setPreviousTurns([]);
    if (window.matchMedia?.("(max-width: 760px)").matches) setSidebarOpen(false);
  }

  async function summarizePaper(paper: PaperCandidate) {
    if (!searchId || summarizingIds.has(paper.id)) return;
    await loadSummaries(searchId, [paper]);
  }

  async function savePaper(paper: PaperCandidate, destination: number | string) {
    if (!searchId || savingIds.has(paper.id)) return;
    setSavingIds((current) => new Set(current).add(paper.id));
    try {
      const added = await addLibraryPaper(searchId, paper.id, destination);
      if (typeof destination === "string") {
        setFolders((items) => items.some((item) => item.id === added.folder_id) ? items :
          [...items, { id: added.folder_id, name: destination, is_default: false, paper_count: 1 }]);
      }
      setLibraryPapers((items) => [added, ...items.filter((item) => item.paper.id !== paper.id)]);
      void refreshFolders().catch(() => undefined);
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
    await refreshLibrary();
  }

  function openLibrary(selection: LibraryTopicSelection | null = null, folderId?: number, intent: "read" | "review" | null = null) {
    setLibraryIntent(intent);
    setLibrarySelection(selection);
    setSelectedFolder(folderId);
    setFilter("");
    setPage("library");
    void refreshLibrary();
  }

  function returnToTopic() {
    if (!librarySelection) return;
    setTopicId(librarySelection.topicId);
    setLibrarySelection(null);
    setPage("topic");
  }

  async function confirmTopicSelection(paperIds: string[], destination?: string) {
    if (destination) {
      await addLibraryPapersToTopic(destination, paperIds);
      setTopicId(destination);
      setResearchSection("dialog");
      setPage("topic");
      return;
    }
    if (!librarySelection) {
      const selected = paperIds.flatMap((id) => libraryPapers.filter((item) => item.paper.id === id));
      if (selected.length !== paperIds.length) throw new Error("论文已变更，请重新选择。");
      startSearch();
      setAttachments(selected);
      setQuery(query || (libraryIntent === "review" ? "根据所选论文撰写中文综述，比较研究方法并标明出处。" : ""));
      requestAnimationFrame(() => document.getElementById("research-query")?.focus());
      return;
    }
    await addLibraryPapersToTopic(librarySelection.topicId, paperIds);
    returnToTopic();
  }

  useLayoutEffect(() => {
    document.scrollingElement?.scrollTo?.(0, 0);
  }, [page, topicId, researchSection, selectedFolder, currentTurn?.id]);

  useEffect(() => {
    function newChat(event: KeyboardEvent) {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "n" && !settingsOpen) {
        event.preventDefault();
        startSearch();
      }
    }
    window.addEventListener("keydown", newChat);
    return () => window.removeEventListener("keydown", newChat);
  }, [settingsOpen, creating]);

  const heading = page === "library" ? "论文库" : page === "topics" ? "研究成果" : page === "topic" ? "研究对话"
    : currentTurn?.title || currentTurn?.prompt || (searchState === "loading" ? "正在检索" : "新对话");
  const narrow = () => window.matchMedia?.("(max-width: 760px)").matches;
  function closeNarrowSidebar() {
    if (narrow()) setSidebarOpen(false);
  }

  return (
    <div className={`app-shell ${sidebarOpen ? "context-open" : "context-closed"}`} data-page={page}>
      <div className="window-grip pywebview-drag-region" aria-hidden="true" />
      <div className="workspace-frame">
      <div className="workspace-page" inert={settingsOpen} aria-hidden={settingsOpen}>
      <aside className="workspace-sidebar" id="workspace-sidebar" aria-label="工作区侧栏">
        <div className="workspace-sidebar-head">
          <button className="icon-btn sidebar-trigger" type="button" aria-controls="workspace-sidebar-content"
            aria-expanded={sidebarOpen} aria-label={sidebarOpen ? "收起侧栏" : "展开侧栏"}
            title={sidebarOpen ? "收起侧栏" : "展开侧栏"} onClick={() => setSidebarOpen(!sidebarOpen)}>
            <Icon name={sidebarOpen ? "collapse" : "expand"} />
          </button>
        </div>
        <div className="workspace-sidebar-content" id="workspace-sidebar-content" hidden={!sidebarOpen}>
          <nav className="destinations" aria-label="主导航">
            <button type="button" aria-current={page === "search" && !currentTurn ? "page" : undefined}
              onClick={startSearch}><Icon name="new"/>新对话<kbd>⌘ N</kbd></button>
            <button type="button" aria-current={page === "library" ? "page" : undefined}
              data-library-destination onClick={() => { openLibrary(); closeNarrowSidebar(); }}><Icon name="books"/>论文库</button>
            <button type="button" aria-current={page === "topic" || page === "topics" ? "page" : undefined}
              onClick={() => { setPage("topics"); closeNarrowSidebar(); }}><Icon name="folder"/>研究成果</button>
            <button type="button" aria-expanded={historyFilter && page === "search"}
              onClick={() => {
                setHistoryFilter(page !== "search" || !historyFilter);
                setPage("search");
              }}><Icon name="search"/>搜索对话</button>
          </nav>
        {page === "search" ? (
          <>
            <SearchHistory filtering={historyFilter} onEdit={async (item, title) => {
              await editSearchHistory(item.id, title);
              if (title === null) {
                setHistory((rows) => rows.filter((row) => row.id !== item.id));
                if (currentTurn?.id === item.id) startSearch();
                else setPreviousTurns((turns) => turns.filter((turn) => turn.id !== item.id));
              } else {
                setHistory((rows) => rows.map((row) => row.id === item.id ? { ...row, title } : row));
                setCurrentTurn((turn) => turn?.id === item.id ? { ...turn, title } : turn);
                setPreviousTurns((turns) => turns.map((turn) => turn.id === item.id ? { ...turn, title } : turn));
              }
              await refreshHistory();
            }} items={history} busy={searchState === "loading"} loadingId={historyLoadingId} activeId={currentTurn?.id}
              onRestore={(item) => {
                if (window.matchMedia?.("(max-width: 760px)").matches) setSidebarOpen(false);
                void restoreSearch(item);
              }} />
          </>
        ) : page === "library" ? (
          <nav aria-label="Paper Library 书架">
            <button className="workspace-side-button" type="button"
              aria-current={selectedFolder === undefined ? "true" : undefined}
              onClick={() => { setSelectedFolder(undefined); setFilter(""); }}>全部书架</button>
            {folders.map((shelf) => (
              <button key={shelf.id} className="workspace-side-button" type="button"
                aria-current={selectedFolder === shelf.id ? "true" : undefined}
                onClick={() => { setSelectedFolder(shelf.id); setFilter(""); }}>
                <span>{shelf.name}</span><small>{shelf.paper_count}</small>
              </button>
            ))}
          </nav>
        ) : (
          <ResearchNavigation
            topicId={page === "topic" ? topicId : null}
            revision={topicRevision}
            onBackToTopics={() => setPage("topics")}
            onSelectTopic={(id) => {
              setTopicId(id);
              setResearchSection("dialog");
              setPage("topic");
            }}
          />
        )}
        </div>
        {sidebarOpen && <div className="workspace-profile">
          <button type="button" className="local-avatar" aria-label="本机用户外观" onClick={() => openSettings("appearance")}>
            <Avatar index={avatar} /><span>本机用户</span>
          </button>
          <button className="icon-btn" type="button" onClick={toggleTheme} aria-label="切换深浅主题" title="切换深浅主题">
            <svg className="workspace-icon" viewBox="0 0 24 24"><path d="M21 13A9 9 0 1 1 11 3a7 7 0 0 0 10 10Z"/></svg>
          </button>
          <button className="icon-btn" type="button" aria-label="打开运行设置" title="设置" onClick={() => openSettings()}>
            <Icon name="settings"/>
          </button>
        </div>}
      </aside>
      {sidebarOpen && <button type="button" className="sidebar-shade" aria-label="关闭导航" onClick={() => setSidebarOpen(false)}/>}
      <div className="app-content">
      <header className="session-bar">
        <span title={heading}>{heading}</span>
        <button type="button" className="icon-btn" title="新建对话" aria-label="新建对话" onClick={startSearch}><Icon name="add"/></button>
        {page !== "search" && <button className="session-return" type="button" aria-label="论文检索" onClick={() => setPage("search")}>返回对话</button>}
        {page === "search" && <button type="button" className="icon-btn session-toggle" aria-label="会话资料" title="会话资料"
          aria-expanded={materials} onClick={() => setMaterials(!materials)}><Icon name="panel"/></button>}
      </header>
      {connectionError ? (
        <div className="notice error" role="alert">
          {connectionError}
          <button className="btn ghost small" type="button" disabled={connecting} onClick={() => void retryConnection()}>
            重试连接
          </button>
        </div>
      ) : null}
      {page === "search" ? (
        <SearchPage
          query={query}
          attachments={attachments}
          creating={creating}
          onRemoveAttachment={(id) => setAttachments((current) => current.filter((item) => item.paper.id !== id))}
          onLibrary={(intent) => openLibrary(null, undefined, intent)}
          materials={materials}
          onCloseMaterials={() => setMaterials(false)}
          onQueryChange={setQuery}
          onSubmit={submitSearch}
          onStudy={submitResearch}
          flashAssist={flashAvailable ? flashAssist : undefined}
          onFlashChange={setFlashAssist}
          deepSearch={deepSearch}
          onDeepChange={setDeepSearch}
          state={searchState}
          job={job}
          historyLoadingId={historyLoadingId}
          currentTurn={currentTurn}
          previousTurns={previousTurns}
          onRestoreTurn={(item, index) => void restoreSearch(item, index)}
          papers={papers}
          additionalPapers={additionalPapers}
          additionalVisibleCount={additionalVisibleCount}
          onLoadMore={() => setAdditionalVisibleCount((count) => Math.min(count + 20, additionalPapers.length))}
          summaries={summaries}
          summarizingIds={summarizingIds}
          folders={folders}
          savedFolders={new Map(libraryPapers.map((item) => [item.paper.id, item.folder_id]))}
          onOpenFolder={(id) => openLibrary(null, id)}
          savingIds={savingIds}
          onSave={savePaper}
          onSummarize={(paper) => void summarizePaper(paper)}
          onTranslate={(paper) => searchId ? translatePaperAbstract(paper.id, searchId) : Promise.reject()}
          errorMessage={errorMessage}
          connected={connected}
          localSearchAvailable={localSearchAvailable}
          localSearchResult={localSearchResult}
          onOpenReader={(paper) => void openReaderForPaper(paper.id, searchId ?? undefined)}
        />
      ) : page === "library" ? (
        <KnowledgeLibraryPage
          folders={folders}
          intent={libraryIntent}
          initialSelection={librarySelection ? [] : attachments.map(({ paper }) => paper.id)}
          papers={libraryPapers}
          selectedFolder={selectedFolder}
          filter={filter}
          loading={libraryLoading}
          onSelectFolder={setSelectedFolder}
          onFilter={setFilter}
          onCreateFolder={handleCreateFolder}
          onRenameFolder={handleRenameFolder}
          onDeleteFolder={handleDeleteFolder}
          onMovePaper={(paperId, folderId) => moveLibraryPaper(paperId, folderId).then(refreshLibrary)}
          onRemovePaper={(paperId) => removeLibraryPaper(paperId).then(refreshLibrary)}
          onOpenReader={librarySelection ? undefined : (paperId) => void openReaderForPaper(paperId)}
          topicSelection={librarySelection}
          onConfirmSelection={confirmTopicSelection}
          onCancelSelection={librarySelection ? returnToTopic : () => setPage("search")}
        />
      ) : page === "topics" ? (
        <TopicListPage
          onOpenTopic={(id, nextSection) => {
            setTopicId(id);
            setResearchSection((nextSection as ResearchSection) ?? "dialog");
            setPage("topic");
          }}
          onGoSearch={() => setPage("search")}
          capabilities={researchCapabilities}
        />
      ) : topicId ? (
        <ResearchWorkspace
          key={topicId}
          topicId={topicId}
          onStudyComplete={refreshTopics}
          onModelSettings={() => openSettings("model")}
          section={researchSection}
          onSectionChange={setResearchSection}
          onBackToTopics={() => setPage("topics")}
          onChooseLibraryPapers={openLibrary}
          capabilities={researchCapabilities}
        />
      ) : null}
      </div>
      </div>
      {settingsOpen && <div className="settings-layer">
      <SettingsPanel
        open={settingsOpen}
        avatar={avatar} onAvatarChange={async (index) => {
          const saved = await saveAvatar(index);
          setAvatar(saved.avatar);
        }}
        initialPane={settingsPane}
        themePreference={themePreference}
        accentPreference={accentPreference}
        onThemeChange={setThemePreference}
        onAccentChange={(preference) => {
          setAccentPreference(preference);
          applyAccentPreference(preference);
        }}
        onClose={closeSettings}
        onSaved={() => void reconnectAfterSettingsSave()}
      />
      </div>}
      </div>
    </div>
  );
}
