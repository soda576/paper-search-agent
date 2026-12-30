import { jsonRequest } from "./http";

export type SearchMode = "FAST" | "DEEP";
export type SearchStatus = "COMPLETED" | "FAILED";
export type DesktopSearchMode = "balanced" | "deep" | "local";

export interface SystemCapabilities {
  providers: string[];
  deep_search_available: boolean;
  model_selector_available: boolean;
  supervisor_available: boolean;
  local_search_available?: boolean;
  default_mode: SearchMode;
  default_top_k: number;
  max_top_k: number;
}

export interface GeneratedQuery {
  query_id: string;
  text: string;
  language: string;
  purpose: string;
}

export interface ParsedSearchIntent {
  original_query: string;
  semantic_query: string | null;
  topics: string[];
  methods: string[];
  datasets: string[];
  modalities: string[];
  authors: string[];
  venues: string[];
  year_from: number | null;
  year_to: number | null;
  publication_types: string[];
  exclusions: string[];
  generated_queries: GeneratedQuery[];
  warnings: Array<{ code: string; detail: string; original_text: string }>;
  analysis_trace: { total_tokens: number; elapsed_ms: number } | null;
}

export interface ProviderSummary {
  status: "completed" | "failed";
  count?: number;
  code?: string;
  detail?: string;
}

export interface SearchMetrics {
  mode: SearchMode;
  api_calls: number;
  model_tokens: number;
  retrieval_elapsed_ms: number;
  total_elapsed_ms: number;
  result_count: number;
  source_count: number;
  partial_failure_count: number;
}

export interface SearchRead {
  requested_count?: number | null;
  id: string;
  query: string;
  top_k: number;
  status: SearchStatus;
  provider_summary: Record<string, ProviderSummary>;
  intent: ParsedSearchIntent | null;
  error: { code?: string; providers?: Record<string, unknown> } | null;
  execution_trace: Record<string, unknown> | null;
  metrics: SearchMetrics | null;
  created_at: string;
}

export interface SearchHistoryItem {
  title?: string | null;
  id: string;
  query: string;
  status: SearchStatus;
  result_count: number;
  created_at: string;
}

export interface PaperCandidate {
  id: string;
  doi: string | null;
  title: string;
  authors: string[];
  year: number | null;
  venue: string | null;
  abstract: string | null;
  source_url: string;
  arxiv_id: string | null;
  pmid: string | null;
  openalex_id: string | null;
  landing_url: string | null;
  citation_count: number | null;
  evidence_level: "METADATA" | "ABSTRACT";
  provenance: Array<{ provider: string; provider_work_id: string; source_url: string }>;
  ranking_score: number | null;
  recommendation_note?: string | null;
  criterion_judgements?: Array<{criterion_id: string; value: string; verdict: "SUPPORT" | "PARTIAL_SUPPORT" | "UNKNOWN" | "CONTRADICT"}>;
  ranking_components?: { retrieval: number; verification: number } | null;
  relevance_band: string | null;
  match_reasons: string[];
}

export interface SearchResults {
  search_id: string;
  items: PaperCandidate[];
  additional_items: PaperCandidate[];
}

export type JobStatus = "queued" | "running" | "completed" | "failed";
export interface SearchStage {
  key: string;
  label: string;
  status: "waiting" | "running" | "completed" | "failed";
  summary: string;
  elapsed_ms: number | null;
}
export interface SearchJob {
  id: string;
  status: JobStatus;
  current_stage: string | null;
  stages: SearchStage[];
  preview_papers?: PaperCandidate[];
  cached?: boolean;
  search_id: string | null;
  error_code: string | null;
  created_at: string;
  updated_at: string;
}

export interface PaperSummary {
  paper_id: string;
  summary: string | null;
  basis: "ABSTRACT";
  status: "COMPLETED" | "ABSTRACT_UNAVAILABLE" | "FAILED";
  cached: boolean;
  error_code: string | null;
}
export interface SummaryBatch {
  search_id: string;
  items: PaperSummary[];
  prompt_tokens: number;
  completion_tokens: number;
  provider_calls: number;
}

export interface LibraryFolder {
  id: number;
  name: string;
  is_default: boolean;
  paper_count: number;
}
export interface LibraryPaper {
  paper: PaperCandidate;
  folder_id: number;
  summary: string | null;
  summary_basis: string | null;
  added_at: string;
}

export interface ModelProvider {
  id: string;
  label: string;
  description: string;
  base_url: string;
  models: string[];
  requires_api_key: boolean;
  local: boolean;
  glyph: string;
  color: string;
}

export interface RuntimeConfigStatus {
  avatar?: number;
  model_provider_configured: boolean;
  openalex_configured: boolean;
  semantic_scholar_configured: boolean;
  ncbi_configured: boolean;
  ncbi_email_configured: boolean;
  serper_configured: boolean;
  restart_required: boolean;
  selector_provider: string | null;
  selector_base_url: string | null;
  selector_model: string | null;
  /** Embedding service. Never includes the API key. */
  research_embedding_base_url: string | null;
  research_embedding_model: string | null;
  research_embedding_dimension: number;
  research_embedding_configured: boolean;
  providers: ModelProvider[];
}

export interface RuntimeConfigUpdate {
  selector_provider?: string;
  selector_base_url?: string;
  selector_api_key?: string;
  selector_model?: string;
  openalex_api_key?: string;
  semantic_scholar_api_key?: string;
  ncbi_api_key?: string;
  ncbi_email?: string;
  serper_api_key?: string;
  // All optional: an older settings request must not clear stored values.
  research_embedding_base_url?: string;
  research_embedding_api_key?: string;
  research_embedding_model?: string;
  research_embedding_dimension?: number;
}

export interface ConnectionTestRequest {
  base_url?: string;
  api_key?: string;
  model?: string;
}

export interface ConnectionTestResult {
  ok: boolean;
  latency_ms: number | null;
  model: string | null;
  returned_model?: string | null;
  error_code: string | null;
  detail: string | null;
}

export class ApiError extends Error {
  constructor(message: string, readonly status: number, readonly code?: string) {
    super(message);
  }
}

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "";

async function readJson<T>(response: Response): Promise<T> {
  if (response.ok) return (await response.json()) as T;
  let code: string | undefined;
  try {
    const payload = (await response.json()) as { detail?: string | { code?: string } };
    if (Array.isArray(payload.detail) && payload.detail.some((issue) => String(issue?.msg).includes("检索篇数须在"))) {
      code = "INVALID_PAPER_COUNT";
    } else code = typeof payload.detail === "object" ? payload.detail.code : undefined;
  } catch {
    // The HTTP status remains the fallback.
  }
  throw new ApiError(code ?? `HTTP_${response.status}`, response.status, code);
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, init);
  return readJson<T>(response);
}

export function getCapabilities(signal?: AbortSignal): Promise<SystemCapabilities> {
  return request("/api/v1/capabilities", { signal });
}

export function saveAvatar(avatar: number): Promise<{ avatar: number }> {
  return request("/api/v1/settings/avatar", jsonRequest("PUT", { avatar }));
}

export function getRuntimeSettings(signal?: AbortSignal): Promise<RuntimeConfigStatus> {
  return request("/api/v1/settings", { signal });
}

export function updateRuntimeSettings(
  settings: RuntimeConfigUpdate,
  signal?: AbortSignal
): Promise<RuntimeConfigStatus> {
  return request("/api/v1/settings", jsonRequest("PUT", settings, signal));
}

export function testModelConnection(
  payload: ConnectionTestRequest,
  signal?: AbortSignal
): Promise<ConnectionTestResult> {
  return request("/api/v1/settings/test-connection", jsonRequest("POST", payload, signal));
}

export function createSearchJob(query: string, signal?: AbortSignal, mode: DesktopSearchMode = "balanced", refresh = false, flashAssist?: boolean): Promise<SearchJob> {
  return request(
    "/api/v1/search-jobs",
    jsonRequest("POST", { query, top_k: 20, desktop_mode: mode, flash_assist: flashAssist, ...(refresh ? { refresh } : {}) }, signal)
  );
}

export function getSearchJob(jobId: string, signal?: AbortSignal): Promise<SearchJob> {
  return request(`/api/v1/search-jobs/${jobId}`, { signal });
}

export function getSearch(searchId: string, signal?: AbortSignal): Promise<SearchRead> {
  return request(`/api/v1/searches/${searchId}`, { signal });
}

export function getSearchHistory(limit = 8, signal?: AbortSignal): Promise<SearchHistoryItem[]> {
  return request(`/api/v1/searches?limit=${limit}`, { signal });
}

export async function editSearchHistory(id: string, title: string | null): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/api/v1/searches/${id}/history`,
    title === null ? { method: "DELETE" } : jsonRequest("PATCH", { title }));
  if (!response.ok) await readJson(response);
}

export function getSearchResults(searchId: string, signal?: AbortSignal): Promise<SearchResults> {
  return request(`/api/v1/searches/${searchId}/results`, { signal });
}

export async function runSearch(
  query: string,
  onProgress?: (job: SearchJob) => void,
  signal?: AbortSignal,
  mode: DesktopSearchMode = "balanced",
  refresh = false,
  flashAssist?: boolean
): Promise<{ search: SearchRead; papers: PaperCandidate[]; additionalPapers: PaperCandidate[] }> {
  let job = await createSearchJob(query, signal, mode, refresh, flashAssist);
  onProgress?.(job);
  while (job.status === "queued" || job.status === "running") {
    await new Promise<void>((resolve, reject) => {
      if (signal?.aborted) { reject(new DOMException("Aborted", "AbortError")); return; }
      const abort = () => {
        globalThis.clearTimeout(timer);
        reject(new DOMException("Aborted", "AbortError"));
      };
      const timer = globalThis.setTimeout(() => {
        signal?.removeEventListener("abort", abort);
        resolve();
      }, 100);
      signal?.addEventListener("abort", abort, { once: true });
    });
    job = await getSearchJob(job.id, signal);
    onProgress?.(job);
  }
  if (job.status === "failed" || !job.search_id) {
    throw new ApiError(job.error_code ?? "SEARCH_JOB_FAILED", 500, job.error_code ?? undefined);
  }
  const [search, results] = await Promise.all([
    getSearch(job.search_id, signal),
    getSearchResults(job.search_id, signal)
  ]);
  return { search, papers: results.items, additionalPapers: results.additional_items };
}

export function summarizePapers(
  searchId: string,
  paperIds: string[],
  signal?: AbortSignal
): Promise<SummaryBatch> {
  return request(
    `/api/v1/searches/${searchId}/summaries`,
    jsonRequest("POST", { paper_ids: paperIds }, signal)
  );
}

export async function translatePaperAbstract(paperId: string, searchId?: string): Promise<string> {
  const scope = searchId ? `searches/${searchId}` : "library";
  const result = await request<{ translation: string }>(
    `/api/v1/${scope}/papers/${paperId}/abstract-translation`,
    { method: "POST" }
  );
  return result.translation;
}

export function getCachedSummaries(
  searchId: string,
  paperIds: string[],
  signal?: AbortSignal
): Promise<SummaryBatch> {
  const parameters = new URLSearchParams();
  for (const paperId of paperIds) parameters.append("paper_id", paperId);
  return request(`/api/v1/searches/${searchId}/summaries?${parameters}`, signal ? { signal } : undefined);
}

export function getFolders(signal?: AbortSignal): Promise<LibraryFolder[]> {
  return request("/api/v1/library/folders", { signal });
}
export function createFolder(name: string): Promise<LibraryFolder> {
  return request("/api/v1/library/folders", jsonRequest("POST", { name }));
}
export function renameFolder(id: number, name: string): Promise<LibraryFolder> {
  return request(`/api/v1/library/folders/${id}`, jsonRequest("PATCH", { name }));
}
export async function deleteFolder(id: number): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/api/v1/library/folders/${id}`, {
    method: "DELETE"
  });
  if (!response.ok) await readJson(response);
}
export function getLibraryPapers(folderId?: number, query = ""): Promise<LibraryPaper[]> {
  const parameters = new URLSearchParams();
  if (folderId !== undefined) parameters.set("folder_id", String(folderId));
  if (query.trim()) parameters.set("query", query.trim());
  const suffix = parameters.size ? `?${parameters}` : "";
  return request(`/api/v1/library/papers${suffix}`);
}
export function addLibraryPaper(
  searchId: string,
  paperId: string,
  destination?: number | string
): Promise<LibraryPaper> {
  return request(
    "/api/v1/library/papers",
    jsonRequest("POST", { search_id: searchId, paper_id: paperId, ...(typeof destination === "string"
      ? { new_folder_name: destination } : { folder_id: destination }) })
  );
}
export function moveLibraryPaper(paperId: string, folderId: number): Promise<LibraryPaper> {
  return request(`/api/v1/library/papers/${paperId}`, jsonRequest("PATCH", { folder_id: folderId }));
}
export async function removeLibraryPaper(paperId: string): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/api/v1/library/papers/${paperId}`, {
    method: "DELETE"
  });
  if (!response.ok) await readJson(response);
}
