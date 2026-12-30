import { jsonRequest } from "../http";

/* Research front-end API client.
   Talks to /api/v1/research. Types mirror the backend Pydantic models. */

export type JobState =
  | "QUEUED"
  | "RUNNING"
  | "COMPLETED"
  | "PARTIAL"
  | "WAITING_INPUT"
  | "FAILED"
  | "CANCELLED"
  | "BUDGET_EXHAUSTED"
  | "INTERRUPTED";

export type JobKind = "DIALOG" | "IMPORT" | "INGEST" | "QA" | "COMPARE" | "PLAN" | "RESEARCH" | "CHECK_REPORT";

export type DocumentStatus =
  | "UPLOADED"
  | "PARSING"
  | "INDEXING"
  | "READY"
  | "NEEDS_VISION"
  | "FAILED"
  | "ARCHIVED";

export type RetrievalStatus =
  | "EVIDENCE_FOUND"
  | "NO_HITS"
  | "INDEX_NOT_READY"
  | "PROVIDER_FAILED";

export type ClaimKind = "PAPER_FACT" | "AUTHOR_LIMITATION" | "SYSTEM_INFERENCE";

export type ComparisonField =
  | "RESEARCH_QUESTION"
  | "METHOD"
  | "DATASET"
  | "EXPERIMENT_SETUP"
  | "RESULT"
  | "AUTHOR_LIMITATION";

export type CellStatus =
  | "SUPPORTED"
  | "NOT_REPORTED"
  | "INSUFFICIENT_EVIDENCE"
  | "NOT_COMPARABLE";

export type PlanTaskState = "PENDING" | "RUNNING" | "ANSWERED" | "PARTIAL" | "BLOCKED";

export interface ResearchCapabilities {
  text_rag_available: boolean;
  embedding_configured: boolean;
  chat_configured: boolean;
  fts5_available: boolean;
  vision_available: boolean;
  unavailable_reasons: string[];
}

export interface ResearchPaper {
  id: string;
  candidate: {
    id: string;
    title: string;
    authors: string[];
    year: number | null;
    venue: string | null;
    doi: string | null;
    abstract: string | null;
    source_url: string;
  };
  aliases: string[];
  created_at: string;
}

export interface DocumentRead {
  id: string;
  paper_id: string;
  version_hash: string;
  original_name: string;
  page_count: number | null;
  status: DocumentStatus;
  active_index_id: string | null;
  error_code: string | null;
}

export interface PageText {
  page: number;
  raw_text: string;
  normalized_text: string;
  parse_quality: "TEXT" | "EMPTY" | "LOW_TEXT" | "ERROR";
}

export interface DocumentScope {
  document_id: string;
  index_id: string;
}

export interface Citation {
  id: string;
  paper_id: string;
  document_id: string;
  index_id: string;
  source_kind: "TEXT_CHUNK" | "PAGE_IMAGE";
  page: number;
  chunk_id: string | null;
  quoted_span: string | null;
  span_start: number | null;
  span_end: number | null;
  figure_label: string | null;
}

export interface Claim {
  id: string;
  text: string;
  citation_ids: string[];
  kind: ClaimKind;
}

export interface EvidenceAnswer {
  id: string;
  status: "ANSWERED" | "PARTIAL" | "INSUFFICIENT_EVIDENCE";
  claims: Claim[];
  citations: Citation[];
  missing_evidence: string[];
  basis: "FULL_TEXT" | "PAGE_IMAGE" | "MIXED";
}

export interface MessageRead {
  id: string;
  conversation_id: string;
  role: "user" | "assistant";
  question: string | null;
  answer: EvidenceAnswer | null;
  created_at: string;
}

export interface ConversationRead {
  id: string;
  topic_id: string | null;
  scope: DocumentScope[];
  created_at: string;
}

export interface BudgetUsage {
  actions: number;
  model_calls: number;
  http_requests: number;
  input_tokens: number;
  output_tokens: number;
  elapsed_ms: number;
  corrections: number;
  token_usage_estimated: boolean;
  api_calls: number;
}

export interface ResearchJobRead {
  id: string;
  kind: JobKind;
  state: JobState;
  result_id: string | null;
  error_code: string | null;
  stop_reason: string | null;
  usage: BudgetUsage;
  created_at: string;
  updated_at: string;
}

export interface ResearchEvent {
  job_id: string;
  seq: number;
  kind:
    | "STARTED"
    | "PLAN_UPDATED"
    | "TOOL_STARTED"
    | "TOOL_COMPLETED"
    | "TOOL_FAILED"
    | "EVIDENCE_ADDED"
    | "GAP_FOUND"
    | "FINISHED";
  payload: Record<string, unknown>;
  created_at: string;
}

export interface AnswerRequirement {
  id: string;
  description: string;
  paper_ids: string[];
  search_query: string;
}

export interface PlanTask {
  id: string;
  question: string;
  purpose: string;
  report_section?: string | null;
  retrieval_hint?: string;
  answer_requirements?: AnswerRequirement[];
  answer_constraints?: string[];
  required_fields?: ComparisonField[];
  required_facts?: Array<"SAMPLE_COUNT">;
  selected: boolean;
  state: PlanTaskState;
}

export interface ResearchPlan {
  tasks: PlanTask[];
  revision: number;
}

export interface TopicRead {
  dialog_versions?: number;
  dialog_title?: string | null;
  id: string;
  title: string;
  goal: string;
  paper_ids: string[];
  scope: DocumentScope[];
  plan: ResearchPlan | null;
  plan_revision: number;
  latest_job_state: JobState | null;
  report_id: string | null;
  created_at: string;
  updated_at: string;
}

export interface ComparisonCell {
  field: ComparisonField;
  paper_id: string;
  value: string | null;
  status: CellStatus;
  claims: Claim[];
  citations: Citation[];
}

export interface ExperimentSetting {
  dataset: string | null;
  split: string | null;
  metric: string | null;
  unit: string | null;
  baseline: string | null;
  model: string | null;
  hardware: string | null;
  training_budget: string | null;
}

export interface ComparisonRead {
  id: string;
  topic_id: string | null;
  scope: DocumentScope[];
  cells: ComparisonCell[];
  relationship_claims?: Claim[];
  relationship_citations?: Citation[];
  comparability_notes: string[];
  missing_evidence: string[];
  experiment_settings: Record<string, ExperimentSetting>;
  created_at: string;
}

export interface NoteRead {
  id: string;
  topic_id: string;
  text: string;
  citations: Citation[];
  origin: "USER" | "AGENT";
  created_at: string;
  updated_at: string;
}

export interface ReportRead {
  id: string;
  topic_id: string;
  job_id: string | null;
  scope: DocumentScope[];
  claims: Claim[];
  citations: Citation[];
  sections?: { title: string; claim_ids: string[] }[];
  paper_coverage?: { paper_id: string; title: string; full_text_ready: boolean; citation_count: number }[];
  missing_evidence: string[];
  markdown: string;
  created_at: string;
}

export interface ResearchRunRead {
  job_id: string;
  topic_id: string | null;
  state: JobState;
  plan: ResearchPlan;
  answer_ids: string[];
  comparison_ids: string[];
  report_id: string | null;
  missing_evidence: string[];
  stop_reason: string | null;
  usage: BudgetUsage;
}

const BASE = "/api/v1/research";

export class ResearchApiError extends Error {
  readonly code: string;
  readonly status: number;

  constructor(status: number, code: string, message: string) {
    super(message || code);
    this.status = status;
    this.code = code;
  }
}

async function responseFor(path: string, init?: RequestInit): Promise<Response> {
  const response = await fetch(`${BASE}${path}`, init);
  if (!response.ok) {
    let code = `HTTP_${response.status}`;
    let message = response.statusText;
    try {
      const body = await response.json();
      if (body?.detail) {
        if (typeof body.detail === "string") {
          code = body.detail;
        } else {
          code = body.detail.code ?? code;
          message = body.detail.message ?? message;
        }
      }
    } catch {
      // A non-JSON error body keeps the HTTP-derived code.
    }
    throw new ResearchApiError(response.status, code, message);
  }
  return response;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await responseFor(path, init);
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export interface StudySource {
  paper_id: string;
  document_id: string | null;
  page: number | null;
  start: number;
  end: number;
  quote: string;
}

export interface StudyParagraph {
  heading: string;
  text: string;
  inference: boolean;
  citations: StudySource[];
}

export interface StudyResult {
  format: "answer" | "review" | "comparison" | "proposal";
  title: string;
  paragraphs: StudyParagraph[];
  gaps: string[];
  paper_numbers?: Record<string, number>;
  matrix?: { columns: string[]; paper_ids: string[] } | null;
  evidence_start?: number | null;
}

export interface StudyRequest {
  question: string;
  allow_abstracts?: boolean;
  stage?: number;
  parent_id?: string | null;
  paragraph?: number | null;
  anchor?: StudySource | null;
  ranks?: number[];
}

export interface StudyTurn extends StudyRequest {
  processed?: number;
  sequence?: ("matrix" | "review" | "proposal")[];
  job: ResearchJobRead;
  events: ResearchEvent[];
  result: StudyResult | null;
}

export const studyHistory = (topicId: string, signal?: AbortSignal) =>
  request<StudyTurn[]>(`/topics/${topicId}/dialog`, {signal});

export const askStudy = (topicId: string, body: StudyRequest) =>
  request<ResearchJobRead>(`/topics/${topicId}/dialog`, jsonRequest("POST", body));

export const resumeStudy = (topicId:string, jobId:string) =>
  request<ResearchJobRead>(`/topics/${topicId}/dialog/${jobId}/resume`, {method:"POST"});

export const studyExportUrl = (jobId: string, format: "md" | "pdf" | "tex" | "bib" | "csv" | "matrix" | "zip") =>
  `${BASE}/jobs/${jobId}/export?format=${format}`;

export interface ManuscriptComment {
  start: number;
  quote: string;
  text: string;
  resolved: boolean;
}
export interface Manuscript {
  revision: number;
  tex: string;
  comments: ManuscriptComment[];
  updated_at?: string | null;
}
function manuscriptPath(topicId: string, jobId?: string, revision?: number) {
  const search = new URLSearchParams();
  if (jobId) search.set("job_id",jobId);
  if (revision != null) search.set("revision",String(revision));
  return `/topics/${topicId}/manuscript` + (search.size ? "?" + search : "");
}
export const loadManuscript = (topicId: string, jobId?: string, revision?: number, signal?: AbortSignal) =>
  request<Manuscript>(manuscriptPath(topicId,jobId,revision),{signal});
export const saveManuscript = (topicId: string, jobId: string | undefined, draft: Manuscript) =>
  request<Manuscript>(manuscriptPath(topicId,jobId),jsonRequest("PUT",draft));
export const previewManuscript = async (tex: string, signal: AbortSignal) =>
  (await responseFor("/manuscripts/preview",jsonRequest("POST",{tex},signal))).blob();
export const suggestEdit = (topicId:string, quote:string, instruction:string, signal:AbortSignal) =>
  request<{text:string}>(`/topics/${topicId}/manuscript/suggestion`,jsonRequest("POST",{quote,instruction},signal));

export const importOpenPaper = (paperId: string) =>
  request<{job: ResearchJobRead}>(`/papers/${paperId}/document-imports`, jsonRequest("POST", {}));

export const getCapabilities = (signal?: AbortSignal) =>
  request<ResearchCapabilities>("/capabilities", { signal });

export const registerResearchPaper = (paperId: string, searchId?: string) =>
  request<ResearchPaper>("/papers", jsonRequest("POST", { paper_id: paperId, search_id: searchId ?? null }));

export const listPaperDocuments = (paperId: string) =>
  request<DocumentRead[]>(`/papers/${paperId}/documents`);

export async function uploadPaperDocument(
  paperId: string,
  file: File,
  signal?: AbortSignal
): Promise<{ document: DocumentRead; job: ResearchJobRead | null }> {
  const form = new FormData();
  form.append("file", file);
  return request(`/papers/${paperId}/documents`, { method: "POST", body: form, signal });
}

export const getDocument = (documentId: string, signal?: AbortSignal) =>
  request<DocumentRead>(`/documents/${documentId}`, { signal });

export const getDocumentPage = (documentId: string, page: number, signal?: AbortSignal) =>
  request<PageText>(`/documents/${documentId}/pages/${page}`, { signal });

export const documentFileUrl = (documentId: string) => `${BASE}/documents/${documentId}/file`;

export const createConversation = (scope: DocumentScope[], topicId?: string) =>
  request<ConversationRead>("/conversations", jsonRequest("POST", { scope, topic_id: topicId ?? null }));

export const getMessages = (conversationId: string, signal?: AbortSignal) =>
  request<MessageRead[]>(`/conversations/${conversationId}/messages`, { signal });

export const askQuestion = (conversationId: string, question: string) =>
  request<{ job: ResearchJobRead }>(
    `/conversations/${conversationId}/questions`,
    jsonRequest("POST", { question })
  );

export const createComparison = (
  scope: DocumentScope[],
  topicId?: string,
  fields?: ComparisonField[]
) =>
  request<{ job: ResearchJobRead }>(
    "/comparisons",
    jsonRequest("POST", { scope, fields: fields ?? [], topic_id: topicId ?? null })
  );

export const getTopicComparison = (topicId: string, signal?: AbortSignal) =>
  request<ComparisonRead | null>(`/topics/${topicId}/comparison`, { signal });

export const getComparison = (comparisonId: string, signal?: AbortSignal) =>
  request<ComparisonRead>(`/comparisons/${comparisonId}`, { signal });

export const createTopic = (input: {
  title: string;
  goal: string;
  paper_ids: string[];
  scope: DocumentScope[];
}) =>
  request<TopicRead>("/topics", jsonRequest("POST", input));

export const addTopicPapers = (topicId: string, paperIds: string[], scope: DocumentScope[]) =>
  request<TopicRead>(`/topics/${topicId}/papers`, jsonRequest("POST", { paper_ids: paperIds, scope }));

export async function addLibraryPapersToTopic(topicId: string, libraryPaperIds: string[]) {
  const registered = await Promise.all(libraryPaperIds.map((id) => registerResearchPaper(id)));
  const paperIds = [...new Set(registered.map((paper) => paper.id))];
  const documents = await Promise.all(paperIds.map(listPaperDocuments));
  const scope = documents.flatMap((items) => {
    const ready = items.find((item) => item.status === "READY" && item.active_index_id);
    return ready?.active_index_id ? [{ document_id: ready.id, index_id: ready.active_index_id }] : [];
  });
  return addTopicPapers(topicId, paperIds, scope);
}

export const listTopics = (signal?: AbortSignal) => request<TopicRead[]>("/topics", { signal });

export const getTopic = (topicId: string, signal?: AbortSignal) =>
  request<TopicRead>(`/topics/${topicId}`, { signal });

/** The most recent RESEARCH job for a topic, or null when none exists. */
export const getTopicRun = (topicId: string, signal?: AbortSignal) =>
  request<ResearchJobRead | null>(`/topics/${topicId}/run`, { signal });

export const generatePlan = (topicId: string, revision?: number, goal?: string) =>
  request<{ job: ResearchJobRead }>(`/topics/${topicId}/plans`, jsonRequest("POST", { revision, goal }));

export const updatePlan = (
  topicId: string,
  revision: number,
  tasks: Array<Partial<PlanTask>>,
  goal?: string
) =>
  request<TopicRead>(`/topics/${topicId}/plan`, jsonRequest("PUT", { revision, tasks, goal }));

export const startResearchRun = (topicId: string, planRevision: number) =>
  request<{ job: ResearchJobRead }>(
    `/topics/${topicId}/runs`,
    jsonRequest("POST", { plan_revision: planRevision })
  );

export const getResearchJob = (jobId: string, signal?: AbortSignal) =>
  request<ResearchJobRead>(`/jobs/${jobId}`, { signal });

export const getResearchResult = <T>(jobId: string, signal?: AbortSignal) =>
  request<{ kind: JobKind; result: T }>(`/jobs/${jobId}/result`, { signal });

export const getResearchEvents = (jobId: string, afterSeq = -1, signal?: AbortSignal) =>
  request<ResearchEvent[]>(`/jobs/${jobId}/events?after_seq=${afterSeq}`, { signal });

export const cancelResearchJob = (jobId: string) =>
  request<ResearchJobRead>(`/jobs/${jobId}/cancel`, { method: "POST" });

export const listNotes = (topicId: string, signal?: AbortSignal) =>
  request<NoteRead[]>(`/topics/${topicId}/notes`, { signal });

export const createNote = (topicId: string, text: string) =>
  request<NoteRead>(`/topics/${topicId}/notes`, jsonRequest("POST", { text, citations: [], origin: "USER" }));

export const getReport = (reportId: string, signal?: AbortSignal) =>
  request<ReportRead>(`/reports/${reportId}`, { signal });

export const reportExportUrl = (reportId: string) => `${BASE}/reports/${reportId}/export?format=markdown`;

const TERMINAL_STATES: JobState[] = [
  "COMPLETED",
  "PARTIAL",
  "WAITING_INPUT",
  "FAILED",
  "CANCELLED",
  "BUDGET_EXHAUSTED",
  "INTERRUPTED"
];

export function isTerminal(state: JobState): boolean {
  return TERMINAL_STATES.includes(state);
}

/**
 * Poll one job until it reaches a terminal state.
 *
 * Aborting the signal only stops this polling loop — it never cancels the
 * backend job. Cancelling is an explicit, separate action.
 */
export async function pollResearchJob(
  jobId: string,
  onJob: (job: ResearchJobRead) => void,
  onEvents: (events: ResearchEvent[]) => void,
  signal?: AbortSignal
): Promise<ResearchJobRead | null> {
  let lastSeq = -1;
  for (;;) {
    if (signal?.aborted) return null;
    try {
      const [job, events] = await Promise.all([
        getResearchJob(jobId, signal),
        getResearchEvents(jobId, lastSeq, signal)
      ]);
      onJob(job);
      const fresh = events.filter((event) => event.seq > lastSeq);
      if (fresh.length) {
        lastSeq = fresh[fresh.length - 1].seq;
        onEvents(fresh);
      }
      if (events.length === 100) continue;
      if (isTerminal(job.state)) return job;
    } catch (error) {
      if (signal?.aborted) return null;
      throw error;
    }
    await new Promise((resolve) => setTimeout(resolve, 1000));
  }
}

export const DOCUMENT_STATUS_LABEL: Record<DocumentStatus, string> = {
  UPLOADED: "已上传",
  PARSING: "解析中",
  INDEXING: "索引中",
  READY: "全文就绪",
  NEEDS_VISION: "需要 OCR",
  FAILED: "处理失败",
  ARCHIVED: "已归档"
};

export const JOB_STATE_LABEL: Record<JobState, string> = {
  QUEUED: "排队中",
  RUNNING: "执行中",
  COMPLETED: "已完成",
  PARTIAL: "部分完成",
  WAITING_INPUT: "等待材料",
  FAILED: "失败",
  CANCELLED: "已取消",
  BUDGET_EXHAUSTED: "预算耗尽",
  INTERRUPTED: "已中断"
};

export const PLAN_TASK_STATE_LABEL: Record<PlanTaskState, string> = {
  PENDING: "待开始",
  RUNNING: "进行中",
  ANSWERED: "已完成",
  PARTIAL: "部分回答",
  BLOCKED: "受阻"
};
