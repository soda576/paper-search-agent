import { useCallback, useEffect, useRef, useState } from "react";

import {
  askQuestion,
  createConversation,
  DOCUMENT_STATUS_LABEL,
  documentFileUrl,
  getMessages,
  importOpenPaper,
  isTerminal,
  listPaperDocuments,
  pollResearchJob,
  ResearchApiError,
  uploadPaperDocument,
  type Citation,
  type DocumentRead,
  type DocumentScope,
  type MessageRead,
  type ResearchPaper
} from "./api";
import { CitationCard, EvidenceList } from "./EvidenceList";

type FullTextState = "NEED_IMPORT" | "BUSY" | DocumentRead["status"];

/** 05 Paper reader: grounded Q&A beside the original PDF. */
export function PaperReaderPage({
  paper,
  papers,
  onSelectPaper,
  onAddTopicPaper,
  onDocumentsChange,
  initialCitation,
  capabilities
}: {
  paper: ResearchPaper | null;
  papers: ResearchPaper[];
  onSelectPaper: (paperId: string) => void;
  onAddTopicPaper?: () => void;
  onDocumentsChange?: () => Promise<void>;
  initialCitation?: Citation | null;
  capabilities: { text_rag_available: boolean; unavailable_reasons: string[] } | null;
}) {
  const [documents, setDocuments] = useState<DocumentRead[]>([]);
  const [fullTextState, setFullTextState] = useState<FullTextState>("NEED_IMPORT");
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState("");
  const [page, setPage] = useState(1);
  const [scope, setScope] = useState<DocumentScope[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<MessageRead[]>([]);
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [answerError, setAnswerError] = useState("");
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const [notice, setNotice] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);
  const pollAbort = useRef<AbortController | null>(null);

  const readyDocument = documents.find((item) => item.status === "READY" &&
    (!activeCitation || item.id === activeCitation.document_id)) ?? null;
  const pageCount = readyDocument?.page_count ?? 0;

  const refreshDocuments = useCallback(async (paperId: string) => {
    try {
      const list = await listPaperDocuments(paperId);
      setDocuments(list);
      const ready = list.find((item) => item.status === "READY");
      setScope(ready?.active_index_id ? [{ document_id: ready.id, index_id: ready.active_index_id }] : []);
      if (!list.length) setFullTextState("NEED_IMPORT");
      else if (ready) setFullTextState("READY");
      else setFullTextState(list[0].status);
    } catch {
      setDocuments([]);
      setFullTextState("NEED_IMPORT");
    }
  }, []);

  useEffect(() => {
    pollAbort.current?.abort();
    setAsking(false);
    setUploading(false);
    setDocuments([]);
    setScope([]);
    setMessages([]);
    setConversationId(null);
    setActiveCitation(null);
    setPage(1);
    setUploadError("");
    setAnswerError("");
    setNotice("");
    if (paper) void refreshDocuments(paper.id);
  }, [paper?.id, refreshDocuments]);

  useEffect(() => {
    if (initialCitation && initialCitation.paper_id === paper?.id) {
      setActiveCitation(initialCitation);
      setPage(initialCitation.page);
    }
  }, [initialCitation, paper?.id]);

  // Leaving the page only stops the front-end polling loop. The backend job
  // keeps running unless the user explicitly cancels it.
  useEffect(() => () => pollAbort.current?.abort(), []);

  async function handleUpload(file?: File) {
    if (!paper) return;
    const controller = new AbortController();
    pollAbort.current = controller;
    setUploading(true);
    setUploadError("");
    try {
      const result = file ? await uploadPaperDocument(paper.id, file) : await importOpenPaper(paper.id);
      if (controller.signal.aborted) return;
      setFullTextState("BUSY");
      if ("document" in result) setDocuments([result.document]);
      if (result.job) {
        const done = await pollResearchJob(result.job.id, () => {}, () => {}, controller.signal);
        if (controller.signal.aborted) return;
        if (!file && done?.state !== "COMPLETED") setUploadError("未取得可核对的公开原文，可导入本地 PDF。");
      }
      await onDocumentsChange?.();
      if (!controller.signal.aborted) await refreshDocuments(paper.id);
    } catch (error) {
      if (controller.signal.aborted) return;
      setUploadError(
        error instanceof ResearchApiError
          ? `${error.message || "PDF 导入失败"}（${error.code}）`
          : "PDF 导入失败"
      );
      setFullTextState("NEED_IMPORT");
    } finally {
      if (!controller.signal.aborted) setUploading(false);
      if (fileInput.current) fileInput.current.value = "";
    }
  }

  async function ensureConversation(signal: AbortSignal): Promise<string | null> {
    if (conversationId) return conversationId;
    if (!scope.length) {
      setAnswerError("请先导入 PDF");
      return null;
    }
    try {
      const conversation = await createConversation(scope);
      if (signal.aborted) return null;
      setConversationId(conversation.id);
      return conversation.id;
    } catch (error) {
      if (!signal.aborted) setAnswerError(error instanceof ResearchApiError ? error.message : "无法创建会话");
      return null;
    }
  }

  async function submitQuestion(event: React.FormEvent) {
    event.preventDefault();
    const text = question.trim();
    if (!text || asking) return;
    setAsking(true);
    setAnswerError("");
    const controller = new AbortController();
    pollAbort.current = controller;
    let terminalError = false;
    try {
      const conversation = await ensureConversation(controller.signal);
      if (!conversation || controller.signal.aborted) return;
      const { job } = await askQuestion(conversation, text);
      if (controller.signal.aborted) return;
      setQuestion("");
      const finished = await pollResearchJob(
        job.id,
        () => undefined,
        () => undefined,
        controller.signal
      );
      if (!finished || controller.signal.aborted) return;
      if (finished.state === "FAILED" || finished.state === "CANCELLED") {
        terminalError = true;
        const reason = finished.error_code ?? finished.stop_reason ?? finished.state;
        setAnswerError(
          reason === "CHAT_MODEL_NOT_CONFIGURED"
            ? "未配置问答模型"
            : reason === "CITATION_VALIDATION_FAILED"
              ? "引用核对失败，请重试"
              : `问答未完成（${reason}）`
        );
      }
      // The backend already persisted the validated answer, so re-read the
      // thread instead of appending locally: a local copy would use a different
      // id than the stored message and render twice.
      const stored = await getMessages(conversation, controller.signal);
      if (!controller.signal.aborted && stored.length) setMessages(stored);
    } catch (error) {
      if (!controller.signal.aborted && !terminalError) {
        setAnswerError(error instanceof ResearchApiError ? error.message : "问答请求失败");
      }
    } finally {
      if (pollAbort.current === controller && !controller.signal.aborted) {
        setAsking(false);
        pollAbort.current = null;
      }
    }
  }

  // Read initial history once; terminal jobs refresh the persisted thread.
  useEffect(() => {
    if (!conversationId) return;
    const controller = new AbortController();
    getMessages(conversationId, controller.signal)
      .then((stored) => { if (!controller.signal.aborted) setMessages(stored); })
      .catch(() => undefined);
    return () => controller.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [conversationId]);

  function openCitation(citation: Citation) {
    setActiveCitation(citation);
    setPage(citation.page);
  }

  const answers = messages.filter((item) => item.answer);
  const latestAnswer = answers.length ? answers[answers.length - 1].answer! : null;

  if (!paper) {
    return <div className="empty-state">暂无论文</div>;
  }

  return (
    <div className="split reading-desk">
      <aside className="split-col pane-left">
        <h2 className="pane-title">选中论文（{papers.length}）</h2>
        <div className="paper-list">
          {papers.map((item) => (
            <button
              key={item.id}
              type="button"
              className="paper-item"
              aria-pressed={item.id === paper.id}
              onClick={() => onSelectPaper(item.id)}
            >
              <div>
                <span className="paper-item-title">{item.candidate.title}</span>
                <span className="paper-item-meta">
                  {item.candidate.venue ?? item.candidate.source_url}
                  {item.candidate.year ? ` · ${item.candidate.year}` : ""}
                </span>
              </div>
            </button>
          ))}
        </div>
        {onAddTopicPaper ? (
          <button className="btn ghost small" type="button" onClick={onAddTopicPaper}>
            加入研究专题
          </button>
        ) : null}
      </aside>

      <section className="split-main pane-main">
        <FullTextBanner
          state={fullTextState}
          uploading={uploading}
          error={uploadError}
          document={readyDocument}
          onPick={() => fileInput.current?.click()}
          onFetch={() => void handleUpload()}
        />
        <input
          ref={fileInput}
          type="file"
          accept="application/pdf,.pdf"
          className="sr-only"
          onChange={(event) => {
            const file = event.target.files?.[0];
            if (file) void handleUpload(file);
          }}
        />

        {fullTextState === "READY" && readyDocument ? (
          <>
            <div className="pdf-toolbar">
              <button
                className="btn ghost small"
                type="button"
                disabled={page <= 1}
                onClick={() => setPage((current) => Math.max(1, current - 1))}
              >
                上一页
              </button>
              <span className="page-now">
                第 {page} / {pageCount || "?"} 页
              </span>
              <button
                className="btn ghost small"
                type="button"
                disabled={!pageCount || page >= pageCount}
                onClick={() => setPage((current) => Math.min(pageCount, current + 1))}
              >
                下一页
              </button>
              {activeCitation ? (
                <span className="status ready">已定位到引用页 {activeCitation.page}</span>
              ) : null}
            </div>
            {/* Browser-native PDF rendering of the stored original file, with the
                physical page as the fragment so a citation jumps to that page. */}
            <iframe
              key={`${readyDocument.id}-${page}`}
              className="pdf-frame"
              title={`${paper.candidate.title} 原文第 ${page} 页`}
              src={`${documentFileUrl(readyDocument.id)}#page=${page}&view=FitH&navpanes=0`}
            />
          </>
        ) : fullTextState === "NEEDS_VISION" ? (
          <div className="notice">
            <strong>请导入带文字层的 PDF</strong>
          </div>
        ) : fullTextState === "FAILED" ? (
          <div className="notice error">全文处理失败，请重新导入</div>
        ) : null}
      </section>

      <aside className="split-side pane-side">
        <h2 className="pane-title"><i className="agent-owl" aria-hidden="true"/>精读问答</h2>
        {capabilities && !capabilities.text_rag_available ? (
          <div className="notice" role="status">
            <strong>问答当前不可用</strong>
            <ul style={{ margin: "6px 0 0", paddingLeft: "18px" }}>
              {capabilities.unavailable_reasons.map((reason) => (
                <li key={reason}>{reason}</li>
              ))}
            </ul>
          </div>
        ) : null}
        {notice ? <div className="notice info">{notice}</div> : null}

        <div className="qa-thread">
          {messages.map((message) =>
            message.role === "user" ? (
              <div key={message.id} className="qa-question">
                {message.question}
              </div>
            ) : message.answer ? (
              <EvidenceList
                key={message.id}
                answer={message.answer}
                onOpenCitation={openCitation}
                activeCitationId={activeCitation?.id ?? null}
              />
            ) : null
          )}
          {asking ? (
            <p className="qa-pending" role="status">
              正在检索全文并核对引用…
            </p>
          ) : null}
        </div>

        {activeCitation ? (
          <CitationCard citation={activeCitation} onOpen={() => openCitation(activeCitation)} />
        ) : null}

        <form className="qa-form" onSubmit={submitQuestion}>
          <label className="sr-only" htmlFor="qa-question">
            对这篇论文提问
          </label>
          <textarea
            id="qa-question"
            value={question}
            rows={3}
            placeholder="输入问题"
            onChange={(event) => setQuestion(event.target.value)}
            disabled={asking || !scope.length}
          />
          <div className="action-row">
            <button
              className="btn accent small"
              type="submit"
              disabled={asking || !question.trim() || !scope.length}
            >
              {asking ? "检索中…" : "提问"}
            </button>
            {!scope.length ? <span className="cell-muted">需要先导入 PDF</span> : null}
          </div>
          {answerError ? (
            <div className="notice error" role="alert">
              {answerError}
            </div>
          ) : null}
        </form>
        {latestAnswer ? null : null}
      </aside>
    </div>
  );
}

function FullTextBanner({
  state,
  uploading,
  error,
  document,
  onFetch,
  onPick
}: {
  state: FullTextState;
  uploading: boolean;
  error: string;
  document: DocumentRead | null;
  onFetch: () => void;
  onPick: () => void;
}) {
  const label =
    state === "READY"
      ? document
        ? `全文就绪 · ${document.page_count ?? "?"} 页`
        : "全文就绪"
      : state === "BUSY"
        ? "正在建立索引"
        : state === "UPLOADED"
          ? "已上传，等待解析"
          : state === "PARSING"
            ? "正在解析 PDF"
            : state === "INDEXING"
              ? "正在建立索引"
              : state === "NEEDS_VISION"
                ? "需要 OCR"
                : state === "FAILED"
                  ? "处理失败"
                  : "待导入";
  const tone =
    state === "READY"
      ? "ready"
      : state === "FAILED" || state === "NEEDS_VISION"
        ? "failed"
        : state === "NEED_IMPORT"
          ? "pending"
          : "busy";
  return (
    <div className="fulltext-banner">
      <span className={`status ${tone}`}>
        {state === "READY" || state === "NEEDS_VISION" || state === "FAILED"
          ? DOCUMENT_STATUS_LABEL[state]
          : label}
      </span>
      {state !== "READY" ? (
        <>
          <button className="btn ghost small" type="button" onClick={onFetch} disabled={uploading}>
            获取公开原文
          </button>
          <button className="btn ghost small" type="button" onClick={onPick} disabled={uploading}>
            {uploading ? "导入中…" : "导入 PDF"}
          </button>
        </>
      ) : null}
      {error ? (
        <span className="cell-muted" role="alert">
          {error}
        </span>
      ) : null}
    </div>
  );
}
