// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { DocumentRead, MessageRead, ResearchPaper } from "./api";
import { PaperReaderPage } from "./PaperReaderPage";

const api = vi.hoisted(() => ({
  askQuestion: vi.fn(), createConversation: vi.fn(), getMessages: vi.fn(),
  listPaperDocuments: vi.fn(), pollResearchJob: vi.fn(), importOpenPaper: vi.fn()
}));
vi.mock("./api", async (original) => ({ ...await original<typeof import("./api")>(), ...api }));
const paper: ResearchPaper = {
  id: "paper-a", candidate: { id: "paper-a", title: "Cedar", authors: [], year: null,
    venue: null, doi: null, abstract: null, source_url: "" }, aliases: [], created_at: ""
};
const document: DocumentRead = { id: "doc", paper_id: paper.id, version_hash: "v",
  original_name: "paper.pdf", page_count: 3, status: "READY", active_index_id: "idx", error_code: null };
const messages: MessageRead[] = [{ id: "persisted", conversation_id: "conversation", role: "assistant",
  question: null, created_at: "", answer: { id: "answer", status: "PARTIAL", basis: "FULL_TEXT",
    claims: [{ id: "claim", text: "持久化的安全结论", kind: "PAPER_FACT", citation_ids: ["citation"] }],
    citations: [{ id: "citation", paper_id: paper.id, document_id: "doc", index_id: "idx",
      source_kind: "TEXT_CHUNK", page: 1, chunk_id: "chunk", quoted_span: "Literal source evidence.",
      span_start: 0, span_end: 24, figure_label: null }], missing_evidence: [] } }];
function view(selected = paper) {
  return <PaperReaderPage paper={selected} papers={[paper]} onSelectPaper={vi.fn()}
    capabilities={{ text_rag_available: true, unavailable_reasons: [] }} />;
}
async function submit() {
  const input = screen.getByLabelText("对这篇论文提问");
  await waitFor(() => expect((input as HTMLTextAreaElement).disabled).toBe(false));
  fireEvent.change(input, { target: { value: "解释方法" } });
  fireEvent.click(screen.getByRole("button", { name: "提问" }));
}
beforeEach(() => {
  api.listPaperDocuments.mockResolvedValue([document]);
  api.createConversation.mockResolvedValue({ id: "conversation" });
  api.askQuestion.mockResolvedValue({ job: { id: "job" } });
  api.getMessages.mockResolvedValueOnce([]).mockResolvedValue(messages);
  api.pollResearchJob.mockResolvedValue({ state: "FAILED", error_code: "CITATION_VALIDATION_FAILED" });
});
afterEach(() => { cleanup(); vi.resetAllMocks(); });
it("allows the reader to fetch an open PDF without uploading a local file", async () => {
  api.listPaperDocuments.mockResolvedValueOnce([]);
  api.importOpenPaper.mockResolvedValue({job:{id:"open"}});
  api.pollResearchJob.mockResolvedValue({state:"COMPLETED"});
  render(view());
  fireEvent.click(await screen.findByRole("button", {name:"获取公开原文"}));
  await waitFor(() => expect(api.importOpenPaper).toHaveBeenCalledWith("paper-a"));
  await waitFor(() => expect(api.listPaperDocuments).toHaveBeenCalledTimes(2));
  expect(screen.queryByRole("button",{name:"获取公开原文"})).toBeNull();
});
it.each(["FAILED", "CANCELLED"])("loads persisted PARTIAL after %s and shows the terminal error", async (state) => {
  api.pollResearchJob.mockResolvedValue({ state, error_code: "CITATION_VALIDATION_FAILED" });
  render(view()); await submit();
  await screen.findByText("持久化的安全结论", { exact: false });
  expect(screen.getByRole("alert").textContent).toContain("引用核对失败");
  expect(api.askQuestion).toHaveBeenCalledTimes(1);
  expect(api.getMessages).toHaveBeenCalledTimes(2); // Initial history plus one terminal read.
});
it("does not invent an assistant answer when no persisted answer exists", async () => {
  api.getMessages.mockReset().mockResolvedValue([]);
  render(view()); await submit(); await screen.findByRole("alert");
  await waitFor(() => expect(api.getMessages).toHaveBeenCalledTimes(2));
  expect(screen.queryByText("持久化的安全结论", { exact: false })).toBeNull();
  expect(api.askQuestion).toHaveBeenCalledTimes(1);
});
it("discards a terminal message read completed after switching papers", async () => {
  let finish!: (value: MessageRead[]) => void;
  api.getMessages.mockReset().mockResolvedValueOnce([])
    .mockImplementationOnce(() => new Promise<MessageRead[]>((resolve) => { finish = resolve; }));
  const page = render(view()); await submit();
  await waitFor(() => expect(api.getMessages).toHaveBeenCalledTimes(2));
  page.rerender(view({ ...paper, id: "paper-b" }));
  await act(async () => finish(messages));
  expect(screen.queryByText("持久化的安全结论", { exact: false })).toBeNull();
  expect(screen.queryByRole("alert")).toBeNull();
  await waitFor(() => expect((screen.getByLabelText("对这篇论文提问") as HTMLTextAreaElement).disabled).toBe(false));
});
it("reads a successful answer exactly once after the initial history", async () => {
  api.pollResearchJob.mockResolvedValue({ state: "SUCCEEDED" });
  render(view()); await submit(); await screen.findByText("持久化的安全结论", { exact: false });
  expect(screen.getAllByText("持久化的安全结论", { exact: false })).toHaveLength(1);
  expect(api.getMessages).toHaveBeenCalledTimes(2); expect(api.askQuestion).toHaveBeenCalledTimes(1);
});

it("keeps the terminal validation error if the persisted message GET fails", async () => {
  api.getMessages.mockReset().mockResolvedValueOnce([]).mockRejectedValueOnce(new Error("GET failed"));
  render(view()); await submit();
  await waitFor(() => expect(api.getMessages).toHaveBeenCalledTimes(2));
  expect(screen.getByRole("alert").textContent).toContain("引用核对失败");
  expect(api.askQuestion).toHaveBeenCalledTimes(1);
});
it("does not let an old terminal read clear a new paper request's pending state", async () => {
  let finish!: (value: MessageRead[]) => void;
  api.getMessages.mockReset().mockResolvedValueOnce([])
    .mockImplementationOnce(() => new Promise<MessageRead[]>((resolve) => { finish = resolve; }))
    .mockResolvedValue([]);
  const page = render(view()); await submit();
  await waitFor(() => expect(api.getMessages).toHaveBeenCalledTimes(2));
  page.rerender(view({ ...paper, id: "paper-b" }));
  api.pollResearchJob.mockImplementationOnce(() => new Promise(() => undefined));
  await submit(); await waitFor(() => expect(api.askQuestion).toHaveBeenCalledTimes(2));
  await act(async () => finish(messages));
  expect(screen.queryByText("持久化的安全结论", { exact: false })).toBeNull();
  expect(screen.getByRole("status").textContent).toContain("正在检索");
});
it("does not submit or load messages if conversation creation finishes after switching papers", async () => {
  let finish!: (value: { id: string }) => void;
  api.createConversation.mockImplementationOnce(() => new Promise<{ id: string }>((resolve) => { finish = resolve; }));
  const page = render(view()); await submit();
  await waitFor(() => expect(api.createConversation).toHaveBeenCalledTimes(1));
  page.rerender(view({ ...paper, id: "paper-b" }));
  await act(async () => finish({ id: "old-conversation" }));
  expect(api.askQuestion).not.toHaveBeenCalled();
  expect(api.getMessages).not.toHaveBeenCalled();
  expect(screen.queryByRole("status")).toBeNull();
});
