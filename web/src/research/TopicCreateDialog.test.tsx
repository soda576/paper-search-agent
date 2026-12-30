// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor, cleanup } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { TopicCreateDialog } from "./TopicCreateDialog";

const { library, register, create, add } = vi.hoisted(() => ({
  library: vi.fn(), register: vi.fn(), create: vi.fn(), add: vi.fn()
}));
vi.mock("../api", () => ({ getLibraryPapers: library }));
vi.mock("./api", () => ({
  registerResearchPaper: register, createTopic: create, addLibraryPapersToTopic: add,
  ResearchApiError: class extends Error {}
}));
afterEach(() => { cleanup(); vi.resetAllMocks(); });

it("selects library papers, registers identities, then creates the persistent topic", async () => {
  library.mockResolvedValue([{ paper: { id: "a", title: "Cedar" } }, { paper: { id: "b", title: "Birch" } }]);
  register.mockResolvedValue({ id: "canonical" });
  create.mockResolvedValue({ id: "topic" });
  const created = vi.fn();
  render(<TopicCreateDialog onClose={vi.fn()} onCreated={created} />);
  await waitFor(() => expect(screen.getAllByRole("checkbox")).toHaveLength(2));
  fireEvent.click(screen.getByLabelText("Cedar"));fireEvent.click(screen.getByLabelText("Birch"));
  fireEvent.change(screen.getByLabelText("专题名称"), { target: { value: "Methods" } });
  fireEvent.click(screen.getByRole("button", { name: "创建专题" }));
  await waitFor(() => expect(created).toHaveBeenCalledWith("topic"));
  expect(register.mock.calls).toEqual([["a"], ["b"]]);
  expect(create).toHaveBeenCalledWith({ title: "Methods", goal: "", paper_ids: ["canonical"], scope: [] });
});

it("keeps the selection and permits retry when paper registration fails", async () => {
  library.mockResolvedValue([{ paper: { id: "a", title: "Cedar" } }]);
  register.mockRejectedValueOnce(new Error("offline")).mockResolvedValue({ id: "a" });
  create.mockResolvedValue({ id: "topic" });
  render(<TopicCreateDialog onClose={vi.fn()} onCreated={vi.fn()} />);
  fireEvent.click(await screen.findByLabelText("Cedar"));
  fireEvent.change(screen.getByLabelText("专题名称"), { target: { value: "Methods" } });
  fireEvent.click(screen.getByRole("button", { name: "创建专题" }));
  await screen.findByRole("alert");expect(create).not.toHaveBeenCalled();
  expect((screen.getByLabelText("Cedar") as HTMLInputElement).checked).toBe(true);
  fireEvent.click(screen.getByRole("button", { name: "创建专题" }));
  await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
});


it("adds library papers to the current topic and keeps selection after HTTP failure", async () => {
  library.mockResolvedValue([{ paper: { id: "alias", title: "Cedar" } }]);
  add.mockRejectedValueOnce(new Error("busy")).mockResolvedValue({ id: "existing" });
  const done = vi.fn();
  render(<TopicCreateDialog topic={{ id: "existing" } as any} onClose={vi.fn()} onCreated={done} />);
  fireEvent.click(await screen.findByLabelText("Cedar"));
  fireEvent.click(screen.getByRole("button", { name: "加入当前专题" }));
  await screen.findByRole("alert");
  expect((screen.getByLabelText("Cedar") as HTMLInputElement).checked).toBe(true);
  expect(done).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "加入当前专题" }));
  await waitFor(() => expect(done).toHaveBeenCalledWith("existing"));
  expect(add).toHaveBeenLastCalledWith("existing", ["alias"]);
  expect(create).not.toHaveBeenCalled();
});
