import { MAX_TOPIC_PAPERS } from "./studyIntent";
import { useEffect, useState } from "react";

import { getLibraryPapers, type LibraryPaper } from "../api";
import { addLibraryPapersToTopic, createTopic, registerResearchPaper, ResearchApiError, type TopicRead } from "./api";

/** Create-topic dialog. Papers come from the real research library, not a demo list. */
export function TopicCreateDialog({
  onClose,
  onCreated,
  topic
}: {
  onClose: () => void;
  onCreated: (topicId: string) => void;
  topic?: TopicRead;
}) {
  const [title, setTitle] = useState("");
  const [goal, setGoal] = useState("");
  const [papers, setPapers] = useState<LibraryPaper[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  useEffect(() => {
    let cancelled = false;
    getLibraryPapers().then((items) => {
      if (!cancelled) setPapers(items);
    }).catch(() => {
      if (!cancelled) setError("无法读取Paper Library，请关闭后重试。");
    });
    return () => { cancelled = true; };
  }, []);

  async function submit() {
    if ((!topic && !title.trim()) || (topic && !selected.length) || busy) return;
    setBusy(true);
    setError("");
    try {
      if (topic) {
        await addLibraryPapersToTopic(topic.id, selected);
        onCreated(topic.id);
        return;
      }
      const paperIds: string[] = [];
      for (const paperId of selected) {
        const registered = await registerResearchPaper(paperId);
        if (!paperIds.includes(registered.id)) paperIds.push(registered.id);
      }
      const created = await createTopic({
        title: title.trim(),
        goal: goal.trim(),
        paper_ids: paperIds,
        scope: []
      });
      onCreated(created.id);
    } catch (caught) {
      setError(
        caught instanceof ResearchApiError ? `${caught.message}（${caught.code}）` : topic ? "加入论文失败" : "创建专题失败"
      );
      setBusy(false);
    }
  }

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label={topic ? "加入专题论文" : "新建研究专题"}>
      <div className="modal-panel">
        {!topic ? <><div className="field">
          <label htmlFor="topic-title">专题名称</label>
          <input
            id="topic-title"
            type="text"
            value={title}
            maxLength={200}
            onChange={(event) => setTitle(event.target.value)}
          />
        </div>
        <div className="field">
          <label htmlFor="topic-goal">研究目标</label>
          <textarea
            id="topic-goal"
            value={goal}
            maxLength={2000}
            onChange={(event) => setGoal(event.target.value)}
          />
        </div>
        </> : null}
        {papers.length ? <strong>选择论文（最多 {MAX_TOPIC_PAPERS} 篇）</strong> : <span>Paper Library暂无论文</span>}
        <div className="paper-list" role="group" aria-label="选择专题论文" style={{ maxHeight: 240, overflowY: "auto" }}>
          {papers.map(({ paper }) => (
            <label key={paper.id} className="paper-item">
              <input
                type="checkbox"
                checked={selected.includes(paper.id)}
                disabled={busy || (selected.length >= MAX_TOPIC_PAPERS && !selected.includes(paper.id))}
                onChange={(event) => setSelected((current) => event.target.checked
                  ? [...current, paper.id] : current.filter((id) => id !== paper.id))}
              />
              <span className="paper-item-title">{paper.title}</span>
            </label>
          ))}
        </div>
        {error ? (
          <div className="notice error" role="alert">
            {error}
          </div>
        ) : null}
        <div className="action-row" style={{ justifyContent: "flex-end" }}>
          <button className="btn ghost" type="button" onClick={onClose}>
            取消
          </button>
          <button className="btn accent" type="button" onClick={submit} disabled={(!topic && !title.trim()) || (Boolean(topic) && !selected.length) || busy}>
            {busy ? "提交中…" : topic ? "加入当前专题" : "创建专题"}
          </button>
        </div>
      </div>
    </div>
  );
}
