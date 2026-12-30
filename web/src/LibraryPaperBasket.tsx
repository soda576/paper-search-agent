import { useEffect, useState } from "react";
import type { LibraryPaper } from "./api";
import { BookCover } from "./BookCover";
import { ChoiceMenu } from "./ChoiceMenu";
import { listTopics, type TopicRead } from "./research/api";

export const LIBRARY_PAPER_DRAG = "application/x-library-paper-id";

export function LibraryPaperBasket({
  title, selected, disabled, confirming, error,
  onAdd, onRemove, onConfirm, onCancel
}: {
  title: string;
  selected: LibraryPaper[];
  disabled: boolean;
  confirming: boolean;
  error: string;
  onAdd: (id: string) => void;
  onRemove: (id: string) => void;
  onConfirm: (destination?: string) => void;
  onCancel: () => void;
}) {
  const [dragOver, setDragOver] = useState(false);
  const [topics, setTopics] = useState<TopicRead[]>([]);
  const [destination, setDestination] = useState("");
  const [loadFailed, setLoadFailed] = useState(false);
  const chooseTopic = !title && selected.length > 0;
  useEffect(() => {
    if (!chooseTopic) {
      setDestination("");
      setTopics([]);
      return;
    }
    const controller = new AbortController();
    setLoadFailed(false);
    listTopics(controller.signal).then(setTopics).catch(() => {
      if (!controller.signal.aborted) setLoadFailed(true);
    });
    return () => controller.abort();
  }, [chooseTopic]);
  const target = topics.find((topic) => topic.id === destination);
  return (
    <aside className="library-basket" aria-label="已选论文"
        data-drag-over={dragOver}
        onDragOver={(event) => {
          if (disabled || !event.dataTransfer.types.includes(LIBRARY_PAPER_DRAG)) return;
          event.preventDefault();
          event.dataTransfer.dropEffect = "copy";
          setDragOver(true);
        }}
        onDragLeave={(event) => {
          if (!(event.relatedTarget instanceof Node) || !event.currentTarget.contains(event.relatedTarget)) setDragOver(false);
        }}
        onDrop={(event) => {
          event.preventDefault();
          setDragOver(false);
          if (!disabled) onAdd(event.dataTransfer.getData(LIBRARY_PAPER_DRAG));
        }}
      >
      <header>
        <h2>已选论文</h2>
        {title && <p>{title}</p>}
        <span role="status">{dragOver ? "松手加入" : `已选 ${selected.length} 篇`}</span>
      </header>
      <ul className="basket-papers">
        {selected.map(({ paper }) => (
          <li key={paper.id}>
            <BookCover paper={paper}/><span>{paper.title}</span>
            <button className="text-button" type="button" aria-label={`移出《${paper.title}》`}
              disabled={confirming} onClick={() => onRemove(paper.id)}>×</button>
          </li>
        ))}
      </ul>
      {error ? <p className="notice error" role="alert">{error}</p> : null}
      {chooseTopic && topics.length > 0 && <ChoiceMenu
        label="选文去向" value={destination} disabled={confirming}
        options={[{ value: "", label: "新研究对话" }, ...topics.map((topic) => ({
          value: topic.id, label: topic.title
        }))]}
        onChange={setDestination}
      />}
      {loadFailed && chooseTopic && <p role="alert">无法读取已有专题</p>}
      {target?.plan && <p className="cell-muted">新增论文后，原计划需重新生成。</p>}
      <div className="basket-actions">
        <button className="btn accent" type="button" disabled={!selected.length || confirming} onClick={() => onConfirm(target?.id)}>
          {confirming ? "正在保存…" : title ? "确认并返回研究" : target ? "加入专题 →" : "带入对话 →"}
        </button>
        <button className="text-button" type="button" disabled={confirming} onClick={onCancel}>取消</button>
      </div>
    </aside>
  );
}
