import { useEffect, useId, useRef, useState } from "react";
import type { LibraryFolder } from "./api";

export function FolderPicker({ folders, savedFolderId, saving, onSave, onOpenFolder }: {
  folders: LibraryFolder[];
  savedFolderId?: number;
  saving?: boolean;
  onSave: (destination: number | string) => Promise<void>;
  onOpenFolder: (id: number) => void;
}) {
  const [open, setOpen] = useState(false);
  const [above, setAbove] = useState(false);
  const [creating, setCreating] = useState(false);
  const [name, setName] = useState("");
  const [error, setError] = useState("");
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const panelId = useId();
  const cleanName = name.trim().replace(/\s+/g, " ");
  const normalized = (value: string) => value.normalize("NFKC").toLocaleLowerCase();
  const duplicate = folders.some((folder) => normalized(folder.name) === normalized(cleanName));
  const savedFolder = folders.find((folder) => folder.id === savedFolderId);

  useEffect(() => {
    if (!open) return;
    const outside = (event: PointerEvent) => {
      if (!root.current?.contains(event.target as Node)) setOpen(false);
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setOpen(false);
        trigger.current?.focus();
      }
    };
    document.addEventListener("pointerdown", outside);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("keydown", escape);
    };
  }, [open]);

  async function save(destination: number | string) {
    if (saving) return;
    setError("");
    try {
      await onSave(destination);
      setOpen(false);
      trigger.current?.focus({ preventScroll: true });
    } catch {
      setError("未能收录，请重试。");
    }
  }

  return <div className="folder-picker" ref={root} onBlur={(event) => {
    if (event.relatedTarget && !event.currentTarget.contains(event.relatedTarget)) setOpen(false);
  }}>
    <button type="button" className="save-button" ref={trigger}
      aria-expanded={savedFolderId === undefined ? open : undefined} aria-controls={open ? panelId : undefined}
      disabled={saving} onClick={() => {
        if (savedFolderId !== undefined) return onOpenFolder(savedFolderId);
        const bottom = trigger.current?.getBoundingClientRect().bottom ?? 0;
        setAbove(bottom > innerHeight / 2 && innerHeight - bottom < 330);
        setCreating(false);
        setName("");
        setError("");
        setOpen(!open);
      }}>
      <svg viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true"><path d={savedFolderId === undefined ? "M5 3h10v14l-5-3-5 3z" : "m4 10 4 4 8-9"} /></svg>
      {savedFolderId !== undefined ? `已加入 · ${savedFolder?.name ?? "Paper Library"}` : saving ? "保存中…" : "收藏论文"}
    </button>
    {open && savedFolderId === undefined ? <div className="folder-picker-panel" data-above={above}
      role="group" aria-label="选择书架" id={panelId}>
      {creating ? <form onSubmit={(event) => {
        event.preventDefault();
        if (cleanName && !duplicate) void save(cleanName);
      }}>
        <input aria-label="分类名称" placeholder="分类名称" maxLength={80} autoFocus
          value={name} onChange={(event) => setName(event.target.value)} />
        <button type="submit" disabled={!cleanName || duplicate || saving}>创建并加入</button>
      </form> : <button className="folder-create-action" type="button" onClick={() => setCreating(true)}>＋ 新建分类</button>}
      {creating && duplicate ? <small>该分类已存在，可在下方选取。</small> : null}
      <p>已有分类</p>
      <div className="folder-options">
        {folders.map((folder) => <button type="button" key={folder.id} disabled={saving}
          onClick={() => void save(folder.id)}><span>{folder.name}</span><span aria-hidden="true">›</span></button>)}
      </div>
      {error ? <small role="alert">{error}</small> : null}
    </div> : null}
  </div>;
}
