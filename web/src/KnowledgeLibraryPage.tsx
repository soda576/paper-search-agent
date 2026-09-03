import { useState } from "react";
import type { LibraryFolder, LibraryPaper } from "./api";
import { PaperCard } from "./PaperCard";

function FolderIcon() {
  return (
    <svg className="folder-icon" viewBox="0 0 24 24" aria-hidden="true">
      <path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7Z" />
    </svg>
  );
}

export function KnowledgeLibraryPage({
  folders,
  papers,
  selectedFolder,
  filter,
  loading,
  onSelectFolder,
  onFilter,
  onCreateFolder,
  onRenameFolder,
  onDeleteFolder,
  onMovePaper,
  onRemovePaper
}: {
  folders: LibraryFolder[];
  papers: LibraryPaper[];
  selectedFolder?: number;
  filter: string;
  loading: boolean;
  onSelectFolder: (id?: number) => void;
  onFilter: (value: string) => void;
  onCreateFolder: (name: string) => void;
  onRenameFolder: (folder: LibraryFolder, name: string) => void;
  onDeleteFolder: (folder: LibraryFolder) => void;
  onMovePaper: (paperId: string, folderId: number) => void;
  onRemovePaper: (paperId: string) => void;
}) {
  const [newFolderName, setNewFolderName] = useState("");
  const [editingFolderId, setEditingFolderId] = useState<number | null>(null);
  const [editingName, setEditingName] = useState("");
  const [confirmFolderId, setConfirmFolderId] = useState<number | null>(null);
  const totalCount = folders.reduce((count, folder) => count + folder.paper_count, 0);
  return (
    <main className="library-main">
      <section className="library-heading">
        <h1>
          知识库
          <span className="library-count">
            {totalCount} 篇 · 全部保存在本机
          </span>
        </h1>
        <p>把值得继续阅读的论文保存在本机，用轻量文件夹整理。</p>
      </section>
      <div className="library-layout">
        <aside className="folder-sidebar">
          <div className="folder-title">
            <strong>文件夹</strong>
            <button type="button" onClick={() => setNewFolderName((current) => current ? "" : " ")}>新建</button>
          </div>
          {newFolderName !== "" ? (
            <form className="folder-create" onSubmit={(event) => { event.preventDefault(); if (newFolderName.trim()) { onCreateFolder(newFolderName.trim()); setNewFolderName(""); } }}>
              <input autoFocus value={newFolderName.trimStart()} onChange={(event) => setNewFolderName(event.target.value)} placeholder="文件夹名称" aria-label="新文件夹名称" />
              <button type="submit">保存</button>
              <button type="button" onClick={() => setNewFolderName("")}>取消</button>
            </form>
          ) : null}
          <button
            type="button"
            className={`folder-all ${selectedFolder === undefined ? "active" : ""}`}
            onClick={() => onSelectFolder(undefined)}
          >
            <FolderIcon />
            <span>全部论文</span>
            <small>{folders.reduce((count, folder) => count + folder.paper_count, 0)}</small>
          </button>
          {folders.map((folder) => (
            <div key={folder.id}>
              <div className={`folder-row ${selectedFolder === folder.id ? "active" : ""}`}>
                <button type="button" onClick={() => onSelectFolder(folder.id)}>
                  <FolderIcon />
                  <span>{folder.name}</span><small>{folder.paper_count}</small>
                </button>
                {!folder.is_default ? (
                  <span className="folder-actions">
                    <button type="button" aria-label={`重命名${folder.name}`} onClick={() => { setEditingFolderId(folder.id); setEditingName(folder.name); }}>改</button>
                    <button type="button" aria-label={`删除${folder.name}`} onClick={() => setConfirmFolderId(folder.id)}>删</button>
                  </span>
                ) : null}
              </div>
              {editingFolderId === folder.id ? (
                <form className="folder-create" onSubmit={(event) => { event.preventDefault(); if (editingName.trim()) { onRenameFolder(folder, editingName.trim()); setEditingFolderId(null); } }}>
                  <input autoFocus value={editingName} onChange={(event) => setEditingName(event.target.value)} aria-label={`重命名${folder.name}`} />
                  <button type="submit">保存</button>
                  <button type="button" onClick={() => setEditingFolderId(null)}>取消</button>
                </form>
              ) : null}
              {confirmFolderId === folder.id ? (
                <div className="folder-confirm">
                  <small>{folder.paper_count ? `删除后 ${folder.paper_count} 篇论文回到未分类。` : "确认删除这个文件夹？"}</small>
                  <button type="button" onClick={() => { onDeleteFolder(folder); setConfirmFolderId(null); }}>确认删除</button>
                  <button type="button" onClick={() => setConfirmFolderId(null)}>取消</button>
                </div>
              ) : null}
            </div>
          ))}
        </aside>
        <section className="library-content">
          <div className="library-toolbar">
            <input
              value={filter}
              onChange={(event) => onFilter(event.target.value)}
              placeholder="按标题筛选"
              aria-label="按标题筛选知识库"
            />
            <span>{papers.length} 篇论文</span>
          </div>
          {loading ? (
            <div className="empty-state"><p>正在读取本地知识库…</p></div>
          ) : papers.length ? (
            <div className="paper-list library-list">
              {papers.map((item) => (
                <PaperCard
                  key={item.paper.id}
                  paper={item.paper}
                  summary={item.summary ? {
                    paper_id: item.paper.id,
                    summary: item.summary,
                    basis: "ABSTRACT",
                    status: "COMPLETED",
                    cached: true,
                    error_code: null
                  } : {
                    paper_id: item.paper.id,
                    summary: null,
                    basis: "ABSTRACT",
                    status: item.paper.abstract ? "FAILED" : "ABSTRACT_UNAVAILABLE",
                    cached: false,
                    error_code: item.paper.abstract ? "SUMMARY_NOT_SAVED" : null
                  }}
                  folders={folders}
                  folderId={item.folder_id}
                  onMove={(folderId) => onMovePaper(item.paper.id, folderId)}
                  onRemove={() => onRemovePaper(item.paper.id)}
                />
              ))}
            </div>
          ) : (
            <div className="empty-state">
              <strong>{filter ? "没有匹配的论文" : "这个文件夹还是空的"}</strong>
              <p>{filter ? "换一个标题关键词试试。" : "在检索结果中点击“加入知识库”。"}</p>
            </div>
          )}
        </section>
      </div>
    </main>
  );
}
