import json
import sqlite3
import threading
from datetime import UTC, datetime
from uuid import UUID

from paper_search.models import (
    LibraryFolderRead,
    LibraryPaperRead,
    PaperCandidate,
    PaperSummaryRead,
    SearchHistoryRead,
    SearchJobRead,
    SearchJobStatus,
    SearchRead,
    SummaryStatus,
)


class SearchRepository:
    def __init__(self, path: str) -> None:
        self._connection = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.RLock()
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS search_runs (
                id TEXT PRIMARY KEY,
                search_json TEXT NOT NULL,
                results_json TEXT NOT NULL
            )
            """
        )
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS recent_search_results (
                cache_key TEXT PRIMARY KEY, search_id TEXT NOT NULL, expires_at REAL NOT NULL
            )
            """
        )
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS search_history_labels "
            "(search_id TEXT PRIMARY KEY, title TEXT, hidden INTEGER NOT NULL DEFAULT 0)"
        )
        self._connection.commit()

    def save(
        self, search: SearchRead, candidates: list[PaperCandidate], *,
        cache_key: str | None = None, cache_ttl_seconds: int = 900,
    ) -> SearchRead:
        with self._lock:
            self._connection.execute(
                "INSERT OR REPLACE INTO search_runs (id, search_json, results_json) VALUES (?, ?, ?)",
                (
                    str(search.id),
                    search.model_dump_json(),
                    json.dumps([candidate.model_dump(mode="json") for candidate in candidates]),
                ),
            )
            if cache_key:
                now = search.created_at.timestamp()
                self._connection.execute("DELETE FROM recent_search_results WHERE expires_at <= ?", (now,))
                self._connection.execute(
                    "INSERT OR REPLACE INTO recent_search_results VALUES (?, ?, ?)",
                    (cache_key, str(search.id), now + cache_ttl_seconds),
                )
            self._connection.commit()
        return search

    def recent_search_id(self, cache_key: str) -> UUID | None:
        with self._lock:
            row = self._connection.execute(
                """
                SELECT runs.id FROM recent_search_results AS cache
                JOIN search_runs AS runs ON runs.id = cache.search_id
                WHERE cache.cache_key = ? AND cache.expires_at > ?
                """,
                (cache_key, datetime.now(UTC).timestamp()),
            ).fetchone()
        return UUID(row[0]) if row else None

    def get(self, search_id: UUID) -> SearchRead | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT search_json FROM search_runs WHERE id = ?", (str(search_id),)
            ).fetchone()
        return SearchRead.model_validate_json(row[0]) if row else None

    def results(self, search_id: UUID) -> list[PaperCandidate]:
        with self._lock:
            row = self._connection.execute(
                "SELECT results_json FROM search_runs WHERE id = ?", (str(search_id),)
            ).fetchone()
        if row is None:
            return []
        return [PaperCandidate.model_validate(item) for item in json.loads(row[0])]

    def all_results(self, search_id: UUID) -> list[PaperCandidate] | None:
        search = self.get(search_id)
        if search is None:
            return None
        return [*self.results(search_id), *self.additional_results(search)]

    @staticmethod
    def additional_results(search: SearchRead) -> list[PaperCandidate]:
        execution = search.execution_trace or {}
        trace = execution.get("desktop_search", execution.get("p15r_final_ranker", {}))
        additional = trace.get("additional_candidates", []) if isinstance(trace, dict) else []
        return [PaperCandidate.model_validate(item) for item in additional]

    def candidate(self, search_id: UUID, paper_id: UUID) -> PaperCandidate | None:
        candidates = self.all_results(search_id)
        if candidates is None:
            return None
        return next((item for item in candidates if item.id == paper_id), None)

    def edit_history(self, search_id: UUID, title: str | None) -> bool:
        key = str(search_id)
        with self._lock, self._connection:
            result = self._connection.execute(
                """INSERT INTO search_history_labels (search_id, title, hidden)
                   SELECT id, ?, ? FROM search_runs WHERE id = ?
                   ON CONFLICT(search_id) DO UPDATE SET title=excluded.title, hidden=excluded.hidden
                   WHERE search_history_labels.hidden=0""",
                (title, int(title is None), key),
            )
            if title is None:
                self._connection.execute("DELETE FROM recent_search_results WHERE search_id = ?", (key,))
            return result.rowcount > 0

    def recent(self, limit: int = 8) -> list[SearchHistoryRead]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT id, json_extract(search_json, '$.query'),
                       json_extract(search_json, '$.status'),
                       json_array_length(results_json),
                       json_extract(search_json, '$.created_at'), labels.title
                FROM search_runs LEFT JOIN search_history_labels AS labels
                ON labels.search_id = search_runs.id WHERE COALESCE(labels.hidden, 0) = 0
                """
            ).fetchall()
        searches = [
            SearchHistoryRead(
                id=search_id,
                query=query, title=title,
                status=status,
                result_count=result_count,
                created_at=created_at,
            )
            for search_id, query, status, result_count, created_at, title in rows
        ]
        return sorted(searches, key=lambda item: item.created_at, reverse=True)[:limit]


class SearchJobRepository:
    def __init__(self, path: str) -> None:
        self._connection = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.RLock()
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS search_jobs (
                id TEXT PRIMARY KEY,
                job_json TEXT NOT NULL
            )
            """
        )
        rows = self._connection.execute("SELECT id, job_json FROM search_jobs").fetchall()
        for job_id, payload in rows:
            job = SearchJobRead.model_validate_json(payload)
            if job.status in {SearchJobStatus.QUEUED, SearchJobStatus.RUNNING}:
                now = datetime.now(UTC)
                interrupted = job.model_copy(
                    update={
                        "status": SearchJobStatus.FAILED,
                        "current_stage": None,
                        "error_code": "JOB_INTERRUPTED",
                        "preview_papers": [],
                        "updated_at": now,
                    }
                )
                self._connection.execute(
                    "UPDATE search_jobs SET job_json = ? WHERE id = ?",
                    (interrupted.model_dump_json(), job_id),
                )
        self._connection.commit()

    def save(self, job: SearchJobRead) -> SearchJobRead:
        with self._lock:
            self._connection.execute(
                "INSERT OR REPLACE INTO search_jobs (id, job_json) VALUES (?, ?)",
                (str(job.id), job.model_dump_json()),
            )
            self._connection.commit()
        return job

    def get(self, job_id: UUID) -> SearchJobRead | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT job_json FROM search_jobs WHERE id = ?", (str(job_id),)
            ).fetchone()
        return SearchJobRead.model_validate_json(row[0]) if row else None


class SummaryCacheRepository:
    def __init__(self, path: str) -> None:
        self._connection = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.RLock()
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_summary_cache (
                fingerprint TEXT PRIMARY KEY,
                paper_id TEXT NOT NULL,
                summary_json TEXT NOT NULL
            )
            """
        )
        self._connection.commit()

    def get(self, fingerprint: str) -> PaperSummaryRead | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT summary_json FROM paper_summary_cache WHERE fingerprint = ?",
                (fingerprint,),
            ).fetchone()
        return PaperSummaryRead.model_validate_json(row[0]) if row else None

    def save(self, fingerprint: str, summary: PaperSummaryRead) -> None:
        with self._lock:
            self._connection.execute(
                "INSERT OR REPLACE INTO paper_summary_cache "
                "(fingerprint, paper_id, summary_json) VALUES (?, ?, ?)",
                (fingerprint, str(summary.paper_id), summary.model_dump_json()),
            )
            self._connection.commit()

class LibraryRepository:
    DEFAULT_FOLDER_ID = 1

    def __init__(self, path: str) -> None:
        self._connection = sqlite3.connect(path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS local_profile (
                id INTEGER PRIMARY KEY CHECK(id = 1), avatar INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS library_folders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL COLLATE NOCASE UNIQUE,
                is_default INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS library_papers (
                paper_id TEXT PRIMARY KEY,
                folder_id INTEGER NOT NULL REFERENCES library_folders(id),
                paper_json TEXT NOT NULL,
                summary TEXT,
                summary_basis TEXT,
                added_at TEXT NOT NULL
            );
            """
        )
        self._connection.execute(
            "INSERT OR IGNORE INTO library_folders (id, name, is_default) VALUES (1, '未分类', 1)"
        )
        self._connection.commit()

    def profile_avatar(self) -> int:
        with self._lock:
            row = self._connection.execute("SELECT avatar FROM local_profile WHERE id=1").fetchone()
            return row[0] if row else 0

    def set_profile_avatar(self, avatar: int) -> None:
        with self._lock, self._connection:
            self._connection.execute("INSERT OR REPLACE INTO local_profile VALUES (1, ?)", (avatar,))

    @staticmethod
    def _clean_name(name: str) -> str:
        cleaned = " ".join(name.split())
        if not cleaned:
            raise ValueError("FOLDER_NAME_EMPTY")
        return cleaned

    def folders(self) -> list[LibraryFolderRead]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT f.id, f.name, f.is_default, COUNT(p.paper_id) AS paper_count
                FROM library_folders f
                LEFT JOIN library_papers p ON p.folder_id = f.id
                GROUP BY f.id
                ORDER BY f.is_default DESC, f.name COLLATE NOCASE
                """
            ).fetchall()
        return [LibraryFolderRead.model_validate(dict(row)) for row in rows]

    def create_folder(self, name: str) -> LibraryFolderRead:
        with self._lock:
            cursor = self._connection.execute(
                "INSERT INTO library_folders (name) VALUES (?)", (self._clean_name(name),)
            )
            self._connection.commit()
            folder_id = int(cursor.lastrowid)
        return next(folder for folder in self.folders() if folder.id == folder_id)

    def rename_folder(self, folder_id: int, name: str) -> LibraryFolderRead | None:
        if folder_id == self.DEFAULT_FOLDER_ID:
            raise ValueError("DEFAULT_FOLDER_IMMUTABLE")
        with self._lock:
            cursor = self._connection.execute(
                "UPDATE library_folders SET name = ? WHERE id = ?",
                (self._clean_name(name), folder_id),
            )
            self._connection.commit()
        if cursor.rowcount == 0:
            return None
        return next(folder for folder in self.folders() if folder.id == folder_id)

    def delete_folder(self, folder_id: int) -> bool:
        if folder_id == self.DEFAULT_FOLDER_ID:
            raise ValueError("DEFAULT_FOLDER_IMMUTABLE")
        with self._lock:
            exists = self._connection.execute(
                "SELECT 1 FROM library_folders WHERE id = ?", (folder_id,)
            ).fetchone()
            if not exists:
                return False
            self._connection.execute(
                "UPDATE library_papers SET folder_id = ? WHERE folder_id = ?",
                (self.DEFAULT_FOLDER_ID, folder_id),
            )
            self._connection.execute("DELETE FROM library_folders WHERE id = ?", (folder_id,))
            self._connection.commit()
        return True

    def save_paper(
        self,
        paper: PaperCandidate,
        *,
        folder_id: int | None,
        summary: PaperSummaryRead | None,
        new_folder_name: str | None = None,
    ) -> LibraryPaperRead:
        target = folder_id or self.DEFAULT_FOLDER_ID
        with self._lock, self._connection:
            if new_folder_name is not None:
                if folder_id is not None:
                    raise ValueError("AMBIGUOUS_FOLDER")
                name = self._clean_name(new_folder_name)
                self._connection.execute(
                    "INSERT INTO library_folders (name) VALUES (?) ON CONFLICT(name) DO NOTHING", (name,)
                )
                target = self._connection.execute(
                    "SELECT id FROM library_folders WHERE name = ?", (name,)
                ).fetchone()["id"]
            elif not self._connection.execute(
                "SELECT 1 FROM library_folders WHERE id = ?", (target,)
            ).fetchone():
                raise ValueError("FOLDER_NOT_FOUND")
            existing = self._connection.execute(
                "SELECT added_at FROM library_papers WHERE paper_id = ?", (str(paper.id),)
            ).fetchone()
            added_at = existing["added_at"] if existing else datetime.now(UTC).isoformat()
            self._connection.execute(
                """
                INSERT INTO library_papers
                    (paper_id, folder_id, paper_json, summary, summary_basis, added_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(paper_id) DO UPDATE SET
                    folder_id = excluded.folder_id,
                    paper_json = excluded.paper_json,
                    summary = COALESCE(excluded.summary, library_papers.summary),
                    summary_basis = COALESCE(excluded.summary_basis, library_papers.summary_basis)
                """,
                (
                    str(paper.id),
                    target,
                    paper.model_dump_json(),
                    summary.summary if summary and summary.status is SummaryStatus.COMPLETED else None,
                    summary.basis if summary and summary.status is SummaryStatus.COMPLETED else None,
                    added_at,
                ),
            )
        return self.get_paper(paper.id)  # type: ignore[return-value]

    def papers(self, *, folder_id: int | None = None, query: str = "") -> list[LibraryPaperRead]:
        clauses: list[str] = []
        parameters: list[object] = []
        if folder_id is not None:
            clauses.append("folder_id = ?")
            parameters.append(folder_id)
        if query.strip():
            clauses.append("lower(json_extract(paper_json, '$.title')) LIKE ?")
            parameters.append(f"%{query.strip().casefold()}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._connection.execute(
                f"SELECT * FROM library_papers {where} ORDER BY added_at DESC",  # noqa: S608
                parameters,
            ).fetchall()
        return [self._paper_from_row(row) for row in rows]

    def get_paper(self, paper_id: UUID) -> LibraryPaperRead | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM library_papers WHERE paper_id = ?", (str(paper_id),)
            ).fetchone()
        return self._paper_from_row(row) if row else None

    def move_paper(self, paper_id: UUID, folder_id: int) -> LibraryPaperRead | None:
        with self._lock:
            if not self._connection.execute(
                "SELECT 1 FROM library_folders WHERE id = ?", (folder_id,)
            ).fetchone():
                raise ValueError("FOLDER_NOT_FOUND")
            cursor = self._connection.execute(
                "UPDATE library_papers SET folder_id = ? WHERE paper_id = ?",
                (folder_id, str(paper_id)),
            )
            self._connection.commit()
        return self.get_paper(paper_id) if cursor.rowcount else None

    def remove_paper(self, paper_id: UUID) -> bool:
        with self._lock:
            cursor = self._connection.execute(
                "DELETE FROM library_papers WHERE paper_id = ?", (str(paper_id),)
            )
            self._connection.commit()
        return cursor.rowcount > 0

    @staticmethod
    def _paper_from_row(row: sqlite3.Row) -> LibraryPaperRead:
        return LibraryPaperRead(
            paper=PaperCandidate.model_validate_json(row["paper_json"]),
            folder_id=row["folder_id"],
            summary=row["summary"],
            summary_basis=row["summary_basis"],
            added_at=row["added_at"],
        )
