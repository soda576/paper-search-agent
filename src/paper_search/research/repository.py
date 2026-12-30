"""SQLite access for the research store.

All research SQL lives here so that feature modules never scatter queries.
Each public method opens a short-lived connection; long-running model calls
never hold a write transaction open.
"""

import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel

from paper_search.models import PaperCandidate
from paper_search.research.models import (
    BudgetUsage,
    Citation,
    ComparisonRead,
    ConversationRead,
    DocumentIndex,
    DocumentRead,
    DocumentScope,
    DocumentStatus,
    EventKind,
    EvidenceAnswer,
    IndexStatus,
    JobKind,
    JobState,
    Manuscript,
    MessageRead,
    NoteRead,
    PageText,
    ParseQuality,
    ReportRead,
    ResearchEvent,
    ResearchJobRead,
    ResearchPaper,
    ResearchPlan,
    ResearchState,
    TextChunk,
    TopicRead,
    utcnow,
)

_MIGRATIONS = ("001_initial.sql", "002_qa_audits.sql", "003_manuscripts.sql")
SCHEMA_VERSION = 3


class PaperAliasConflict(RuntimeError):
    """A trusted alias already points at two different research papers."""


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def _parse_iso(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _uuid(value: str) -> UUID:
    return UUID(value)


def _uuid_text(value: UUID | str) -> str:
    """SQLite cannot bind a UUID object, so every id parameter goes through here."""
    return str(value)


def redact_audit(value):
    if isinstance(value, dict):
        return {
            key: "[REDACTED]" if re.search(r"(?i)(api.?key|authorization|password|secret|(?:^|_)token$)", key)
            else redact_audit(item) for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_audit(item) for item in value]
    if isinstance(value, str):
        value = re.sub(r"(?i)(bearer\s+)\S+", r"\1[REDACTED]", value)
        value = re.sub(
            r'''(?i)((?:api[_-]?key|access_token|password|secret)["']?\s*[:=]\s*["']?)[^\s"'&,}]+''',
            r"\1[REDACTED]", value,
        )
        value = re.sub(r"\bsk-[A-Za-z0-9_-]+", "[REDACTED]", value)
    return value


class ResearchRepository:
    def __init__(self, path: str) -> None:
        self.path = path

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=15.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
        finally:
            connection.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self.connect() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                yield connection
                connection.commit()
            except Exception:
                connection.rollback()
                raise

    def migrate(self) -> None:
        with self.connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS research_schema_migrations (
                    name TEXT PRIMARY KEY,
                    applied_at TEXT NOT NULL
                );
                """
            )
            applied = {
                row["name"] for row in connection.execute("SELECT name FROM research_schema_migrations")
            }
            base = Path(__file__).parent / "migrations"
            for name in _MIGRATIONS:
                if name in applied:
                    continue
                connection.executescript((base / name).read_text(encoding="utf-8"))
                connection.execute(
                    "INSERT INTO research_schema_migrations (name, applied_at) VALUES (?, ?)",
                    (name, utcnow().isoformat()),
                )
            connection.commit()

    def save_qa_audit(self, record: dict) -> None:
        payload = redact_audit(record)
        with self.transaction() as connection:
            connection.execute(
                """INSERT INTO qa_attempt_audits(attempt_id, job_id, question_id, payload_json)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(attempt_id) DO UPDATE SET payload_json=excluded.payload_json""",
                (payload["attempt_id"], payload["job_id"], payload["question_id"],
                 json.dumps(payload, ensure_ascii=False)),
            )

    def qa_audit(self, attempt_id: str) -> dict | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT payload_json FROM qa_attempt_audits WHERE attempt_id=?", (attempt_id,),
            ).fetchone()
        return json.loads(row["payload_json"]) if row else None

    def qa_audits(self, *, job_id: UUID | str, question_id: UUID | str) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT payload_json FROM qa_attempt_audits
                   WHERE job_id=? AND question_id=? ORDER BY sequence""",
                (str(job_id), str(question_id)),
            ).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]

    @staticmethod
    def fts5_available(path: str = ":memory:") -> bool:
        try:
            connection = sqlite3.connect(path)
        except sqlite3.Error:
            return False
        try:
            connection.execute("CREATE VIRTUAL TABLE IF NOT EXISTS __fts_probe USING fts5(x)")
            connection.execute("DROP TABLE IF EXISTS __fts_probe")
            return True
        except sqlite3.Error:
            return False
        finally:
            connection.close()

    # ------------------------------------------------------------------
    # papers and aliases
    # ------------------------------------------------------------------
    def register_paper(self, candidate: PaperCandidate, aliases: list[str]) -> ResearchPaper:
        """Register a candidate, reusing the existing paper for any known alias.

        Identical trusted identifiers map back to the same research paper. A
        title match alone is never enough to merge two papers.
        """
        normalized = [alias.strip().lower() for alias in aliases if alias.strip()]
        with self.transaction() as connection:
            existing_by_alias: dict[str, str] = {}
            for alias in normalized:
                row = connection.execute(
                    "SELECT paper_id FROM paper_aliases WHERE alias = ?", (alias,)
                ).fetchone()
                if row is not None:
                    existing_by_alias[alias] = row["paper_id"]
            distinct = set(existing_by_alias.values())
            if len(distinct) > 1:
                raise PaperAliasConflict("PAPER_ALIAS_CONFLICT")
            if distinct:
                paper_id = _uuid(distinct.pop())
                row = connection.execute(
                    "SELECT candidate_json FROM research_papers WHERE id = ?", (str(paper_id),)
                ).fetchone()
                if row is not None:
                    existing = PaperCandidate.model_validate_json(row["candidate_json"])
                    connection.execute(
                        "INSERT OR IGNORE INTO candidate_links (candidate_id, paper_id) VALUES (?, ?)",
                        (str(candidate.id), str(paper_id)),
                    )
                    for alias in normalized:
                        connection.execute(
                            "INSERT OR IGNORE INTO paper_aliases (alias, paper_id) VALUES (?, ?)",
                            (alias, str(paper_id)),
                        )
                    return ResearchPaper(
                        id=paper_id,
                        candidate=existing,
                        aliases=self.aliases_for(paper_id),
                        created_at=self._paper_created(connection, paper_id),
                    )
            paper_id = candidate.id
            connection.execute(
                "INSERT OR IGNORE INTO research_papers (id, candidate_json, created_at) VALUES (?, ?, ?)",
                (str(paper_id), candidate.model_dump_json(), utcnow().isoformat()),
            )
            connection.execute(
                "INSERT OR IGNORE INTO candidate_links (candidate_id, paper_id) VALUES (?, ?)",
                (str(candidate.id), str(paper_id)),
            )
            for alias in normalized:
                owner = connection.execute(
                    "SELECT paper_id FROM paper_aliases WHERE alias = ?", (alias,)
                ).fetchone()
                if owner is not None and owner["paper_id"] != str(paper_id):
                    # The identifier is already claimed by a different paper. Never
                    # silently steal it; let the caller choose.
                    raise PaperAliasConflict("PAPER_ALIAS_CONFLICT")
                connection.execute(
                    "INSERT OR IGNORE INTO paper_aliases (alias, paper_id) VALUES (?, ?)",
                    (alias, str(paper_id)),
                )
        return ResearchPaper(id=paper_id, candidate=candidate, aliases=normalized)

    @staticmethod
    def _paper_created(connection: sqlite3.Connection, paper_id: UUID) -> datetime:
        row = connection.execute(
            "SELECT created_at FROM research_papers WHERE id = ?", (str(paper_id),)
        ).fetchone()
        return _parse_iso(row["created_at"]) if row else utcnow()

    def aliases_for(self, paper_id: UUID) -> list[str]:
        with self.connect() as connection:
            return [
                row["alias"]
                for row in connection.execute(
                    "SELECT alias FROM paper_aliases WHERE paper_id = ? ORDER BY alias",
                    (str(paper_id),),
                )
            ]

    def paper(self, paper_id: UUID) -> ResearchPaper | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT candidate_json, created_at FROM research_papers WHERE id = ?",
                (str(paper_id),),
            ).fetchone()
            if row is None:
                return None
            aliases = [
                item["alias"]
                for item in connection.execute(
                    "SELECT alias FROM paper_aliases WHERE paper_id = ? ORDER BY alias",
                    (str(paper_id),),
                )
            ]
        return ResearchPaper(
            id=paper_id,
            candidate=PaperCandidate.model_validate_json(row["candidate_json"]),
            aliases=aliases,
            created_at=_parse_iso(row["created_at"]) or utcnow(),
        )

    def paper_by_candidate(self, candidate_id: UUID) -> ResearchPaper | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT paper_id FROM candidate_links WHERE candidate_id = ?", (str(candidate_id),)
            ).fetchone()
        return self.paper(_uuid(row["paper_id"])) if row else None

    def papers(self) -> list[ResearchPaper]:
        with self.connect() as connection:
            rows = connection.execute("SELECT id FROM research_papers ORDER BY created_at")
            ids = [row["id"] for row in rows]
        return [paper for paper in (self.paper(_uuid(value)) for value in ids) if paper is not None]

    # ------------------------------------------------------------------
    # documents and indices
    # ------------------------------------------------------------------
    def save_document(self, document: DocumentRead) -> DocumentRead:
        with self.transaction() as connection:
            self._upsert_document(connection, document)
        return document

    @staticmethod
    def _upsert_document(connection: sqlite3.Connection, document: DocumentRead) -> None:
        connection.execute(
            """
            INSERT INTO documents (
                id, paper_id, version_hash, original_name, file_path, page_count,
                status, error_code, active_index_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                page_count = excluded.page_count,
                status = excluded.status,
                error_code = excluded.error_code,
                active_index_id = excluded.active_index_id
            """,
            (
                str(document.id),
                str(document.paper_id),
                document.version_hash,
                document.original_name,
                document.file_path or "",
                document.page_count,
                str(document.status),
                document.error_code,
                str(document.active_index_id) if document.active_index_id else None,
                document.created_at.isoformat(),
            ),
        )

    def document(self, document_id: UUID) -> DocumentRead | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE id = ?", (str(document_id),)
            ).fetchone()
        return self._document_from_row(row) if row else None

    def documents_for_paper(self, paper_id: UUID) -> list[DocumentRead]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM documents WHERE paper_id = ? ORDER BY created_at DESC",
                (str(paper_id),),
            ).fetchall()
        return [self._document_from_row(row) for row in rows]

    def document_file_path(self, document_id: UUID) -> str | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT file_path FROM documents WHERE id = ?", (str(document_id),)
            ).fetchone()
        return row["file_path"] if row and row["file_path"] else None

    @staticmethod
    def _document_from_row(row: sqlite3.Row) -> DocumentRead:
        return DocumentRead(
            id=_uuid(row["id"]),
            paper_id=_uuid(row["paper_id"]),
            version_hash=row["version_hash"],
            original_name=row["original_name"],
            page_count=row["page_count"],
            status=DocumentStatus(row["status"]),
            active_index_id=_uuid(row["active_index_id"]) if row["active_index_id"] else None,
            error_code=row["error_code"],
            file_path=row["file_path"] or None,
            created_at=_parse_iso(row["created_at"]) or utcnow(),
        )

    def update_document(
        self,
        document_id: UUID,
        *,
        status: DocumentStatus | None = None,
        error_code: str | None = None,
        page_count: int | None = None,
        active_index_id: UUID | None = None,
    ) -> DocumentRead:
        with self.transaction() as connection:
            current = connection.execute(
                "SELECT * FROM documents WHERE id = ?", (str(document_id),)
            ).fetchone()
            if current is None:
                raise KeyError(f"unknown document {document_id}")
            updated = DocumentRead(
                id=_uuid(current["id"]),
                paper_id=_uuid(current["paper_id"]),
                version_hash=current["version_hash"],
                original_name=current["original_name"],
                page_count=page_count if page_count is not None else current["page_count"],
                status=status or DocumentStatus(current["status"]),
                active_index_id=(
                    active_index_id
                    if active_index_id is not None
                    else (_uuid(current["active_index_id"]) if current["active_index_id"] else None)
                ),
                error_code=error_code if error_code is not None else current["error_code"],
                file_path=current["file_path"] or None,
                created_at=_parse_iso(current["created_at"]) or utcnow(),
            )
            self._upsert_document(connection, updated)
        return updated

    def save_pages(self, document_id: UUID, pages: list[PageText]) -> None:
        with self.transaction() as connection:
            connection.execute("DELETE FROM document_pages WHERE document_id = ?", (str(document_id),))
            connection.executemany(
                """
                INSERT INTO document_pages (
                    document_id, page, raw_text, normalized_text, parse_quality
                ) VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        str(document_id),
                        page.page,
                        page.raw_text,
                        page.normalized_text,
                        str(page.parse_quality),
                    )
                    for page in pages
                ],
            )

    def pages(self, document_id: UUID) -> list[PageText]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM document_pages WHERE document_id = ? ORDER BY page",
                (str(document_id),),
            ).fetchall()
        return [
            PageText(
                page=row["page"],
                raw_text=row["raw_text"],
                normalized_text=row["normalized_text"],
                parse_quality=ParseQuality(row["parse_quality"]),
            )
            for row in rows
        ]

    def page(self, document_id: UUID, page: int) -> PageText | None:
        for value in self.pages(document_id):
            if value.page == page:
                return value
        return None

    def save_index(self, index: DocumentIndex) -> DocumentIndex:
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO document_indices (
                    id, document_id, parser_version, embedding_fingerprint,
                    embedding_dimension, status, chunk_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    status = excluded.status,
                    chunk_count = excluded.chunk_count
                """,
                (
                    str(index.id),
                    str(index.document_id),
                    index.parser_version,
                    index.embedding_fingerprint,
                    index.embedding_dimension,
                    str(index.status),
                    index.chunk_count,
                    index.created_at.isoformat(),
                ),
            )
        return index

    def index(self, index_id: UUID) -> DocumentIndex | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM document_indices WHERE id = ?", (str(index_id),)
            ).fetchone()
        return self._index_from_row(row) if row else None

    def find_index(
        self, document_id: UUID, parser_version: str, embedding_fingerprint: str
    ) -> DocumentIndex | None:
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM document_indices
                WHERE document_id = ? AND parser_version = ? AND embedding_fingerprint = ?
                """,
                (str(document_id), parser_version, embedding_fingerprint),
            ).fetchone()
        return self._index_from_row(row) if row else None

    @staticmethod
    def _index_from_row(row: sqlite3.Row) -> DocumentIndex:
        return DocumentIndex(
            id=_uuid(row["id"]),
            document_id=_uuid(row["document_id"]),
            parser_version=row["parser_version"],
            embedding_fingerprint=row["embedding_fingerprint"],
            embedding_dimension=row["embedding_dimension"],
            status=IndexStatus(row["status"]),
            chunk_count=row["chunk_count"],
            created_at=_parse_iso(row["created_at"]) or utcnow(),
        )

    def activate_index(self, document_id: UUID, index_id: UUID) -> None:
        """Point the document at a fully built index in one short transaction."""
        with self.transaction() as connection:
            connection.execute(
                "UPDATE document_indices SET status = ? WHERE id = ?",
                (str(IndexStatus.READY), str(index_id)),
            )
            connection.execute(
                "UPDATE documents SET active_index_id = ?, status = ? WHERE id = ?",
                (str(index_id), str(DocumentStatus.READY), str(document_id)),
            )

    def fail_index(self, index_id: UUID) -> None:
        with self.transaction() as connection:
            connection.execute(
                "UPDATE document_indices SET status = ? WHERE id = ?",
                (str(IndexStatus.FAILED), str(index_id)),
            )

    def active_scope(self, document_ids: list[UUID]) -> list[DocumentScope]:
        """Resolve the ready (document, index) pairs for the given documents."""
        scopes: list[DocumentScope] = []
        with self.connect() as connection:
            for document_id in document_ids:
                row = connection.execute(
                    "SELECT active_index_id FROM documents WHERE id = ?", (str(document_id),)
                ).fetchone()
                if row and row["active_index_id"]:
                    scopes.append(
                        DocumentScope(document_id=document_id, index_id=_uuid(row["active_index_id"]))
                    )
        return scopes

    def ready_index_ids(self, scope: list[DocumentScope]) -> list[UUID]:
        """Filter a scope down to indices that are actually built and ready.

        A pinned scope may name an index that failed or is still staging; those
        must not be searched, otherwise retrieval would read from a half-built
        index.
        """
        if not scope:
            return []
        placeholders = ",".join("?" for _ in scope)
        with self.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT i.id FROM document_indices i
                JOIN documents d ON d.active_index_id = i.id
                WHERE i.id IN ({placeholders}) AND i.status = ?
                """,
                [_uuid_text(item.index_id) for item in scope] + [str(IndexStatus.READY)],
            ).fetchall()
        return [_uuid(row["id"]) for row in rows]

    # ------------------------------------------------------------------
    # chunks, vectors and keyword index
    # ------------------------------------------------------------------
    def store_chunks(self, index_id: UUID, chunks: list[TextChunk]) -> None:
        """Persist chunks and their FTS rows for a staging index."""
        with self.transaction() as connection:
            connection.execute("DELETE FROM chunks WHERE index_id = ?", (str(index_id),))
            connection.execute("DELETE FROM chunk_fts WHERE index_id = ?", (str(index_id),))
            connection.executemany(
                """
                INSERT INTO chunks (id, index_id, page, ordinal, text, span_start, span_end, section)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk.id,
                        str(index_id),
                        chunk.page,
                        chunk.ordinal,
                        chunk.text,
                        chunk.span_start,
                        chunk.span_end,
                        chunk.section,
                    )
                    for chunk in chunks
                ],
            )
            connection.executemany(
                "INSERT INTO chunk_fts (chunk_id, index_id, text) VALUES (?, ?, ?)",
                [(chunk.id, str(index_id), chunk.text) for chunk in chunks],
            )

    def store_vectors(self, index_id: UUID, dimension: int, rows: list[tuple[str, bytes]]) -> None:
        with self.transaction() as connection:
            connection.execute("DELETE FROM chunk_vectors WHERE index_id = ?", (str(index_id),))
            connection.executemany(
                "INSERT INTO chunk_vectors (chunk_id, index_id, dimension, vector_blob) VALUES (?, ?, ?, ?)",
                [(chunk_id, str(index_id), dimension, blob) for chunk_id, blob in rows],
            )

    def chunk(self, chunk_id: str) -> TextChunk | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
        return self._chunk_from_row(row) if row else None

    def chunks_for_index(self, index_id: UUID, *, limit: int | None = None) -> list[TextChunk]:
        query = "SELECT * FROM chunks WHERE index_id = ? ORDER BY page, ordinal"
        parameters: list[object] = [str(index_id)]
        if limit is not None:
            query += " LIMIT ?"
            parameters.append(limit)
        with self.connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [self._chunk_from_row(row) for row in rows]

    def neighboring_chunks(self, chunk: TextChunk) -> list[TextChunk]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT * FROM chunks WHERE index_id = ? AND page = ? AND ordinal IN (?, ?)
                   ORDER BY ordinal DESC""",
                (str(chunk.index_id), chunk.page, chunk.ordinal - 1, chunk.ordinal + 1),
            ).fetchall()
        return [self._chunk_from_row(row) for row in rows]

    def keyword_hits(self, index_ids: list[UUID], match_query: str, limit: int) -> list[tuple[str, int]]:
        """Rank chunks by FTS5 bm25 within the given index scope only."""
        if not index_ids or not match_query.strip():
            return []
        placeholders = ",".join("?" for _ in index_ids)
        parameters: list[object] = [match_query, *(_uuid_text(value) for value in index_ids)]
        with self.connect() as connection:
            try:
                rows = connection.execute(
                    f"""
                    SELECT chunk_id, bm25(chunk_fts) AS rank
                    FROM chunk_fts
                    WHERE chunk_fts MATCH ? AND index_id IN ({placeholders})
                    ORDER BY rank
                    LIMIT ?
                    """,
                    [*parameters, limit],
                ).fetchall()
            except sqlite3.OperationalError:
                # A malformed MATCH expression must not break keyword retrieval.
                return []
        return [(row["chunk_id"], int(row["rank"])) for row in rows]

    def vectors_for(self, index_ids: list[UUID]) -> list[tuple[str, bytes, int]]:
        if not index_ids:
            return []
        placeholders = ",".join("?" for _ in index_ids)
        with self.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT chunk_id, vector_blob, dimension FROM chunk_vectors
                WHERE index_id IN ({placeholders})
                """,
                [_uuid_text(value) for value in index_ids],
            ).fetchall()
        return [(row["chunk_id"], row["vector_blob"], row["dimension"]) for row in rows]

    def index_dimensions(self, index_ids: list[UUID]) -> dict[UUID, int]:
        if not index_ids:
            return {}
        placeholders = ",".join("?" for _ in index_ids)
        with self.connect() as connection:
            rows = connection.execute(
                f"SELECT DISTINCT index_id, dimension FROM chunk_vectors WHERE index_id IN ({placeholders})",
                [_uuid_text(value) for value in index_ids],
            ).fetchall()
        return {_uuid(row["index_id"]): row["dimension"] for row in rows}

    @staticmethod
    def _chunk_from_row(row: sqlite3.Row) -> TextChunk:
        return TextChunk(
            id=row["id"],
            index_id=_uuid(row["index_id"]),
            page=row["page"],
            ordinal=row["ordinal"],
            text=row["text"],
            span_start=row["span_start"],
            span_end=row["span_end"],
            section=row["section"],
        )

    def index_owner(self, index_id: UUID) -> tuple[UUID, UUID] | None:
        """Return (document_id, paper_id) for an index."""
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT i.document_id AS document_id, d.paper_id AS paper_id
                FROM document_indices i JOIN documents d ON d.id = i.document_id
                WHERE i.id = ?
                """,
                (str(index_id),),
            ).fetchone()
        if row is None:
            return None
        return _uuid(row["document_id"]), _uuid(row["paper_id"])

    # ------------------------------------------------------------------
    # topics
    # ------------------------------------------------------------------
    def save_topic(self, topic: TopicRead) -> TopicRead:
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO topics (
                    id, title, goal, paper_ids_json, scope_json, plan_json,
                    plan_revision, report_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title = excluded.title,
                    goal = excluded.goal,
                    paper_ids_json = excluded.paper_ids_json,
                    scope_json = excluded.scope_json,
                    plan_json = excluded.plan_json,
                    plan_revision = excluded.plan_revision,
                    report_id = excluded.report_id,
                    updated_at = excluded.updated_at
                """,
                (
                    str(topic.id),
                    topic.title,
                    topic.goal,
                    json.dumps([str(value) for value in topic.paper_ids]),
                    topic.scope_json(),
                    topic.plan.model_dump_json() if topic.plan else None,
                    topic.plan_revision,
                    str(topic.report_id) if topic.report_id else None,
                    topic.created_at.isoformat(),
                    topic.updated_at.isoformat(),
                ),
            )
        return topic

    def topic(self, topic_id: UUID) -> TopicRead | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM topics WHERE id = ?", (str(topic_id),)).fetchone()
        return self._topic_from_row(row) if row else None

    def topics(self) -> list[TopicRead]:
        with self.connect() as connection:
            rows = connection.execute("SELECT * FROM topics ORDER BY updated_at DESC").fetchall()
        return [self._topic_from_row(row) for row in rows]

    @staticmethod
    def _topic_from_row(row: sqlite3.Row) -> TopicRead:
        return TopicRead(
            id=_uuid(row["id"]),
            title=row["title"],
            goal=row["goal"],
            paper_ids=[_uuid(value) for value in json.loads(row["paper_ids_json"])],
            scope=[DocumentScope.model_validate(item) for item in json.loads(row["scope_json"])],
            plan=ResearchPlan.model_validate_json(row["plan_json"]) if row["plan_json"] else None,
            plan_revision=max(1, row["plan_revision"]),
            report_id=_uuid(row["report_id"]) if row["report_id"] else None,
            created_at=_parse_iso(row["created_at"]) or utcnow(),
            updated_at=_parse_iso(row["updated_at"]) or utcnow(),
        )

    # ------------------------------------------------------------------
    # conversations
    # ------------------------------------------------------------------
    def save_conversation(self, conversation: ConversationRead) -> ConversationRead:
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO conversations (id, topic_id, scope_json, created_at) VALUES (?, ?, ?, ?)",
                (
                    str(conversation.id),
                    str(conversation.topic_id) if conversation.topic_id else None,
                    conversation.scope_json(),
                    conversation.created_at.isoformat(),
                ),
            )
        return conversation

    def conversation(self, conversation_id: UUID) -> ConversationRead | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM conversations WHERE id = ?", (str(conversation_id),)
            ).fetchone()
        if row is None:
            return None
        return ConversationRead(
            id=_uuid(row["id"]),
            topic_id=_uuid(row["topic_id"]) if row["topic_id"] else None,
            scope=[DocumentScope.model_validate(item) for item in json.loads(row["scope_json"])],
            created_at=_parse_iso(row["created_at"]) or utcnow(),
        )

    def append_message(self, message: MessageRead) -> MessageRead:
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO messages (id, conversation_id, role, question, answer_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    str(message.id),
                    str(message.conversation_id),
                    message.role,
                    message.question,
                    message.answer.model_dump_json() if message.answer else None,
                    message.created_at.isoformat(),
                ),
            )
        return message

    def messages(self, conversation_id: UUID) -> list[MessageRead]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at, id",
                (str(conversation_id),),
            ).fetchall()
        return [
            MessageRead(
                id=_uuid(row["id"]),
                conversation_id=_uuid(row["conversation_id"]),
                role=row["role"],
                question=row["question"],
                answer=EvidenceAnswer.model_validate_json(row["answer_json"]) if row["answer_json"] else None,
                created_at=_parse_iso(row["created_at"]) or utcnow(),
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # comparisons
    # ------------------------------------------------------------------
    def save_comparison(self, comparison: ComparisonRead) -> ComparisonRead:
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO comparisons (id, topic_id, scope_json, comparison_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    str(comparison.id),
                    str(comparison.topic_id) if comparison.topic_id else None,
                    json.dumps([item.model_dump(mode="json") for item in comparison.scope]),
                    comparison.model_dump_json(),
                    comparison.created_at.isoformat(),
                ),
            )
        return comparison

    def comparison(self, comparison_id: UUID) -> ComparisonRead | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT comparison_json FROM comparisons WHERE id = ?", (str(comparison_id),)
            ).fetchone()
        return ComparisonRead.model_validate_json(row["comparison_json"]) if row else None

    def latest_comparison_for_topic(self, topic_id: UUID) -> ComparisonRead | None:
        with self.connect() as connection:
            row = connection.execute(
                """SELECT comparison_json FROM comparisons
                WHERE topic_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 1""",
                (str(topic_id),),
            ).fetchone()
        return ComparisonRead.model_validate_json(row["comparison_json"]) if row else None

    # ------------------------------------------------------------------
    # jobs and events
    # ------------------------------------------------------------------
    @staticmethod
    def insert_job(connection: sqlite3.Connection, job: ResearchJobRead, input_payload: dict) -> None:
        connection.execute(
            """INSERT INTO research_jobs (id, kind, state, input_json, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (str(job.id), str(job.kind), str(job.state), json.dumps(input_payload),
             job.created_at.isoformat(), job.updated_at.isoformat()),
        )

    def save_job(self, job: ResearchJobRead, *, input_payload: dict | None = None) -> None:
        with self.transaction() as connection:
            if input_payload is not None:
                self.insert_job(connection, job, input_payload)
                return
            connection.execute(
                """
                UPDATE research_jobs SET
                    state = ?, result_json = ?, error_code = ?, stop_reason = ?,
                    budget_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    str(job.state),
                    json.dumps({"id": str(job.result_id)}) if job.result_id else None,
                    job.error_code,
                    job.stop_reason,
                    job.usage.model_dump_json(),
                    job.updated_at.isoformat(),
                    str(job.id),
                ),
            )

    def job_input(self, job_id: UUID) -> dict | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT input_json FROM research_jobs WHERE id = ?", (str(job_id),)
            ).fetchone()
        return json.loads(row["input_json"]) if row else None

    def save_dialog_checkpoint(self, job_id: UUID, checkpoint: dict) -> None:
        """Keep resumable work out of result_json until the job is actually finished."""
        with self.transaction() as connection:
            connection.execute(
                """UPDATE research_jobs SET input_json = json_set(input_json, '$.checkpoint', json(?))
                   WHERE id = ? AND kind = 'DIALOG' AND state = 'RUNNING'""",
                (json.dumps(checkpoint, ensure_ascii=False), str(job_id)),
            )

    def load_result(self, job_id: UUID) -> tuple[str, dict] | None:
        """Return (kind, raw result dict) for a finished job."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT kind, result_json FROM research_jobs WHERE id = ?", (str(job_id),)
            ).fetchone()
        if row is None or not row["result_json"]:
            return None
        try:
            return row["kind"], json.loads(row["result_json"])
        except json.JSONDecodeError:  # pragma: no cover - defensive
            return None

    def save_answer(self, job_id: UUID, answer: EvidenceAnswer) -> None:
        """Persist one validated answer so a report can be rebuilt after a restart."""
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO research_answers (job_id, answer_id, answer_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (str(job_id), str(answer.id), answer.model_dump_json(), utcnow().isoformat()),
            )

    def answers_for_job(self, job_id: UUID) -> list[EvidenceAnswer]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT answer_json FROM research_answers WHERE job_id = ? ORDER BY created_at",
                (str(job_id),),
            ).fetchall()
        return [EvidenceAnswer.model_validate_json(row["answer_json"]) for row in rows]

    def job(self, job_id: UUID) -> ResearchJobRead | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM research_jobs WHERE id = ?", (str(job_id),)).fetchone()
        if row is None:
            return None
        result_id = None
        if row["result_json"]:
            try:
                payload = json.loads(row["result_json"])
            except json.JSONDecodeError:  # pragma: no cover - defensive
                payload = {}
            # Plans and runs have no `id`; only id-bearing results expose a result_id.
            if isinstance(payload, dict) and payload.get("id"):
                result_id = _uuid(payload["id"])
        return ResearchJobRead(
            id=_uuid(row["id"]),
            kind=JobKind(row["kind"]),
            state=JobState(row["state"]),
            result_id=result_id,
            error_code=row["error_code"],
            stop_reason=row["stop_reason"],
            usage=(
                BudgetUsage.model_validate_json(row["budget_json"])
                if row["budget_json"]
                else BudgetUsage()
            ),
            created_at=_parse_iso(row["created_at"]) or utcnow(),
            updated_at=_parse_iso(row["updated_at"]) or utcnow(),
        )

    def append_event(self, job_id: UUID, kind: EventKind, payload: dict) -> ResearchEvent:
        payload = redact_audit(payload)
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT COALESCE(MAX(seq), -1) AS seq FROM research_events WHERE job_id = ?",
                (str(job_id),),
            ).fetchone()
            # Sequence numbers start at 0, so a fresh job's first event is seq 0
            # and `after_seq=-1` means "from the beginning".
            event = ResearchEvent(
                job_id=job_id, seq=int(row["seq"]) + 1, kind=kind, payload=payload, created_at=utcnow()
            )
            connection.execute(
                """
                INSERT INTO research_events (job_id, seq, kind, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    str(job_id),
                    event.seq,
                    str(kind),
                    json.dumps(payload),
                    event.created_at.isoformat(),
                ),
            )
        return event

    def events(self, job_id: UUID, after_seq: int = -1, limit: int = 100) -> list[ResearchEvent]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM research_events WHERE job_id = ? AND seq > ?
                ORDER BY seq LIMIT ?
                """,
                (str(job_id), after_seq, limit),
            ).fetchall()
        return [
            ResearchEvent(
                job_id=_uuid(row["job_id"]),
                seq=row["seq"],
                kind=EventKind(row["kind"]),
                payload=json.loads(row["payload_json"]),
                created_at=_parse_iso(row["created_at"]) or utcnow(),
            )
            for row in rows
        ]

    def finish_job(self, job: ResearchJobRead, *, result: BaseModel | None = None) -> None:
        """Persist the result and the terminal state together."""
        with self.transaction() as connection:
            connection.execute(
                """
                UPDATE research_jobs SET
                    state = ?, result_json = ?, error_code = ?, stop_reason = ?,
                    budget_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    str(job.state),
                    result.model_dump_json() if result is not None else None,
                    job.error_code,
                    job.stop_reason,
                    job.usage.model_dump_json(),
                    job.updated_at.isoformat(),
                    str(job.id),
                ),
            )

    def cancel_requested(self, job_id: UUID) -> bool:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT state FROM research_jobs WHERE id = ?", (str(job_id),)
            ).fetchone()
        return bool(row) and row["state"] == str(JobState.CANCELLED)

    def active_job(self) -> ResearchJobRead | None:
        """The single in-flight job, if any. Enforces one research task per process."""
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT id FROM research_jobs
                WHERE state IN (?, ?)
                ORDER BY created_at LIMIT 1
                """,
                (str(JobState.RUNNING), str(JobState.QUEUED)),
            ).fetchone()
        return self.job(_uuid(row["id"])) if row else None

    def interrupt_stale_jobs(self) -> int:
        """Mark leftover QUEUED/RUNNING jobs INTERRUPTED. Called once at startup."""
        with self.transaction() as connection:
            cursor = connection.execute(
                """
                UPDATE research_jobs SET state = ?, stop_reason = ?, updated_at = ?
                WHERE state IN (?, ?)
                """,
                (
                    str(JobState.INTERRUPTED),
                    "PROCESS_RESTARTED",
                    utcnow().isoformat(),
                    str(JobState.RUNNING),
                    str(JobState.QUEUED),
                ),
            )
            return cursor.rowcount

    def dialog_summary(self, topic_id: UUID) -> tuple[int, str | None]:
        with self.connect() as connection:
            row = connection.execute(
                """SELECT COUNT(*) OVER () AS versions, json_extract(result_json, '$.title') AS title
                   FROM research_jobs WHERE kind = ? AND json_extract(input_json, '$.topic_id') = ?
                   AND result_json IS NOT NULL
                   ORDER BY json_extract(result_json, '$.format') = 'answer', created_at DESC LIMIT 1""",
                (str(JobKind.DIALOG), str(topic_id)),
            ).fetchone()
        return (row["versions"], row["title"]) if row else (0, None)

    def dialog_ids(self, topic_id: UUID) -> list[UUID]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT id FROM research_jobs WHERE kind = ? AND json_extract(input_json, '$.topic_id') = ?
                   ORDER BY created_at, rowid""",
                (str(JobKind.DIALOG), str(topic_id)),
            ).fetchall()
        return [_uuid(row["id"]) for row in rows]

    def latest_job_for_topic(
        self, topic_id: UUID, kind: JobKind | None = None
    ) -> ResearchJobRead | None:
        """The most recent job for a topic, optionally filtered by kind."""
        sql = """
            SELECT id FROM research_jobs
            WHERE json_extract(input_json, '$.topic_id') = ?
        """
        parameters: list[object] = [str(topic_id)]
        if kind is not None:
            sql += " AND kind = ?"
            parameters.append(str(kind))
        sql += " ORDER BY created_at DESC LIMIT 1"
        with self.connect() as connection:
            row = connection.execute(sql, parameters).fetchone()
        return self.job(_uuid(row["id"])) if row else None

    def latest_report_for_topic(self, topic_id: UUID) -> UUID | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT id FROM reports WHERE topic_id = ? ORDER BY created_at DESC LIMIT 1",
                (str(topic_id),),
            ).fetchone()
        return _uuid(row["id"]) if row else None

    # ------------------------------------------------------------------
    # notes and reports
    # ------------------------------------------------------------------
    def manuscript(self, topic_id: UUID, job_id: UUID | None, revision: int | None) -> Manuscript | None:
        with self.connect() as connection:
            row = connection.execute(
                """SELECT payload FROM manuscripts WHERE topic_id=? AND source_id=?
                   AND (? IS NULL OR revision=?) ORDER BY revision DESC LIMIT 1""",
                (str(topic_id), str(job_id or ""), revision, revision),
            ).fetchone()
        return Manuscript.model_validate_json(row["payload"]) if row else None

    def save_manuscript(self, topic_id: UUID, job_id: UUID | None, draft: Manuscript) -> Manuscript | None:
        key = (str(topic_id), str(job_id or ""))
        with self.transaction() as connection:
            revision = connection.execute(
                "SELECT COALESCE(MAX(revision), 0) FROM manuscripts WHERE topic_id=? AND source_id=?", key
            ).fetchone()[0]
            if revision != draft.revision:
                return None
            saved = draft.model_copy(update={"revision": revision + 1, "updated_at": utcnow()})
            connection.execute(
                "INSERT INTO manuscripts(topic_id,source_id,revision,payload) VALUES (?,?,?,?)",
                (*key, saved.revision, saved.model_dump_json()),
            )
        return saved

    def save_note(self, note: NoteRead) -> NoteRead:
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO notes (id, topic_id, text, citations_json, origin, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    text = excluded.text,
                    citations_json = excluded.citations_json,
                    updated_at = excluded.updated_at
                """,
                (
                    str(note.id),
                    str(note.topic_id),
                    note.text,
                    json.dumps([item.model_dump(mode="json") for item in note.citations]),
                    note.origin,
                    note.created_at.isoformat(),
                    note.updated_at.isoformat(),
                ),
            )
        return note

    def note(self, note_id: UUID) -> NoteRead | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM notes WHERE id = ?", (str(note_id),)).fetchone()
        if row is None:
            return None
        return NoteRead(
            id=_uuid(row["id"]),
            topic_id=_uuid(row["topic_id"]),
            text=row["text"],
            citations=[Citation.model_validate(item) for item in json.loads(row["citations_json"])],
            origin=row["origin"],
            created_at=_parse_iso(row["created_at"]) or utcnow(),
            updated_at=_parse_iso(row["updated_at"]) or utcnow(),
        )

    def notes(self, topic_id: UUID) -> list[NoteRead]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT id FROM notes WHERE topic_id = ? ORDER BY created_at", (str(topic_id),)
            ).fetchall()
        return [note for note in (self.note(_uuid(row["id"])) for row in rows) if note]

    def delete_note(self, note_id: UUID) -> bool:
        with self.transaction() as connection:
            cursor = connection.execute("DELETE FROM notes WHERE id = ?", (str(note_id),))
            return cursor.rowcount > 0

    def save_report(self, report: ReportRead) -> ReportRead:
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO reports (id, topic_id, job_id, scope_json, report_json, markdown, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(report.id),
                    str(report.topic_id),
                    str(report.job_id) if report.job_id else None,
                    json.dumps([item.model_dump(mode="json") for item in report.scope]),
                    report.model_dump_json(),
                    report.markdown,
                    report.created_at.isoformat(),
                ),
            )
        return report

    def report(self, report_id: UUID) -> ReportRead | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT report_json FROM reports WHERE id = ?", (str(report_id),)
            ).fetchone()
        return ReportRead.model_validate_json(row["report_json"]) if row else None

    # ------------------------------------------------------------------
    # research state (controller checkpoints)
    # ------------------------------------------------------------------
    def save_state(self, state: ResearchState) -> None:
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO research_jobs (
                    id, kind, state, input_json, result_json, budget_json,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    input_json = excluded.input_json,
                    result_json = excluded.result_json,
                    state = excluded.state,
                    updated_at = excluded.updated_at
                """,
                (
                    str(state.job_id),
                    str(JobKind.RESEARCH),
                    str(JobState.RUNNING),
                    json.dumps({"topic_id": str(state.topic_id), "state": state.model_dump(mode="json")}),
                    None,
                    state.usage.model_dump_json(),
                    utcnow().isoformat(),
                    utcnow().isoformat(),
                ),
            )

    def load_state(self, job_id: UUID) -> ResearchState | None:
        payload = self.job_input(job_id)
        if not payload or "state" not in payload:
            return None
        return ResearchState.model_validate(payload["state"])
