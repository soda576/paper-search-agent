"""PDF import, parsing and full ingest.

Reuses the reference snapshot's `ingest_pdf` shape (parse pages, chunk, embed,
store) while enforcing this project's document versioning, page-count limits and
staging→active index switch. See docs/research/reuse-log.md.
"""

import os
import tempfile
from pathlib import Path
from uuid import UUID, uuid4

from paper_search.research.budget import JobContext
from paper_search.research.chunking import (
    DocumentPageLimitExceeded,
    DocumentParseError,
    DocumentTooLarge,
    chunk_pages,
    document_hash,
    extract_pages,
    page_has_usable_text,
)
from paper_search.research.index import PersistentIndex
from paper_search.research.models import DocumentRead, DocumentStatus, PageText, utcnow
from paper_search.research.providers import ProviderFailed
from paper_search.research.repository import ResearchRepository

MAX_PDF_BYTES = 20 * 1024 * 1024


class DocumentConflict(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class DocumentService:
    def __init__(self, repository: ResearchRepository, storage_dir: Path) -> None:
        self.repository = repository
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # import
    # ------------------------------------------------------------------
    def import_pdf(
        self, paper_id: UUID, data: bytes, original_name: str, *, max_bytes: int = MAX_PDF_BYTES
    ) -> DocumentRead:
        """Validate and store the bytes. Indexing runs as a separate job."""
        if self.repository.paper(paper_id) is None:
            raise LookupError(f"unknown research paper {paper_id}")
        if not data:
            raise DocumentParseError("PDF_EMPTY")
        if len(data) > max_bytes:
            raise DocumentTooLarge("PDF_TOO_LARGE")

        version_hash = document_hash(data)
        # Same paper + same bytes reuses the existing document rather than
        # creating a second copy.
        for existing in self.repository.documents_for_paper(paper_id):
            if existing.version_hash == version_hash:
                return existing

        document_id = uuid4()
        path = self.storage_dir / f"{document_id}.pdf"
        self._atomic_write(path, data)
        document = DocumentRead(
            id=document_id,
            paper_id=paper_id,
            version_hash=version_hash,
            original_name=original_name or f"{document_id}.pdf",
            status=DocumentStatus.UPLOADED,
            file_path=str(path),
            created_at=utcnow(),
        )
        return self.repository.save_document(document)

    @staticmethod
    def _atomic_write(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(dir=path.parent, prefix=".import-")
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(data)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def document_bytes(self, document_id: UUID) -> bytes | None:
        path = self.repository.document_file_path(document_id)
        if not path:
            return None
        file = Path(path)
        return file.read_bytes() if file.is_file() else None

    # ------------------------------------------------------------------
    # parsing
    # ------------------------------------------------------------------
    def parse_document(self, document_id: UUID) -> list[PageText]:
        document = self.repository.document(document_id)
        if document is None:
            raise LookupError(f"unknown document {document_id}")
        stored = self.repository.pages(document_id)
        if stored:
            return stored
        data = self.document_bytes(document_id)
        if data is None:
            raise DocumentParseError("PDF_FILE_MISSING")
        pages = extract_pages(data)
        self.repository.save_pages(document_id, pages)
        return pages

    # ------------------------------------------------------------------
    # ingest
    # ------------------------------------------------------------------
    async def ingest(
        self, document_id: UUID, ctx: JobContext, index: PersistentIndex
    ) -> DocumentRead:
        """Parse, chunk, embed and atomically activate an index."""
        if self.repository.document(document_id) is None:
            raise LookupError(f"unknown document {document_id}")
        ctx.check_cancelled()
        self.repository.update_document(document_id, status=DocumentStatus.PARSING)

        try:
            pages = self.parse_document(document_id)
        except (DocumentTooLarge, DocumentPageLimitExceeded, DocumentParseError) as error:
            code = str(error.args[0]) if error.args else "PDF_CORRUPT"
            return self.repository.update_document(
                document_id, status=DocumentStatus.FAILED, error_code=code
            )

        page_count = len(pages)
        if not page_has_usable_text(pages):
            # A scanned PDF has no text layer. Report that instead of pretending
            # the document was read.
            return self.repository.update_document(
                document_id,
                status=DocumentStatus.NEEDS_VISION,
                error_code="NO_TEXT_LAYER",
                page_count=page_count,
            )

        self.repository.update_document(
            document_id, status=DocumentStatus.INDEXING, page_count=page_count
        )
        staging = index.prepare(document_id)
        try:
            chunks = chunk_pages(pages, staging.id)
            if not chunks:
                return self.repository.update_document(
                    document_id,
                    status=DocumentStatus.NEEDS_VISION,
                    error_code="NO_TEXT_LAYER",
                    page_count=page_count,
                )
            ctx.check_cancelled()
            batch = (
                await index.embeddings.embed([chunk.text for chunk in chunks], ctx)
                if index.embeddings
                else None
            )
            index.store(staging.id, chunks, batch)
            index.activate(document_id, staging.id)
        except ProviderFailed as error:
            index.abort(staging.id)
            current = self.repository.document(document_id)
            # A rebuild failure must not destroy the previously usable index.
            status = (
                DocumentStatus.READY
                if current is not None and current.active_index_id is not None
                else DocumentStatus.FAILED
            )
            return self.repository.update_document(
                document_id, status=status, error_code=error.code, page_count=page_count
            )
        return self.repository.update_document(
            document_id,
            status=DocumentStatus.READY,
            error_code=None,
            page_count=page_count,
            active_index_id=staging.id,
        )

    def mark_failed(self, document_id: UUID, code: str) -> DocumentRead:
        return self.repository.update_document(
            document_id, status=DocumentStatus.FAILED, error_code=code
        )

    def archive(self, document_id: UUID) -> DocumentRead:
        return self.repository.update_document(document_id, status=DocumentStatus.ARCHIVED)
