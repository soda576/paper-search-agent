"""Per-page PDF extraction and page-local chunking.

Adapted from `rag_tutorials/agentic_typed_rag_pydanticai/rag.py` in the pinned
Typed Agentic RAG snapshot (commit 4bf51ab, Apache-2.0). Reused: the per-page
extraction loop and the deterministic overlap advance. Changed for this project:

* chunks live inside a single page and carry real character spans, so a citation
  can be checked against `document_pages.normalized_text`;
* empty pages keep their page number instead of being dropped;
* size / page-count / encryption / corruption checks happen before any write;
* the word-window splitter (180 words / 30 words) is replaced by a character
  window (1200 chars / 150 chars overlap) because word offsets cannot be used
  as character spans.

See docs/research/reuse-log.md.
"""

import hashlib
import io
import re
import unicodedata
from uuid import UUID

from paper_search.research.models import PageText, ParseQuality, TextChunk

PARSER_VERSION = "pypdf-pages-v1"

MAX_PDF_BYTES = 20 * 1024 * 1024
MAX_PDF_PAGES = 120
CHUNK_TARGET_CHARS = 1200
CHUNK_OVERLAP_CHARS = 150

# Below this many non-whitespace characters a page counts as scanned/image-only.
LOW_TEXT_THRESHOLD = 24

_WHITESPACE = re.compile(r"[ \t　]+")
_BLANK_LINES = re.compile(r"\n{3,}")


class DocumentTooLarge(ValueError):
    pass


class DocumentPageLimitExceeded(ValueError):
    pass


class DocumentParseError(ValueError):
    pass


def normalize_page_text(text: str) -> str:
    """NFC + whitespace normalisation only.

    Case and mathematical symbols are preserved so that quoted spans stay
    comparable with the source page.
    """
    normalized = unicodedata.normalize("NFC", text or "")
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = "\n".join(_WHITESPACE.sub(" ", line).strip() for line in normalized.split("\n"))
    return _BLANK_LINES.sub("\n\n", normalized).strip()


def _quality(text: str) -> ParseQuality:
    stripped = text.strip()
    if not stripped:
        return ParseQuality.EMPTY
    non_space = len(re.sub(r"\s+", "", stripped))
    return ParseQuality.TEXT if non_space >= LOW_TEXT_THRESHOLD else ParseQuality.LOW_TEXT


def extract_pages(data: bytes, *, max_bytes: int = MAX_PDF_BYTES) -> list[PageText]:
    """Extract text page by page, keeping page numbers for every page.

    Raises DocumentTooLarge / DocumentPageLimitExceeded / DocumentParseError so
    that the caller can report a specific reason instead of a fake success.
    """
    if len(data) > max_bytes:
        raise DocumentTooLarge("PDF_TOO_LARGE")
    if not data:
        raise DocumentParseError("PDF_EMPTY")

    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                # An empty user password is common for publisher PDFs.
                if reader.decrypt("") == 0:
                    raise DocumentParseError("PDF_ENCRYPTED")
            except DocumentParseError:
                raise
            except Exception as error:  # pragma: no cover - depends on pypdf internals
                raise DocumentParseError("PDF_ENCRYPTED") from error
        raw_pages = list(reader.pages)
    except DocumentParseError:
        raise
    except (PdfReadError, ValueError, OSError, KeyError, TypeError, IndexError) as error:
        raise DocumentParseError("PDF_CORRUPT") from error

    if not raw_pages:
        raise DocumentParseError("PDF_NO_PAGES")
    if len(raw_pages) > MAX_PDF_PAGES:
        raise DocumentPageLimitExceeded("PDF_TOO_MANY_PAGES")

    pages: list[PageText] = []
    for number, page in enumerate(raw_pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:
            raw = ""
        pages.append(
            PageText(
                page=number,
                raw_text=raw,
                normalized_text=normalize_page_text(raw),
                parse_quality=_quality(raw),
            )
        )
    return pages


def chunk_id_for(index_id: UUID, page: int, ordinal: int, text: str) -> str:
    """Deterministic id so a retried build keeps the same chunk identity."""
    digest = hashlib.sha256()
    digest.update(str(index_id).encode("utf-8"))
    digest.update(f"|{page}|{ordinal}|".encode())
    digest.update(text.encode("utf-8"))
    return digest.hexdigest()


def _section_hint(text: str) -> str | None:
    """Best-effort section label from a leading heading-like line."""
    for line in text.split("\n", 1)[0].split("\n"):
        candidate = line.strip()
        if 2 <= len(candidate) <= 80 and not candidate.endswith((".", ",", ";")):
            return candidate[:80]
    return None


def chunk_page(index_id: UUID, page: PageText) -> list[TextChunk]:
    """Split one page into overlapping character windows with real spans.

    Unlike the reference implementation this never merges pages, so every span is
    directly comparable with that page's normalized text.
    """
    text = page.normalized_text
    if not text:
        return []
    chunks: list[TextChunk] = []
    step = CHUNK_TARGET_CHARS - CHUNK_OVERLAP_CHARS
    position = 0
    ordinal = 0
    while position < len(text):
        window = text[position : position + CHUNK_TARGET_CHARS]
        if not window:
            break
        start, end = position, position + len(window)
        chunks.append(
            TextChunk(
                id=chunk_id_for(index_id, page.page, ordinal, window),
                index_id=index_id,
                page=page.page,
                ordinal=ordinal,
                text=window,
                span_start=start,
                span_end=end,
                section=_section_hint(window),
            )
        )
        ordinal += 1
        if end >= len(text):
            break
        position += step
    return chunks


def chunk_pages(pages: list[PageText], index_id: UUID) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    for page in pages:
        if page.parse_quality in (ParseQuality.EMPTY,):
            continue
        chunks.extend(chunk_page(index_id, page))
    return chunks


def page_has_usable_text(pages: list[PageText]) -> bool:
    return any(page.parse_quality is ParseQuality.TEXT for page in pages)


def document_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
