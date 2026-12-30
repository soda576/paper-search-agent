"""Read a paper already in the catalog. Never fetch a user/model supplied URL."""

import asyncio
import re
import unicodedata

import httpx

from paper_search.models import PaperCandidate
from paper_search.research.budget import JobContext
from paper_search.research.chunking import PARSER_VERSION, extract_pages, page_has_usable_text
from paper_search.research.documents import DocumentService
from paper_search.research.index import PersistentIndex
from paper_search.research.models import DocumentRead, DocumentStatus, ResearchPaper

_ARXIV = r"(?:\d{4}\.\d{4,5}|[a-zA-Z.-]+/\d{7})(?:v\d+)?"
_ACL = r"[A-Za-z0-9]+(?:[.-][A-Za-z0-9]+)+"
MAX_OPEN_PDF_BYTES = 64 * 1024 * 1024


def public_pdf(candidate: PaperCandidate) -> str | None:
    """Reconstruct a canonical HTTPS URL only from supported paper identifiers."""
    if re.fullmatch(_ARXIV, candidate.arxiv_id or ""):
        return f"https://arxiv.org/pdf/{candidate.arxiv_id}"
    if doi := re.fullmatch(rf"10\.48550/arxiv\.({_ARXIV})", candidate.doi or "", re.I):
        return f"https://arxiv.org/pdf/{doi[1]}"
    if acl := re.fullmatch(rf"10\.18653/v1/({_ACL})", candidate.doi or "", re.I):
        return f"https://aclanthology.org/{acl[1]}.pdf"
    for url in (candidate.landing_url or "", candidate.source_url):
        if preprint := re.fullmatch(rf"https://arxiv\.org/(?:abs|pdf)/({_ARXIV})(?:\.pdf)?", url):
            return f"https://arxiv.org/pdf/{preprint[1]}"
        if acl := re.fullmatch(rf"https://aclanthology\.org/({_ACL}?)(?:/|\.pdf)?", url):
            return f"https://aclanthology.org/{acl[1]}.pdf"
        if review := re.fullmatch(r"https://openreview\.net/(?:forum|pdf)\?id=([\w-]+)", url):
            return f"https://openreview.net/pdf?id={review[1]}"
        if mlr := re.fullmatch(r"https://proceedings\.mlr\.press/(v\d+)/([\w-]+)\.html", url):
            return f"https://proceedings.mlr.press/{mlr[1]}/{mlr[2]}/{mlr[2]}.pdf"
    return None


def _compact(text: str) -> str:
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", text).casefold())


def _same_paper(candidate: PaperCandidate, first: str) -> bool:
    title = re.sub(rf"^\[(?:arXiv:)?{_ARXIV}\]\s*", "", candidate.title)
    if len(_compact(title)) >= 6 and _compact(title) in _compact(first[:3500]):
        return True
    # A preprint and the published paper may have different titles. Check the
    # stamped identifier, two complete author names and distinctive title words.
    arxiv = candidate.arxiv_id
    if not arxiv or not re.search(rf"\barXiv:\s*{re.escape(arxiv)}(?:v\d+)?\b", first, re.I):
        return False
    front = _compact(first[:1250])
    authors = {_compact(a) for a in candidate.authors}
    if sum(len(name) >= 5 and name in front for name in authors) < 2:
        return False
    words = set(re.findall("[a-z]{4,}", title.casefold())) - {"with", "from", "using"}
    header = _compact(first[:280])
    return len(words) >= 3 and sum(w in header for w in words) >= .65 * len(words)


class OpenPapers:
    def __init__(self, documents: DocumentService, transport=None):
        self.documents = documents
        self.repository = documents.repository
        self.transport = transport
        self.index = PersistentIndex(self.repository, None, parser_version=PARSER_VERSION)
        self.slots = asyncio.Semaphore(3)

    async def _download(self, url: str, ctx: JobContext) -> bytes:
        data = bytearray()
        async with ctx.time_limit(), self.slots, httpx.AsyncClient(
            transport=self.transport, timeout=httpx.Timeout(30, connect=10), follow_redirects=False
        ) as client:
            ctx.require_time()
            ctx.ledger.settle(ctx.ledger.reserve_http())
            try:
                async with asyncio.timeout(60), client.stream("GET", url) as response:
                    response.raise_for_status()
                    size = response.headers.get("content-length", "")
                    if size.isdecimal() and int(size) > MAX_OPEN_PDF_BYTES:
                        raise ValueError("PDF_TOO_LARGE")
                    async for part in response.aiter_bytes(65536):
                        ctx.require_time()
                        if len(data) + len(part) > MAX_OPEN_PDF_BYTES:
                            raise ValueError("PDF_TOO_LARGE")
                        data.extend(part)
            except httpx.HTTPStatusError as exc:
                raise ValueError(f"PDF_HTTP_{exc.response.status_code}") from exc
            except (TimeoutError, httpx.TimeoutException) as exc:
                raise ValueError("PDF_TIMEOUT") from exc
            except httpx.HTTPError as exc:
                raise ValueError("PDF_NETWORK") from exc
        if not data.startswith(b"%PDF-"):
            raise ValueError("PDF_INVALID")
        return bytes(data)

    async def read(self, paper: ResearchPaper, ctx: JobContext) -> DocumentRead:
        ctx.require_time()
        for doc in self.repository.documents_for_paper(paper.id):
            if doc.status == DocumentStatus.READY and doc.active_index_id:
                return doc
        url = public_pdf(paper.candidate)
        if not url:
            raise ValueError("PDF_NO_OPEN_LINK")
        data = await self._download(url, ctx)
        pages = await asyncio.to_thread(extract_pages, data, max_bytes=MAX_OPEN_PDF_BYTES)
        ctx.require_time()
        if not page_has_usable_text(pages):
            raise ValueError("PDF_NO_TEXT")
        if not _same_paper(paper.candidate, pages[0].normalized_text):
            raise ValueError("PDF_TITLE_MISMATCH")
        doc = self.documents.import_pdf(paper.id, data, f"{paper.id}.pdf", max_bytes=MAX_OPEN_PDF_BYTES)
        if doc.status == DocumentStatus.ARCHIVED:
            raise ValueError("PDF_ARCHIVED")
        self.repository.save_pages(doc.id, pages)
        # No external embedding request is required to read or cite this document.
        doc = await self.documents.ingest(doc.id, ctx, self.index)
        if doc.status != DocumentStatus.READY:
            raise ValueError("PDF_INDEX_FAILED")
        return doc
