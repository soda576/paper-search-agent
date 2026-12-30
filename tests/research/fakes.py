"""Deterministic fixtures for the full-text research stack.

The PDFs here are generated locally by pypdf-free plain PDF writing, so the tests
never depend on downloaded files. Each fixture has a known page layout and known
verbatim quotes; `expected.json` records them.

Fixture roles (from task N02):

* ``a.pdf``       two text pages — method on page 1, results on page 2
* ``b.pdf``       same question, different experimental setting
* ``c.pdf``       one blank/image-only page — no text layer
* ``d.pdf``       corrupted bytes
* ``a_v2.pdf``    A with a changed results section (new document version)

Fake providers never touch the network. `ForbiddenCallError` is raised if a test
accidentally triggers a real model call.
"""

import io
import json
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID, uuid4

from paper_search.models import (
    EvidenceLevel,
    PaperCandidate,
    PaperProvenance,
)
from paper_search.research.models import (
    EmbeddingBatch,
    JobState,
    ModelUsage,
)
from paper_search.research.providers import ProviderFailed

FIXTURE_DIR = Path(__file__).parent / "data"

# Verbatim strings the tests assert on. These are the unwrapped sentences: PDF
# extraction introduces line breaks, and citation validation collapses whitespace
# before comparing, so the quote matches the page text exactly.
A_PAGE1_METHOD = "We design a retrieval module that explicitly optimizes for evidence grounding."
A_PAGE2_RESULT = "On the NQ benchmark our system reaches 41.2 EM, above the 38.5 EM baseline."
B_PAGE2_RESULT = "On the HotpotQA benchmark our system reaches 29.4 EM under a different setting."
B_PAGE2_SETTING = "We evaluate on HotpotQA with a distractor setting and 8 retrieved passages."
A_V2_PAGE2_RESULT = "On the NQ benchmark our system reaches 46.8 EM after the revised decoding stage."
OUT_OF_SCOPE_MARKER = "This sentence belongs to a document outside the requested scope."


# ----------------------------------------------------------------------
# minimal PDF writer
# ----------------------------------------------------------------------
def _escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def _content_stream(lines: list[str]) -> bytes:
    body = ["BT", "/F1 11 Tf", "12 TL", "56 760 Td"]
    for line in lines:
        body.append(f"({_escape(line)}) Tj")
        body.append("T*")
    body.append("ET")
    return "\n".join(body).encode("latin-1", errors="replace")


def write_pdf(pages: list[list[str]], *, blank: bool = False) -> bytes:
    """Build a small valid PDF with one text block per page."""
    if blank:
        pages = [[] for _ in pages] or [[]]
    objects: list[bytes] = []

    def add(payload: bytes) -> int:
        objects.append(payload)
        return len(objects)

    font_id = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids: list[int] = []
    content_ids: list[int] = []
    for lines in pages:
        stream = _content_stream(lines)
        compressed = zlib.compress(stream)
        content_ids.append(
            add(
                b"<< /Length "
                + str(len(compressed)).encode()
                + b" /Filter /FlateDecode >>\nstream\n"
                + compressed
                + b"\nendstream"
            )
        )
    pages_id = len(objects) + len(pages) + 1
    for content_id in content_ids:
        page_ids.append(
            add(
                (
                    f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>"
                ).encode()
            )
        )
    kids = " ".join(f"{value} 0 R" for value in page_ids)
    actual_pages_id = add(
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode()
    )
    catalog_id = add(f"<< /Type /Catalog /Pages {actual_pages_id} 0 R >>".encode())
    if actual_pages_id != pages_id:  # pragma: no cover - layout is fixed above
        raise AssertionError("page tree id drifted")

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = []
    for number, payload in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{number} 0 obj\n".encode())
        out.write(payload)
        out.write(b"\nendobj\n")
    xref_at = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n".encode())
    out.write(b"0000000000 65535 f \n")
    for offset in offsets:
        out.write(f"{offset:010d} 00000 n \n".encode())
    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_at}\n%%EOF\n"
    )
    out.write(trailer.encode())
    return out.getvalue()


def _wrap(text: str, width: int = 78) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > width and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def build_fixture_pdfs() -> dict[str, bytes]:
    """Create (and cache on disk) the deterministic fixture PDFs."""
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    built: dict[str, bytes] = {
        "a.pdf": write_pdf(
            [
                _wrap(
                    "Evidence-Constrained Retrieval for Grounded Answers. "
                    + A_PAGE1_METHOD
                    + " Given a user query we retrieve a set of relevant documents and rank "
                    "them using a cross-encoder trained on query-evidence pairs."
                ),
                _wrap(
                    "Experiments. " + A_PAGE2_RESULT + " The reranker is constrained to "
                    "verify passages that contain verifiable and specific evidence rather "
                    "than generic topical content."
                ),
            ]
        ),
        "b.pdf": write_pdf(
            [
                _wrap(
                    "Selective Answering with Retrieval Evidence. We evaluate on multiple "
                    "benchmarks and compare against several baselines under a fixed budget."
                ),
                _wrap(B_PAGE2_SETTING + " " + B_PAGE2_RESULT),
            ]
        ),
        "c.pdf": write_pdf([[""]], blank=True),
        "d.pdf": b"%PDF-1.4\nthis file is truncated and cannot be parsed",
        "a_v2.pdf": write_pdf(
            [
                _wrap(
                    "Evidence-Constrained Retrieval for Grounded Answers. "
                    + A_PAGE1_METHOD
                    + " Given a user query we retrieve a set of relevant documents and rank "
                    "them using a cross-encoder trained on query-evidence pairs."
                ),
                _wrap(
                    "Experiments. " + A_V2_PAGE2_RESULT + " The reranker is constrained to "
                    "verify passages that contain verifiable and specific evidence."
                ),
            ]
        ),
        "out_of_scope.pdf": write_pdf(
            [_wrap(OUT_OF_SCOPE_MARKER + " It discusses an unrelated topic entirely.")]
        ),
    }
    for name, data in built.items():
        (FIXTURE_DIR / name).write_bytes(data)
    expected = {
        "a.pdf": {"pages": 2, "quotes": {"1": [A_PAGE1_METHOD], "2": [A_PAGE2_RESULT]}},
        "b.pdf": {"pages": 2, "quotes": {"1": [], "2": [B_PAGE2_RESULT, B_PAGE2_SETTING]}},
        "c.pdf": {"pages": 1, "quotes": {"1": []}},
        "d.pdf": {"pages": 0, "quotes": {}},
        "a_v2.pdf": {"pages": 2, "quotes": {"1": [A_PAGE1_METHOD], "2": [A_V2_PAGE2_RESULT]}},
        "out_of_scope.pdf": {"pages": 1, "quotes": {"1": [OUT_OF_SCOPE_MARKER]}},
    }
    (FIXTURE_DIR / "expected.json").write_text(
        json.dumps(expected, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return built


def fixture_pdf(name: str) -> bytes:
    """Read one fixture PDF, building the set on first use."""
    path = FIXTURE_DIR / name
    if not path.is_file():
        build_fixture_pdfs()
    return path.read_bytes()


def fixture_metadata() -> dict:
    fixture_pdf("a.pdf")  # ensure expected.json exists
    return json.loads((FIXTURE_DIR / "expected.json").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------
# papers
# ----------------------------------------------------------------------
def fixture_paper(title: str, doi: str | None = None, year: int = 2025) -> PaperCandidate:
    now = fixture_now()
    return PaperCandidate(
        id=uuid4(),
        doi=doi,
        title=title,
        authors=("Test Fixture Author",),
        year=year,
        venue="Fixture Venue",
        abstract="Fixture abstract used only by deterministic tests.",
        source_url=f"https://example.org/{abs(hash(title)) % 10**8}",
        evidence_level=EvidenceLevel.ABSTRACT,
        provenance=[
            PaperProvenance(
                provider="fixture",
                provider_work_id=title,
                source_url="https://example.org/fixture",
                query_id="fixture-query",
                provider_rank=1,
                retrieved_at=now,
            )
        ],
    )


def fixture_now():
    from datetime import UTC, datetime

    return datetime(2026, 1, 1, tzinfo=UTC)


def fixture_papers() -> dict[str, PaperCandidate]:
    return {
        "a": fixture_paper("Evidence-Constrained Retrieval for Grounded Answers", "10.1000/a"),
        "b": fixture_paper("Selective Answering with Retrieval Evidence", "10.1000/b"),
        "c": fixture_paper("Verifying Claims in Retrieved Context", "10.1000/c"),
    }


# ----------------------------------------------------------------------
# fake providers
# ----------------------------------------------------------------------
class ForbiddenCallError(AssertionError):
    """Raised when a test triggers a model call it did not script."""


@dataclass
class FakeEmbeddingProvider:
    """Deterministic offline embeddings. Not a semantic model."""

    dimension: int = 64
    name: str = "fake-embedding"
    calls: list[list[str]] = field(default_factory=list)

    def fingerprint(self) -> str:
        return f"{self.name}@{self.dimension}"

    def _vector(self, text: str) -> list[float]:
        import hashlib
        import re

        # Match the latin word pattern plus CJK characters, so a Chinese query
        # produces a non-zero vector instead of failing like an all-Latin regex.
        tokens = re.findall(r"[a-z0-9]+|[一-鿿]", text.casefold())
        vector = [0.0] * self.dimension
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            vector[int.from_bytes(digest, "big") % self.dimension] += (
                1.0 if digest[0] & 1 else -1.0
            )
        norm = sum(value * value for value in vector) ** 0.5
        return [value / norm for value in vector] if norm else vector

    async def embed(self, texts: list[str], ctx) -> EmbeddingBatch:
        self.calls.append(list(texts))
        return EmbeddingBatch(
            vectors=[self._vector(text) for text in texts],
            model=self.name,
            dimension=self.dimension,
            usage=ModelUsage(
                input_tokens=sum(len(text) // 4 for text in texts),
                output_tokens=0,
                estimated=True,
            ),
        )


@dataclass
class ScriptedResearchModel:
    """Returns pre-scripted structured outputs and fails when exhausted."""

    outputs: list[object]
    usages: list[ModelUsage] | None = None
    calls: list[list[dict]] = field(default_factory=list)
    name: str = "scripted-model"

    async def generate(self, messages: list[dict], output_schema, ctx, *, use_held: bool = False):
        from paper_search.research.budget import ReservationKind

        self.calls.append(list(messages))
        if not self.outputs:
            raise ForbiddenCallError(
                "ScriptedResearchModel ran out of scripted outputs; "
                "an unexpected extra model call was attempted"
            )
        output = self.outputs.pop(0)
        reservation = ctx.ledger.reserve(
            ReservationKind.MODEL,
            input_estimate=len(str(messages)) * 4,
            max_output_tokens=256,
            use_held=use_held,
        )
        usage = (
            self.usages.pop(0)
            if self.usages
            else ModelUsage(input_tokens=32, output_tokens=16, estimated=False)
        )
        ctx.ledger.settle(reservation, usage)
        from paper_search.research.models import ModelResult

        if isinstance(output, BaseModelError):
            raise ProviderFailed(output.code)
        return ModelResult(output=output, usage=usage)


class BaseModelError(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class FailingEmbeddingProvider:
    """An embedding provider that always fails, to test rebuild safety."""

    name = "failing-embedding"
    dimension = 8

    def fingerprint(self) -> str:
        return "failing-embedding@8"

    async def embed(self, texts: list[str], ctx) -> EmbeddingBatch:
        raise ProviderFailed("EMBEDDING_REQUEST_FAILED", "scripted failure")


@dataclass
class FakeClock:
    """Monotonic clock that advances only when told to."""

    now: float = 0.0
    step: float = 0.0

    def __call__(self) -> float:
        self.now += self.step
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds
        self.step = 0.0


@dataclass
class FakeAcademicSearch:
    """Stands in for the existing SearchController during research tests."""

    results: dict[str, list[PaperCandidate]] = field(default_factory=dict)
    calls: list[str] = field(default_factory=list)

    async def search(self, query: str, limit: int = 10):
        self.calls.append(query)
        return self.results.get(query, [])

    def register(self, query: str, papers: list[PaperCandidate]) -> None:
        self.results[query] = papers


def build_reusable_ledger(budget=None):
    from paper_search.research.budget import BudgetLedger
    from paper_search.research.models import ResearchBudget

    return BudgetLedger(budget or ResearchBudget(), monotonic=FakeClock(step=0.0).__call__)


def job_context(job_id: UUID | None = None, ledger=None, cancel=lambda: False):
    from paper_search.research.budget import JobContext

    ledger = ledger or build_reusable_ledger()
    return JobContext(
        job_id=job_id or uuid4(),
        ledger=ledger,
        deadline=ledger.now() + ledger.budget.max_elapsed_ms / 1000,
        cancel_requested=cancel,
    )


TERMINAL = {
    JobState.COMPLETED,
    JobState.PARTIAL,
    JobState.FAILED,
    JobState.CANCELLED,
    JobState.INTERRUPTED,
    JobState.WAITING_INPUT,
    JobState.BUDGET_EXHAUSTED,
}

def quote_catalog(prompt):
    result = {}
    for prefix, sources in re.findall(r'quote prefix=([^\n]+)\n([^\n]+)', prompt):
        for sid, source in json.loads(sources).items():
            result[sid] = (prefix, source)
    return result
