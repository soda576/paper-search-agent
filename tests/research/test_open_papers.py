import httpx
import pytest

from paper_search.research.documents import DocumentService
from paper_search.research.open_papers import OpenPapers, public_pdf
from paper_search.research.repository import ResearchRepository
from tests.research import fakes
from tests.research.test_dialog_agent import CHECK, DRAFT, PLAN, Session


def setup_paper(tmp_path, **changes):
    db = ResearchRepository(str(tmp_path / "papers.sqlite3"))
    db.migrate()
    candidate = fakes.fixture_papers()["a"].model_copy(update=changes)
    paper = db.register_paper(candidate, [])
    return DocumentService(db, tmp_path), paper


def test_preprint_title_changes_require_matching_id_authors_and_title_words():
    from paper_search.research.open_papers import _same_paper
    candidate = fakes.fixture_paper("A Survey on Vision Transformer").model_copy(
        update={"arxiv_id": "2012.12556", "authors": ["Kai Han", "Yunhe Wang", "Hanting Chen"]}
    )
    first = "A Survey on Visual Transformer\nKai Han, Yunhe Wang and others\narXiv:2012.12556v6"
    assert _same_paper(candidate, first)
    assert not _same_paper(candidate, first.replace("12556", "12557"))
    assert not _same_paper(candidate, first.replace("Yunhe Wang", "Other"))
    assert not _same_paper(candidate, first.replace("A Survey on Visual Transformer", "Language Models"))
    assert not _same_paper(candidate, first.replace("12556", "125560"))


@pytest.mark.parametrize("source", [
    "https://127.0.0.1/private.pdf", "https://arxiv.org.evil.test/abs/2222.12345",
    "https://aclanthology.org/../../secret", "http://arxiv.org/abs/1706.03762",
    "https://arxiv.org@elsewhere.org/abs/1706.03762", "file:///etc/test.pdf",
])
def test_ignores_untrusted_source_links(tmp_path, source):
    _, paper = setup_paper(tmp_path, arxiv_id="../../foo", doi="10.3333/other", source_url=source)
    assert public_pdf(paper.candidate) is None


@pytest.mark.parametrize("fields, url", [
    ({"arxiv_id": "1706.03762v7"}, "https://arxiv.org/pdf/1706.03762v7"),
    ({"arxiv_id": None, "doi": "10.48550/arXiv.1706.03762"}, "https://arxiv.org/pdf/1706.03762"),
    ({"doi": "10.18653/v1/2024.acl-long.123"}, "https://aclanthology.org/2024.acl-long.123.pdf"),
    ({"source_url": "https://openreview.net/forum?id=ab-CD"},
     "https://openreview.net/pdf?id=ab-CD"),
    ({"landing_url": "https://proceedings.mlr.press/v202/author23a.html"},
     "https://proceedings.mlr.press/v202/author23a/author23a.pdf"),
])
def test_canonical_open_access_link(tmp_path, fields, url):
    _, paper = setup_paper(tmp_path, **fields)
    assert public_pdf(paper.candidate) == url


@pytest.mark.asyncio
async def test_download_verifies_title_then_indexes_and_reuses_exact_pdf(tmp_path):
    documents, paper = setup_paper(tmp_path, arxiv_id="1706.03762",
                                   title="[1706.03762] Evidence-Constrained Retrieval for Grounded Answers")
    data = fakes.fixture_pdf("a.pdf")
    requests = []

    def download(req):
        requests.append(str(req.url))
        return httpx.Response(200, content=data)

    books = OpenPapers(documents, transport=httpx.MockTransport(download))
    ctx = fakes.job_context()
    doc = await books.read(paper, ctx)
    assert doc.status == "READY" and doc.page_count == 2
    assert documents.document_bytes(doc.id) == data
    assert documents.repository.index_owner(doc.active_index_id) == (doc.id, paper.id)
    assert (await books.read(paper, ctx)).id == doc.id
    assert requests == ["https://arxiv.org/pdf/1706.03762"]
    assert ctx.ledger.usage.http_requests == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["wrong-paper", "redirect", "html", "oversize", "timeout", "offline"])
async def test_bad_source_cannot_attach_a_document_or_follow_redirect(tmp_path, case):
    documents, paper = setup_paper(tmp_path, arxiv_id="1706.03762")
    calls = []

    def download(req):
        calls.append(req.url)
        if case == "redirect":
            return httpx.Response(302, headers={"location": "https://localhost/private"})
        if case == "timeout":
            raise httpx.ReadTimeout("timeout")
        if case == "oversize":
            return httpx.Response(200, headers={"content-length": "70000000"}, content=b"%PDF")
        if case == "offline":
            raise httpx.ConnectError("network")
        data = b"<html>" if case == "html" else fakes.fixture_pdf("b.pdf")
        return httpx.Response(200, content=data)

    books = OpenPapers(documents, transport=httpx.MockTransport(download))
    with pytest.raises(ValueError, match="^PDF_"):
        await books.read(paper, fakes.job_context())
    assert not documents.repository.documents_for_paper(paper.id)
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_no_remote_attempt_for_cancelled_task(tmp_path):
    from paper_search.research.budget import JobCancelled
    docs, paper = setup_paper(tmp_path, arxiv_id="1706.03762")
    ctx = fakes.job_context(cancel=lambda: True)
    with pytest.raises(JobCancelled):
        await OpenPapers(docs).read(paper, ctx)
    assert ctx.ledger.usage.http_requests == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("status, count, label", [
    (503, 2, "HTTP 503"), (404, 1, "HTTP 404"), (429, 1, "HTTP 429"), (200, 1, "非 PDF"),
])
async def test_dialog_reports_why_the_full_text_is_unavailable(tmp_path, status, count, label):
    s = Session(tmp_path, [PLAN, DRAFT, CHECK])
    calls = []

    def respond(req):
        calls.append(req.url)
        return httpx.Response(status, content=b"<html>not a paper</html>")

    s.services["dialog"].books.transport = httpx.MockTransport(respond)
    await s.submit()
    turn, = await s.history()
    assert len(calls) == count
    assert turn["job"]["state"] == "PARTIAL" and turn["job"]["usage"]["http_requests"] == count + 3
    assert label in turn["result"]["gaps"][0] and "摘要" in turn["result"]["gaps"][0]
    assert "not a paper" not in str(turn)


@pytest.mark.asyncio
async def test_transient_read_failure_can_recover_without_an_extra_generation(tmp_path):
    s = Session(tmp_path, [PLAN, DRAFT, CHECK])
    responses = [httpx.Response(502), httpx.Response(200, content=fakes.fixture_pdf("a.pdf"))]
    s.services["dialog"].books.transport = httpx.MockTransport(lambda req: responses.pop(0))
    await s.submit()
    turn, = await s.history()
    assert turn["job"]["state"] == "COMPLETED" and not responses
    assert len(s.models) == 3 and turn["job"]["usage"]["http_requests"] == 5
    assert any("重试" in str(e["payload"]) for e in turn["events"])
    assert turn["result"]["paragraphs"][0]["citations"][0]["document_id"]
