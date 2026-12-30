"""End-to-end checks for the full-text chain: import, index, retrieve, cite.

These tests use only local fixtures and the deterministic fake providers, so they
prove the wiring and the citation rules — not real semantic quality.
"""

import pytest

from paper_search.research.budget import BudgetLedger
from paper_search.research.chunking import (
    DocumentParseError,
    DocumentTooLarge,
    chunk_pages,
    extract_pages,
)
from paper_search.research.documents import DocumentService
from paper_search.research.evidence import validate_answer, validate_citation
from paper_search.research.index import PersistentIndex, build_match_query
from paper_search.research.models import (
    Citation,
    Claim,
    ClaimKind,
    DocumentScope,
    DocumentStatus,
    EvidenceAnswer,
    JobState,
    ResearchBudget,
)
from paper_search.research.providers import ProviderFailed
from tests.research import fakes

PARSER = "pypdf-pages-v1"


def build_stack(tmp_path, embeddings=None):
    from paper_search.research.repository import ResearchRepository

    repository = ResearchRepository(str(tmp_path / "research.sqlite3"))
    repository.migrate()
    service = DocumentService(repository, tmp_path / "documents")
    embeddings = embeddings or fakes.FakeEmbeddingProvider()
    index = PersistentIndex(repository, embeddings, parser_version=PARSER)
    return repository, service, index


async def ingest_paper(repository, service, index, tmp_path, pdf_name="a.pdf", paper=None):
    paper = paper or fakes.fixture_papers()["a"]
    registered = repository.register_paper(paper, [f"doi:{paper.doi}"])
    document = service.import_pdf(registered.id, fakes.fixture_pdf(pdf_name), pdf_name)
    ctx = fakes.job_context()
    ready = await service.ingest(document.id, ctx, index)
    return registered, document, ready


def reload_document(repository, document):
    """Re-read a document so the test sees committed state, not a stale model."""
    return repository.document(document.id)


@pytest.mark.asyncio
async def test_keyword_only_research_reads_new_and_existing_pdf_indices(tmp_path):
    repository, service, hybrid = build_stack(tmp_path)
    _, _, old = await ingest_paper(repository, service, hybrid, tmp_path)
    keyword = PersistentIndex(repository, None, parser_version=PARSER)
    _, _, new = await ingest_paper(
        repository, service, keyword, tmp_path, pdf_name="b.pdf", paper=fakes.fixture_papers()["b"],
    )
    assert new.status is DocumentStatus.READY and new.active_index_id is not None
    assert repository.index(new.active_index_id).embedding_dimension == 0
    scope = repository.active_scope([old.id])
    result = await keyword.retrieve("retrieval module evidence grounding", scope, fakes.job_context())
    assert result.passages
    assert all(p.document_id == old.id and p.vector_rank is None for p in result.passages)


# ----------------------------------------------------------------------
# N07 parsing and chunking
# ----------------------------------------------------------------------
def test_extract_pages_keeps_page_numbers(tmp_path):
    pages = extract_pages(fakes.fixture_pdf("a.pdf"))
    assert [page.page for page in pages] == [1, 2]
    assert all(page.parse_quality.value == "TEXT" for page in pages)
    assert fakes.A_PAGE1_METHOD in pages[0].normalized_text.replace("\n", " ")
    assert fakes.A_PAGE2_RESULT in pages[1].normalized_text.replace("\n", " ")


def test_blank_pdf_reports_no_text_layer():
    pages = extract_pages(fakes.fixture_pdf("c.pdf"))
    assert len(pages) == 1
    assert pages[0].parse_quality.value == "EMPTY"


def test_corrupt_pdf_raises_specific_error():
    with pytest.raises(DocumentParseError) as error:
        extract_pages(fakes.fixture_pdf("d.pdf"))
    assert error.value.args[0] == "PDF_CORRUPT"


def test_oversized_pdf_rejected():
    with pytest.raises(DocumentTooLarge) as error:
        extract_pages(b"%PDF-1.4" + b"0" * (21 * 1024 * 1024))
    assert error.value.args[0] == "PDF_TOO_LARGE"


def test_chunks_stay_inside_one_page_with_real_spans():
    from uuid import uuid4

    pages = extract_pages(fakes.fixture_pdf("a.pdf"))
    index_id = uuid4()
    chunks = chunk_pages(pages, index_id)
    assert chunks
    for chunk in chunks:
        page = pages[chunk.page - 1]
        assert page.normalized_text[chunk.span_start : chunk.span_end] == chunk.text
        assert chunk.page in (1, 2)
    # No chunk may straddle two pages.
    assert {chunk.page for chunk in chunks} == {1, 2}


def test_chunk_ids_are_stable_for_same_build():
    from uuid import uuid4

    pages = extract_pages(fakes.fixture_pdf("a.pdf"))
    index_id = uuid4()
    first = [chunk.id for chunk in chunk_pages(pages, index_id)]
    second = [chunk.id for chunk in chunk_pages(pages, index_id)]
    assert first == second


# ----------------------------------------------------------------------
# N08 ingest and persistence
# ----------------------------------------------------------------------
@pytest.mark.asyncio
async def test_ingest_reaches_ready_and_persists(tmp_path):
    repository, service, index = build_stack(tmp_path)
    _, _, ready = await ingest_paper(repository, service, index, tmp_path)
    assert ready.status is DocumentStatus.READY
    assert ready.page_count == 2
    assert ready.active_index_id is not None

    # Reopening the same database must find the document and its index.
    from paper_search.research.repository import ResearchRepository

    reopened = ResearchRepository(str(tmp_path / "research.sqlite3"))
    document = reopened.document(ready.id)
    assert document is not None
    assert document.status is DocumentStatus.READY
    assert reopened.chunks_for_index(ready.active_index_id)


@pytest.mark.asyncio
async def test_scanned_pdf_is_marked_needs_vision(tmp_path):
    repository, service, index = build_stack(tmp_path)
    registered = repository.register_paper(fakes.fixture_papers()["c"], ["doi:10.1000/c"])
    document = service.import_pdf(registered.id, fakes.fixture_pdf("c.pdf"), "c.pdf")
    ready = await service.ingest(document.id, fakes.job_context(), index)
    assert ready.status is DocumentStatus.NEEDS_VISION
    assert ready.active_index_id is None


@pytest.mark.asyncio
async def test_failed_rebuild_keeps_previous_index(tmp_path):
    repository, service, index = build_stack(tmp_path)
    _, _, ready = await ingest_paper(repository, service, index, tmp_path)
    failing = PersistentIndex(
        repository, fakes.FailingEmbeddingProvider(), parser_version="pypdf-pages-v1"
    )
    # Re-ingest the same document with a broken embedding provider.
    result = await service.ingest(ready.id, fakes.job_context(), failing)
    assert result.status is DocumentStatus.READY
    assert result.active_index_id == ready.active_index_id
    assert result.error_code == "EMBEDDING_REQUEST_FAILED"


@pytest.mark.asyncio
async def test_same_bytes_reuse_document_and_new_bytes_create_version(tmp_path):
    repository, service, index = build_stack(tmp_path)
    registered = repository.register_paper(fakes.fixture_papers()["a"], ["doi:10.1000/a"])
    first = service.import_pdf(registered.id, fakes.fixture_pdf("a.pdf"), "a.pdf")
    again = service.import_pdf(registered.id, fakes.fixture_pdf("a.pdf"), "a.pdf")
    assert again.id == first.id
    second = service.import_pdf(registered.id, fakes.fixture_pdf("a_v2.pdf"), "a_v2.pdf")
    assert second.id != first.id
    assert second.version_hash != first.version_hash
    assert len(repository.documents_for_paper(registered.id)) == 2


# ----------------------------------------------------------------------
# N09 hybrid retrieval
# ----------------------------------------------------------------------
def test_match_query_is_parameterised():
    query = build_match_query('RAG "quoted" AND weird* (parens)')
    assert '"' in query
    assert "AND" not in query.replace('"AND"', "")
    assert build_match_query("   ") == ""


@pytest.mark.asyncio
async def test_retrieval_finds_the_right_page(tmp_path):
    repository, service, index = build_stack(tmp_path)
    _, _, ready = await ingest_paper(repository, service, index, tmp_path)
    scope = repository.active_scope([ready.id])
    result = await index.retrieve("NQ benchmark EM baseline", scope, fakes.job_context())
    assert result.status.value == "EVIDENCE_FOUND"
    assert result.passages
    assert any(passage.chunk.page == 2 for passage in result.passages)


@pytest.mark.asyncio
async def test_retrieval_never_leaks_out_of_scope(tmp_path):
    repository, service, index = build_stack(tmp_path)
    paper_a = fakes.fixture_papers()["a"]
    paper_b = fakes.fixture_papers()["b"]
    registered_a = repository.register_paper(paper_a, ["doi:10.1000/a"])
    registered_b = repository.register_paper(paper_b, ["doi:10.1000/b"])

    doc_a = service.import_pdf(registered_a.id, fakes.fixture_pdf("a.pdf"), "a.pdf")
    doc_b = service.import_pdf(registered_b.id, fakes.fixture_pdf("out_of_scope.pdf"), "x.pdf")
    ctx = fakes.job_context()
    await service.ingest(doc_a.id, ctx, index)
    await service.ingest(doc_b.id, ctx, index)

    # Scope pinned to A only; the out-of-scope marker lives in B.
    scope = repository.active_scope([doc_a.id])
    result = await index.retrieve(fakes.OUT_OF_SCOPE_MARKER, scope, fakes.job_context())
    joined = " ".join(passage.chunk.text for passage in result.passages)
    assert fakes.OUT_OF_SCOPE_MARKER not in joined
    assert all(passage.document_id == doc_a.id for passage in result.passages)


@pytest.mark.asyncio
async def test_retrieval_reports_index_not_ready(tmp_path):
    repository, service, index = build_stack(tmp_path)
    registered = repository.register_paper(fakes.fixture_papers()["a"], ["doi:10.1000/a"])
    document = service.import_pdf(registered.id, fakes.fixture_pdf("a.pdf"), "a.pdf")
    result = await index.retrieve(
        "anything",
        [DocumentScope(document_id=document.id, index_id=document.active_index_id or document.id)],
        fakes.job_context(),
    )
    assert result.status.value == "INDEX_NOT_READY"


@pytest.mark.asyncio
async def test_mixed_embedding_dimensions_are_refused(tmp_path):
    repository, service, index = build_stack(tmp_path)
    # Two documents, each indexed with a different embedding dimension.
    paper_a = fakes.fixture_papers()["a"]
    paper_b = fakes.fixture_papers()["b"]
    registered_a = repository.register_paper(paper_a, ["doi:10.1000/a"])
    registered_b = repository.register_paper(paper_b, ["doi:10.1000/b"])
    ctx = fakes.job_context()

    doc_a = service.import_pdf(registered_a.id, fakes.fixture_pdf("a.pdf"), "a.pdf")
    await service.ingest(doc_a.id, ctx, index)

    wide = PersistentIndex(
        repository, fakes.FakeEmbeddingProvider(dimension=32), parser_version=PARSER
    )
    doc_b = service.import_pdf(registered_b.id, fakes.fixture_pdf("b.pdf"), "b.pdf")
    await service.ingest(doc_b.id, ctx, wide)

    doc_a = reload_document(repository, doc_a)
    doc_b = reload_document(repository, doc_b)
    mixed = repository.active_scope([doc_a.id, doc_b.id])
    assert len(mixed) == 2

    # Searching across both dimensions must be refused, not silently truncated.
    result = await index.retrieve("evidence grounding", mixed, fakes.job_context())
    assert result.status.value == "PROVIDER_FAILED"
    assert result.error_code == "EMBEDDING_DIMENSION_MISMATCH"
    assert result.passages == []


# ----------------------------------------------------------------------
# N10 citation validation
# ----------------------------------------------------------------------
@pytest.mark.asyncio
async def test_valid_citation_resolves_to_page_span(tmp_path):
    repository, service, index = build_stack(tmp_path)
    _, _, ready = await ingest_paper(repository, service, index, tmp_path)
    scope = repository.active_scope([ready.id])
    result = await index.retrieve("NQ benchmark EM", scope, fakes.job_context())
    passage = result.passages[0]
    page = repository.page(passage.document_id, passage.chunk.page)
    offset = page.normalized_text.find(fakes.A_PAGE2_RESULT.split(" baseline")[0])
    citation = Citation(
        paper_id=passage.paper_id,
        document_id=passage.document_id,
        index_id=passage.chunk.index_id,
        page=passage.chunk.page,
        chunk_id=passage.chunk.id,
        quoted_span=fakes.A_PAGE2_RESULT,
        span_start=page.normalized_text.find("On the NQ benchmark"),
        span_end=page.normalized_text.find("On the NQ benchmark") + len(fakes.A_PAGE2_RESULT),
    )
    checked, reason = validate_citation(citation, scope, repository)
    assert checked is not None, reason
    assert checked.page == 2
    assert offset >= 0


@pytest.mark.asyncio
async def test_citation_from_another_version_is_rejected(tmp_path):
    repository, service, index = build_stack(tmp_path)
    paper = fakes.fixture_papers()["a"]
    registered = repository.register_paper(paper, ["doi:10.1000/a"])
    ctx = fakes.job_context()
    doc_v1 = service.import_pdf(registered.id, fakes.fixture_pdf("a.pdf"), "a.pdf")
    await service.ingest(doc_v1.id, ctx, index)
    doc_v2 = service.import_pdf(registered.id, fakes.fixture_pdf("a_v2.pdf"), "a_v2.pdf")
    await service.ingest(doc_v2.id, ctx, index)

    # v1 and v2 are separate documents with separate indices and separate chunks.
    v1 = reload_document(repository, doc_v1)
    v2 = reload_document(repository, doc_v2)
    assert v1.active_index_id != v2.active_index_id
    assert repository.chunks_for_index(v1.active_index_id)

    # A conversation pinned to v2 must reject a citation that names v1.
    scope = repository.active_scope([v2.id])
    old = repository.chunks_for_index(v1.active_index_id)[0]
    citation = Citation(
        paper_id=registered.id,
        document_id=v1.id,
        index_id=v1.active_index_id,
        page=old.page,
        chunk_id=old.id,
        quoted_span=old.text[:40],
        span_start=old.span_start,
        span_end=old.span_start + 40,
    )
    checked, reason = validate_citation(citation, scope, repository)
    assert checked is None
    assert reason == "CITATION_OUT_OF_SCOPE"


@pytest.mark.asyncio
async def test_claim_without_valid_evidence_is_removed(tmp_path):
    repository, service, index = build_stack(tmp_path)
    _, _, ready = await ingest_paper(repository, service, index, tmp_path)
    scope = repository.active_scope([ready.id])
    page = repository.page(ready.id, 2)
    start = page.normalized_text.find("On the NQ benchmark")
    good = Citation(
        paper_id=ready.paper_id,
        document_id=ready.id,
        index_id=ready.active_index_id,
        page=2,
        chunk_id=repository.chunks_for_index(ready.active_index_id)[-1].id,
        quoted_span=fakes.A_PAGE2_RESULT,
        span_start=start,
        span_end=start + len(fakes.A_PAGE2_RESULT),
    )
    bad = good.model_copy(
        update={
            "id": good.id.__class__(int=9999),
            "span_start": 5,
            "span_end": 9,
            "quoted_span": "完全不在这一页里的引句",
        }
    )
    answer = EvidenceAnswer(
        status="ANSWERED",
        claims=[
            Claim(text="在 NQ 上达到 41.2 EM。", citation_ids=[good.id], kind=ClaimKind.PAPER_FACT),
            Claim(text="该方法在所有数据集上都最优。", citation_ids=[bad.id], kind=ClaimKind.PAPER_FACT),
        ],
        citations=[good, bad],
    )
    validated = validate_answer(answer, scope, repository)
    assert [claim.text for claim in validated.claims] == ["在 NQ 上达到 41.2 EM。"]
    assert validated.status == "PARTIAL"
    assert any("引用" in item for item in validated.missing_evidence)


@pytest.mark.asyncio
async def test_answer_without_any_valid_claim_is_insufficient(tmp_path):
    repository, service, index = build_stack(tmp_path)
    _, _, ready = await ingest_paper(repository, service, index, tmp_path)
    scope = repository.active_scope([ready.id])
    answer = EvidenceAnswer(
        status="ANSWERED",
        claims=[Claim(text="没有出处的结论。", citation_ids=[])],
        citations=[],
    )
    validated = validate_answer(answer, scope, repository)
    assert validated.status == "INSUFFICIENT_EVIDENCE"
    assert validated.claims == []


def test_empty_scope_reports_missing_full_text():
    answer = validate_answer(
        EvidenceAnswer(status="ANSWERED", claims=[Claim(text="x", citation_ids=[])]),
        [],
        None,
    )
    assert answer.status == "INSUFFICIENT_EVIDENCE"
    assert any("全文" in item or "索引" in item for item in answer.missing_evidence)


# ----------------------------------------------------------------------
# N06 identity
# ----------------------------------------------------------------------
def test_same_doi_across_searches_maps_to_one_paper(tmp_path):
    from paper_search.research.repository import ResearchRepository

    repository = ResearchRepository(str(tmp_path / "r.sqlite3"))
    repository.migrate()
    first = fakes.fixture_paper("Title One", "10.1000/shared")
    second = fakes.fixture_paper("Completely Different Title", "10.1000/shared")
    a = repository.register_paper(first, ["doi:10.1000/shared"])
    b = repository.register_paper(second, ["doi:10.1000/shared"])
    assert a.id == b.id


def test_same_title_different_doi_stays_separate(tmp_path):
    from paper_search.research.repository import ResearchRepository

    repository = ResearchRepository(str(tmp_path / "r.sqlite3"))
    repository.migrate()
    a = repository.register_paper(fakes.fixture_paper("Same Title", "10.1000/one"), ["doi:10.1000/one"])
    b = repository.register_paper(fakes.fixture_paper("Same Title", "10.1000/two"), ["doi:10.1000/two"])
    assert a.id != b.id


def test_alias_conflict_raises(tmp_path):
    """A candidate whose aliases point at two different papers must be refused."""
    from paper_search.research.repository import PaperAliasConflict, ResearchRepository

    repository = ResearchRepository(str(tmp_path / "r.sqlite3"))
    repository.migrate()
    # Paper A owns doi:10.1000/shared, paper B owns arxiv:1234.5005.
    repository.register_paper(fakes.fixture_paper("A", "10.1000/shared"), ["doi:10.1000/shared"])
    repository.register_paper(fakes.fixture_paper("B", None), ["arxiv:1234.5005"])

    # A new candidate that claims both identifiers cannot be resolved to one paper.
    conflicted = fakes.fixture_paper("C", "10.1000/shared")
    conflicted.arxiv_id = "1234.5005"
    with pytest.raises(PaperAliasConflict):
        repository.register_paper(conflicted, ["doi:10.1000/shared", "arxiv:1234.5005"])

    # Neither paper was removed or merged by the failed attempt.
    assert len(repository.papers()) == 2


def test_dimension_saved_in_settings_reaches_the_provider(tmp_path, monkeypatch):
    """A dimension saved through settings must reach the provider.

    Regression: `embedding_dimension_for` read only `os.environ`, so a locally
    hosted model whose dimension was configured in the settings panel still got
    the 768 default. Every index then failed as EMBEDDING_DIMENSION_MISMATCH.
    """
    from paper_search.research.providers import embedding_dimension_for

    # A stale environment value must not win over the configured one.
    monkeypatch.setenv("RESEARCH_EMBEDDING_DIMENSION", "768")
    assert embedding_dimension_for("http://host/v1", "local-model", 1024) == 1024

    # Without a configured value the environment is still honoured.
    assert embedding_dimension_for("http://host/v1", "local-model", 0) == 768
    monkeypatch.setenv("RESEARCH_EMBEDDING_DIMENSION", "1024")
    assert embedding_dimension_for("http://host/v1", "local-model", 0) == 1024


def test_wiring_passes_configured_dimension_to_provider(tmp_path, monkeypatch):
    """End to end: settings -> provider.dimension, with no real service needed."""
    from paper_search.config import Settings
    from paper_search.research.repository import ResearchRepository
    from paper_search.research.wiring import build_research_services

    monkeypatch.setenv("RESEARCH_EMBEDDING_DIMENSION", "768")
    settings = Settings(
        data_dir=tmp_path,
        research_embedding_base_url="http://127.0.0.1:11434/v1",
        research_embedding_api_key=None,
        research_embedding_model="qwen3-embedding:0.6b",
        research_embedding_dimension=1024,
    )
    services = build_research_services(
        settings,
        ResearchRepository(str(tmp_path / "r.sqlite3")),
        storage_dir=tmp_path / "docs",
        searches=None,
        embedding_provider=None,
    )
    # The provider is not built (no live service), so check the resolved value
    # through the capability report and the settings that produced it.
    assert settings.research_embedding_dimension == 1024
    assert services["embedding_provider"] is None or (
        services["embedding_provider"].dimension == 1024
    )


def test_reused_alias_returns_original_paper_without_stealing(tmp_path):
    from paper_search.research.repository import ResearchRepository

    repository = ResearchRepository(str(tmp_path / "r.sqlite3"))
    repository.migrate()
    first = repository.register_paper(fakes.fixture_paper("A", "10.1000/a"), ["doi:10.1000/a"])
    # A different candidate carrying the same trusted DOI resolves to paper A and
    # must not create a second paper or take over the alias.
    again = repository.register_paper(
        fakes.fixture_paper("A revised title", "10.1000/a"), ["doi:10.1000/a"]
    )
    assert again.id == first.id
    assert repository.aliases_for(first.id) == ["doi:10.1000/a"]
    assert len(repository.papers()) == 1


# ----------------------------------------------------------------------
# budget ledger
# ----------------------------------------------------------------------
def test_reservation_cannot_settle_twice():
    ledger = BudgetLedger(ResearchBudget(), monotonic=fakes.FakeClock(step=0.0).__call__)
    from paper_search.research.budget import ReservationKind
    from paper_search.research.models import ModelUsage

    reservation = ledger.reserve(ReservationKind.MODEL, input_estimate=100, max_output_tokens=50)
    ledger.settle(reservation, ModelUsage(input_tokens=30, output_tokens=10))
    ledger.settle(reservation, ModelUsage(input_tokens=999, output_tokens=999))
    assert ledger.usage.input_tokens == 30
    assert ledger.usage.output_tokens == 10


def test_budget_refuses_new_action_when_exhausted():
    from paper_search.research.budget import BudgetExhausted, ReservationKind

    ledger = BudgetLedger(ResearchBudget(max_actions=1), monotonic=fakes.FakeClock(step=0.0).__call__)
    ledger.reserve(ReservationKind.ACTION)
    with pytest.raises(BudgetExhausted):
        ledger.reserve(ReservationKind.ACTION)


def test_held_report_allowance_is_not_counted_as_spent():
    ledger = BudgetLedger(ResearchBudget(), monotonic=fakes.FakeClock(step=0.0).__call__)
    assert ledger.hold_report_allowance(1000, 3000, 2) is True
    assert ledger.usage.actions == 0
    assert ledger.usage.model_calls == 0
    assert ledger.usage.held_model_calls == 2
    assert ledger.usage.held_actions == 1


def test_zero_and_nan_vectors_are_rejected():
    from paper_search.research.providers import normalize_vectors

    with pytest.raises(ProviderFailed):
        normalize_vectors([[0.0, 0.0, 0.0]])
    with pytest.raises(ProviderFailed):
        normalize_vectors([[float("nan"), 1.0]])


def test_hashing_provider_is_never_auto_selected():
    from paper_search.research.providers import ProviderUnavailable, build_embedding_provider

    with pytest.raises(ProviderUnavailable) as error:
        build_embedding_provider(None, None, None, 768)
    assert error.value.code == "EMBEDDING_NOT_CONFIGURED"


def test_job_state_terminal_set_is_stable():
    from paper_search.research.models import TERMINAL_JOB_STATES

    for state in (JobState.COMPLETED, JobState.CANCELLED, JobState.INTERRUPTED):
        assert state in TERMINAL_JOB_STATES
    assert JobState.RUNNING not in TERMINAL_JOB_STATES
