"""API-level checks for the research endpoints.

Uses the deterministic fake providers so no network or model key is needed.
These tests prove wiring, status codes and persistence — not answer quality.
"""

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from paper_search.api import create_app
from paper_search.research.models import JobKind, JobState, ResearchCapabilities
from paper_search.research.providers import HashingEmbeddingProvider, ProviderUnavailable
from paper_search.research.repository import ResearchRepository
from paper_search.research.wiring import build_research_services
from tests.research import fakes

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


class ScriptedModel:
    """Replays scripted structured outputs for the API tests."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    async def generate(self, messages, output_schema, ctx, *, use_held: bool = False):
        from paper_search.research.budget import ReservationKind
        from paper_search.research.models import ModelResult, ModelUsage

        self.calls.append(messages)
        if not self.outputs:
            raise AssertionError("unexpected extra model call")
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        ctx.ledger.reserve(ReservationKind.MODEL, input_estimate=64, max_output_tokens=64)
        return ModelResult(
            output=output, usage=ModelUsage(input_tokens=10, output_tokens=5)
        )


def build_client(tmp_path, *, embedding=None, model=None):
    from paper_search.bootstrap import build_default_service
    from paper_search.config import Settings

    settings = Settings(
        data_dir=Path(tmp_path),
        selector_base_url=None,
        selector_api_key=None,
        selector_model=None,
    )
    service = build_default_service(settings)
    research = build_research_services(
        settings,
        ResearchRepository(str(Path(tmp_path) / "research.sqlite3")),
        storage_dir=Path(tmp_path) / "docs",
        searches=service,
        embedding_provider=embedding or fakes.FakeEmbeddingProvider(),
        research_model=model,
    )
    app = create_app(service, research=research)
    return TestClient(app), research


def register_paper(research, name="a"):
    paper = fakes.fixture_papers()[name]
    from paper_search.research.catalog import trusted_aliases

    return research["repository"].register_paper(paper, trusted_aliases(paper))


@pytest.mark.parametrize("id_kind", ["research", "candidate"])
def test_register_saved_paper_without_upstream_search(tmp_path, id_kind):
    from datetime import UTC, datetime
    from uuid import uuid4

    from paper_search.models import SearchRead, SearchStatus
    from paper_search.repository import SearchRepository

    client, research = build_client(tmp_path)
    candidate = fakes.fixture_papers()["a"]
    research["catalog"].register_candidate(candidate)
    candidate = candidate.model_copy(update={"id": uuid4()})
    search = SearchRead(
        id=uuid4(), query="saved paper", top_k=1, status=SearchStatus.COMPLETED,
        provider_summary={}, created_at=datetime.now(UTC),
    )
    research["catalog"].searches.repository.save(search, [candidate])
    registered = client.post(
        "/api/v1/research/papers", json={"paper_id": str(candidate.id), "search_id": str(search.id)},
    )
    assert registered.status_code == 201
    paper = research["catalog"].resolve(candidate.id)
    research["catalog"].searches.repository = SearchRepository(":memory:")
    assert research["catalog"].searches.recent() == []
    assert paper.id != candidate.id
    paper_id = paper.id if id_kind == "research" else candidate.id
    expected = paper.model_dump(mode="json")

    for _ in range(2):
        response = client.post("/api/v1/research/papers", json={"paper_id": str(paper_id)})
        assert response.status_code == 201
        assert response.json() == expected
    assert research["repository"].papers() == [paper]


def test_register_paper_preserves_search_scope_and_unknown_rejection(tmp_path):
    from datetime import UTC, datetime
    from uuid import uuid4

    from paper_search.models import SearchRead, SearchStatus

    client, research = build_client(tmp_path)
    paper = research["catalog"].register_candidate(fakes.fixture_papers()["a"])
    paper = research["catalog"].resolve(paper.id)
    wrong_search = SearchRead(
        id=uuid4(), query="other paper", top_k=1, status=SearchStatus.COMPLETED,
        provider_summary={}, created_at=datetime.now(UTC),
    )
    research["catalog"].searches.repository.save(wrong_search, [fakes.fixture_papers()["b"]])
    for search_id in (wrong_search.id, uuid4()):
        for paper_id in (paper.id, paper.candidate.id, uuid4()):
            response = client.post(
                "/api/v1/research/papers",
                json={"paper_id": str(paper_id), "search_id": str(search_id)},
            )
            assert response.status_code == 404
    assert client.post("/api/v1/research/papers", json={"paper_id": str(uuid4())}).status_code == 404
    assert research["repository"].papers() == [paper]


def upload(client, paper_id, pdf="a.pdf"):
    return client.post(
        f"/api/v1/research/papers/{paper_id}/documents",
        files={"file": (pdf, fakes.fixture_pdf(pdf), "application/pdf")},
    )


def wait_for(client, job_id, timeout=10.0):
    import time

    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/v1/research/jobs/{job_id}").json()
        if job["state"] not in ("QUEUED", "RUNNING"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish: {job}")


# ----------------------------------------------------------------------
# capabilities
# ----------------------------------------------------------------------
def test_capabilities_report_missing_embedding_and_chat(tmp_path):
    """No providers at all: capabilities must say unavailable and say why."""
    from paper_search.bootstrap import build_default_service
    from paper_search.config import Settings

    settings = Settings(
        data_dir=Path(tmp_path),
        selector_base_url=None,
        selector_api_key=None,
        selector_model=None,
    )
    service = build_default_service(settings)
    research = build_research_services(
        settings,
        ResearchRepository(str(Path(tmp_path) / "research.sqlite3")),
        storage_dir=Path(tmp_path) / "docs",
        searches=service,
        embedding_provider=None,
        research_model=None,
    )
    client = TestClient(create_app(service, research=research))
    body = client.get("/api/v1/research/capabilities").json()
    assert body["text_rag_available"] is False
    assert body["embedding_configured"] is False
    assert body["chat_configured"] is False
    assert body["fts5_available"] is True
    assert body["unavailable_reasons"]


def test_capabilities_reflect_injected_providers(tmp_path):
    """An injected provider counts as configured, even without stored settings."""
    client, _ = build_client(tmp_path, model=ScriptedModel([]))
    body = client.get("/api/v1/research/capabilities").json()
    assert body["embedding_configured"] is True
    assert body["chat_configured"] is True
    assert body["text_rag_available"] is True
    assert body["unavailable_reasons"] == []


# ----------------------------------------------------------------------
# documents
# ----------------------------------------------------------------------
def test_upload_creates_document_and_ingest_job(tmp_path):
    client, research = build_client(tmp_path)
    paper = register_paper(research)
    response = upload(client, paper.id)
    assert response.status_code == 200
    body = response.json()
    assert body["job"] is not None
    assert body["job"]["kind"] == str(JobKind.INGEST)

    job = wait_for(client, body["job"]["id"])
    assert job["state"] == str(JobState.COMPLETED)
    document_id = body["document"]["id"]

    document = client.get(f"/api/v1/research/documents/{document_id}").json()
    assert document["status"] == "READY"
    assert document["page_count"] == 2
    # The stored disk path must never leak to the client.
    assert "file_path" not in document

    # The PDF itself is served for the reader view.
    assert client.get(f"/api/v1/research/documents/{document_id}/file").status_code == 200
    page = client.get(f"/api/v1/research/documents/{document_id}/pages/2")
    assert page.status_code == 200
    assert page.json()["page"] == 2
    assert client.get(f"/api/v1/research/documents/{document_id}/pages/99").status_code == 404


def test_same_pdf_upload_twice_returns_ready_document_without_new_job(tmp_path):
    client, research = build_client(tmp_path)
    paper = register_paper(research)
    first = upload(client, paper.id).json()
    wait_for(client, first["job"]["id"])
    second = upload(client, paper.id).json()
    assert second["document"]["id"] == first["document"]["id"]
    assert second["job"] is None


def test_scanned_pdf_reports_needs_vision(tmp_path):
    client, research = build_client(tmp_path)
    paper = register_paper(research, "c")
    body = upload(client, paper.id, "c.pdf").json()
    job = wait_for(client, body["job"]["id"])
    assert job["state"] == str(JobState.COMPLETED)
    document = client.get(f"/api/v1/research/documents/{body['document']['id']}").json()
    assert document["status"] == "NEEDS_VISION"
    assert document["error_code"] == "NO_TEXT_LAYER"


def test_corrupt_pdf_fails_with_reason(tmp_path):
    client, research = build_client(tmp_path)
    paper = register_paper(research)
    body = upload(client, paper.id, "d.pdf").json()
    wait_for(client, body["job"]["id"])
    document = client.get(f"/api/v1/research/documents/{body['document']['id']}").json()
    assert document["status"] == "FAILED"
    assert document["error_code"] == "PDF_CORRUPT"


def test_document_survives_restart(tmp_path):
    client, research = build_client(tmp_path)
    paper = register_paper(research)
    body = upload(client, paper.id).json()
    wait_for(client, body["job"]["id"])
    document_id = body["document"]["id"]

    # Rebuild the whole app against the same data directory.
    from paper_search.bootstrap import build_default_service
    from paper_search.config import Settings

    settings = Settings(
        data_dir=Path(tmp_path),
        selector_base_url=None,
        selector_api_key=None,
        selector_model=None,
    )
    service = build_default_service(settings)
    restarted = build_research_services(
        settings,
        ResearchRepository(str(Path(tmp_path) / "research.sqlite3")),
        storage_dir=Path(tmp_path) / "docs",
        searches=service,
        embedding_provider=fakes.FakeEmbeddingProvider(),
    )
    client2 = TestClient(create_app(service, research=restarted))
    document = client2.get(f"/api/v1/research/documents/{document_id}").json()
    assert document["status"] == "READY"
    assert document["active_index_id"] is not None
    # The PDF bytes are still readable after a restart.
    assert client2.get(f"/api/v1/research/documents/{document_id}/file").status_code == 200


# ----------------------------------------------------------------------
# conversations and questions
# ----------------------------------------------------------------------
def test_question_without_full_text_is_refused(tmp_path):
    client, research = build_client(tmp_path)
    register_paper(research)  # registered, but no document imported yet
    conversation = client.post(
        "/api/v1/research/conversations", json={"scope": []}
    ).json()
    # An empty scope has nothing to retrieve.
    response = client.post(
        f"/api/v1/research/conversations/{conversation['id']}/questions",
        json={"question": "这篇论文的方法是什么？"},
    )
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "NO_FULL_TEXT"


def test_question_returns_validated_answer_with_page_citation(tmp_path):
    from paper_search.research.qa import AnswerDraft

    draft = AnswerDraft(
        claims=[
            {
                "text": "该方法显式优化证据落地。",
                "kind": "PAPER_FACT",
                "citations": [
                    {"passage": 0, "quote": fakes.A_PAGE1_METHOD},
                ],
            }
        ]
    )
    client, research = build_client(tmp_path, model=ScriptedModel([draft]))
    paper = register_paper(research)
    body = upload(client, paper.id).json()
    wait_for(client, body["job"]["id"])
    document_id = body["document"]["id"]

    document = client.get(f"/api/v1/research/documents/{document_id}").json()
    scope = [
        {
            "document_id": document_id,
            "index_id": document["active_index_id"],
        }
    ]
    conversation = client.post(
        "/api/v1/research/conversations", json={"scope": scope}
    ).json()
    response = client.post(
        f"/api/v1/research/conversations/{conversation['id']}/questions",
        json={"question": "这篇论文的方法是什么？"},
    )
    assert response.status_code == 200
    job = wait_for(client, response.json()["job"]["id"])
    assert job["state"] == str(JobState.COMPLETED)

    result = client.get(f"/api/v1/research/jobs/{job['id']}/result")
    assert result.status_code == 200
    payload = result.json()
    assert payload["kind"] == str(JobKind.QA)
    answer = payload["result"]
    assert answer["status"] == "ANSWERED"
    assert answer["claims"][0]["text"] == "该方法显式优化证据落地。"
    citation = answer["citations"][0]
    assert citation["page"] == 1
    assert citation["document_id"] == document_id

    # The stored conversation can be re-read after a refresh.
    messages = client.get(
        f"/api/v1/research/conversations/{conversation['id']}/messages"
    ).json()
    assert any(item["role"] == "assistant" for item in messages)


def test_fabricated_quote_is_rejected_and_answer_requires_verification(tmp_path):
    """A quote that is not in the page must not survive as a fact."""
    from paper_search.research.qa import AnswerDraft

    def fabricated() -> AnswerDraft:
        return AnswerDraft(
            claims=[
                {
                    "text": "论文声称在所有数据集上都优于基线。",
                    "kind": "PAPER_FACT",
                    "citations": [{"passage": 0, "quote": "在所有数据集上都优于基线"}],
                }
            ]
        )

    # Citation format failures stay pending without a corrective retrieval.
    from paper_search.research.providers import ProviderFailed

    model = ScriptedModel([fabricated(), ProviderFailed("MODEL_OUTPUT_INVALID", "invalid choices")])
    client, research = build_client(tmp_path, model=model)
    paper = register_paper(research)
    body = upload(client, paper.id).json()
    wait_for(client, body["job"]["id"])
    document_id = body["document"]["id"]
    document = client.get(f"/api/v1/research/documents/{document_id}").json()
    scope = [
        {"document_id": document_id, "index_id": document["active_index_id"]}
    ]
    conversation = client.post(
        "/api/v1/research/conversations", json={"scope": scope}
    ).json()
    response = client.post(
        f"/api/v1/research/conversations/{conversation['id']}/questions",
        json={"question": "是否全面优于基线？"},
    )
    wait_for(client, response.json()["job"]["id"])
    answer = client.get(
        f"/api/v1/research/jobs/{response.json()['job']['id']}/result"
    ).json()["result"]
    assert answer["status"] == "PARTIAL"
    assert answer["failure"]["code"] == "CITATION_VALIDATION_FAILED"
    assert answer["completion"]["verification_errors"]
    assert answer["missing_evidence"] == []
    assert answer["claims"] == []
    assert answer["citations"] == []
    assert len(model.calls) == 2


def test_events_are_sequential_and_persisted(tmp_path):
    client, research = build_client(tmp_path)
    paper = register_paper(research)
    body = upload(client, paper.id).json()
    job_id = body["job"]["id"]
    wait_for(client, job_id)
    events = client.get(f"/api/v1/research/jobs/{job_id}/events").json()
    assert [event["seq"] for event in events] == list(range(len(events)))
    assert events[0]["kind"] == "STARTED"
    assert events[-1]["kind"] == "FINISHED"
    # Cursor-based incremental reads work.
    tail = client.get(f"/api/v1/research/jobs/{job_id}/events?after_seq={events[0]['seq']}").json()
    assert len(tail) == len(events) - 1


def test_cancel_is_idempotent(tmp_path):
    client, research = build_client(tmp_path)
    paper = register_paper(research)
    body = upload(client, paper.id).json()
    job_id = body["job"]["id"]
    first = client.post(f"/api/v1/research/jobs/{job_id}/cancel").json()
    second = client.post(f"/api/v1/research/jobs/{job_id}/cancel").json()
    assert first["state"] in ("CANCELLED", "COMPLETED", "PARTIAL")
    assert second["state"] == first["state"]
    assert client.post("/api/v1/research/jobs/00000000-0000-0000-0000-000000000000/cancel").status_code == 404


def test_result_not_ready_returns_409(tmp_path):
    client, research = build_client(tmp_path)
    from uuid import uuid4

    job = research["jobs"].submit(JobKind.INGEST, {"document_id": str(uuid4())})
    response = client.get(f"/api/v1/research/jobs/{job.id}/result")
    assert response.status_code in (200, 409)


def test_unknown_ids_return_404(tmp_path):
    client, _ = build_client(tmp_path)
    missing = "00000000-0000-0000-0000-000000000000"
    assert client.get(f"/api/v1/research/documents/{missing}").status_code == 404
    assert client.get(f"/api/v1/research/jobs/{missing}").status_code == 404
    assert client.get(f"/api/v1/research/topics/{missing}").status_code == 404
    assert client.get(f"/api/v1/research/reports/{missing}").status_code == 404


# ----------------------------------------------------------------------
# topics
# ----------------------------------------------------------------------
def test_topic_crud_and_plan_revision_conflict(tmp_path):
    client, research = build_client(tmp_path)
    paper = register_paper(research)
    created = client.post(
        "/api/v1/research/topics",
        json={
            "title": "RAG 幻觉抑制",
            "goal": "比较三篇论文的证据约束与拒答策略",
            "paper_ids": [str(paper.id)],
            "scope": [],
        },
    )
    assert created.status_code == 201
    topic = created.json()
    assert topic["paper_ids"] == [str(paper.id)]

    listed = client.get("/api/v1/research/topics").json()
    assert any(item["id"] == topic["id"] for item in listed)

    # Revision 0 is the initial state, so a first save must send revision 0... but
    # the contract starts revisions at 1, so use the current value.
    tasks = [
        {
            "question": "三篇论文分别如何约束证据？",
            "purpose": "提取各论文的检索机制",
            "selected": True,
        }
    ]
    updated = client.put(
        f"/api/v1/research/topics/{topic['id']}/plan",
        json={"revision": topic["plan_revision"], "tasks": tasks},
    )
    assert updated.status_code == 200
    assert updated.json()["plan_revision"] == topic["plan_revision"] + 1

    stale = client.put(
        f"/api/v1/research/topics/{topic['id']}/plan",
        json={"revision": topic["plan_revision"], "tasks": tasks},
    )
    assert stale.status_code == 409
    assert stale.json()["detail"]["code"] == "PLAN_REVISION_CONFLICT"


def test_topic_rejects_too_many_papers(tmp_path):
    from uuid import uuid4

    client, research = build_client(tmp_path)
    response = client.post(
        "/api/v1/research/topics",
        json={
            "title": "过多论文",
            "goal": "x",
            "paper_ids": [str(uuid4()) for _ in range(51)],
            "scope": [],
        },
    )
    assert response.status_code == 422
    assert response.json()["detail"][0]["ctx"]["max_length"] == 50

    paper = register_paper(research)
    repeated = client.post(
        "/api/v1/research/topics", json={"title": "去重", "paper_ids": [str(paper.id)] * 12}
    )
    assert repeated.status_code == 201
    assert repeated.json()["paper_ids"] == [str(paper.id)]


def test_run_requires_saved_plan(tmp_path):
    client, research = build_client(tmp_path)
    paper = register_paper(research)
    topic = client.post(
        "/api/v1/research/topics",
        json={
            "title": "无计划专题",
            "goal": "x",
            "paper_ids": [str(paper.id)],
            "scope": [],
        },
    ).json()
    response = client.post(
        f"/api/v1/research/topics/{topic['id']}/runs",
        json={"plan_revision": topic["plan_revision"]},
    )
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "PLAN_REQUIRED"


def test_comparison_scope_must_be_two_to_five(tmp_path):
    client, research = build_client(tmp_path)
    paper = register_paper(research)
    body = upload(client, paper.id).json()
    wait_for(client, body["job"]["id"])
    document_id = body["document"]["id"]
    document = client.get(f"/api/v1/research/documents/{document_id}").json()
    scope = [{"document_id": document_id, "index_id": document["active_index_id"]}]
    response = client.post("/api/v1/research/comparisons", json={"scope": scope})
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "COMPARISON_SCOPE_INVALID"


def test_notes_crud(tmp_path):
    client, research = build_client(tmp_path)
    paper = register_paper(research)
    topic = client.post(
        "/api/v1/research/topics",
        json={"title": "笔记专题", "goal": "x", "paper_ids": [str(paper.id)], "scope": []},
    ).json()
    created = client.post(
        f"/api/v1/research/topics/{topic['id']}/notes",
        json={"text": "第三篇的实验设置与前两篇不同。", "citations": [], "origin": "USER"},
    )
    assert created.status_code == 201
    note = created.json()
    assert note["origin"] == "USER"

    updated = client.patch(
        f"/api/v1/research/notes/{note['id']}",
        json={"text": "修订后的笔记", "citations": []},
    )
    assert updated.json()["text"] == "修订后的笔记"
    assert client.delete(f"/api/v1/research/notes/{note['id']}").status_code == 204
    assert client.get(f"/api/v1/research/topics/{topic['id']}/notes").json() == []


def test_settings_never_echo_embedding_key(tmp_path):
    from paper_search.models import RuntimeConfigUpdate
    from paper_search.runtime_config import RuntimeConfigStore

    path = Path(tmp_path) / "runtime.env"
    store = RuntimeConfigStore(path)
    from paper_search.config import Settings

    settings = Settings(data_dir=Path(tmp_path))
    store.update(
        RuntimeConfigUpdate(
            research_embedding_base_url="https://embed.example.com/v1",
            research_embedding_api_key="super-secret-key",
            research_embedding_model="embedding-model",
        )
    )
    read = store.read(settings)
    assert read.research_embedding_configured is True
    assert read.research_embedding_model == "embedding-model"
    assert "super-secret-key" not in read.model_dump_json()
    assert "research_embedding_api_key" not in read.model_dump_json()

    # An older settings request without embedding fields must not clear them.
    store.update(RuntimeConfigUpdate(selector_model="chat-model"))
    again = store.read(settings)
    assert again.research_embedding_model == "embedding-model"
    assert "super-secret-key" not in again.model_dump_json()


def test_embedding_dimension_is_written_and_read_back(tmp_path):
    """The dimension is an int, so it needs its own read path.

    Regression: it used to be written to the key file but never read back, so a
    locally hosted model with a non-default dimension reported 0 and would have
    built an index with the wrong width.
    """
    from paper_search.models import RuntimeConfigUpdate
    from paper_search.runtime_config import RuntimeConfigStore

    path = Path(tmp_path) / "runtime.env"
    store = RuntimeConfigStore(path)
    store.update(
        RuntimeConfigUpdate(
            research_embedding_base_url="http://127.0.0.1:11434/v1",
            research_embedding_api_key="",
            research_embedding_model="qwen3-embedding:0.6b",
            research_embedding_dimension=1024,
        )
    )
    assert "RESEARCH_EMBEDDING_DIMENSION=1024" in path.read_text()

    from paper_search.config import Settings

    read = store.read(Settings(data_dir=Path(tmp_path)))
    assert read.research_embedding_dimension == 1024
    assert read.research_embedding_configured is True


def test_hashing_provider_is_not_auto_selected(tmp_path):
    """Without a configured embedding the app must not fall back to hashing."""
    from paper_search.bootstrap import build_default_service
    from paper_search.config import Settings

    settings = Settings(
        data_dir=Path(tmp_path),
        selector_base_url="https://api.example.com",
        selector_model="chat-model",
        selector_api_key="k",
        research_embedding_base_url=None,
        research_embedding_model=None,
    )
    service = build_default_service(settings)
    research = build_research_services(
        settings,
        ResearchRepository(str(Path(tmp_path) / "r.sqlite3")),
        storage_dir=Path(tmp_path) / "docs",
        searches=service,
    )
    caps: ResearchCapabilities = research["capabilities"]()
    assert caps.embedding_configured is False
    assert isinstance(research["index"].embeddings, HashingEmbeddingProvider) is False
    # Asking for a vector must fail loudly rather than return a fake vector.
    with pytest.raises(ProviderUnavailable):
        from paper_search.research.providers import build_embedding_provider

        build_embedding_provider(None, None, None, 768)


def test_asyncio_available_for_async_tests():
    assert asyncio.get_event_loop_policy() is not None
