"""Rebuild C10/C12 text identity locally; never restore historical embeddings."""

import hashlib
import json
import struct
from pathlib import Path

from paper_search.models import PaperCandidate
from paper_search.research.chunking import chunk_pages, extract_pages
from paper_search.research.evidence import validate_citation
from paper_search.research.models import (
    Citation,
    DocumentIndex,
    DocumentRead,
    EvidenceAnswer,
    ResearchJobRead,
    ResearchState,
    TextChunk,
    TopicRead,
)
from paper_search.research.repository import ResearchRepository
from tests.research.replay import load_replay

ROOT = Path(__file__).resolve().parents[2]


def historical_repository(tmp_path, run_dir, *, synthetic_vectors=False):
    """Use durable run/cache JSON and hash-checked, read-only original PDFs.

    Optional unit vectors test query plumbing only, not semantic replay. C14
    supplies the original ranks/scores directly from its RETRIEVAL_TRACE.
    """
    run = load_replay(run_dir / "run.json")
    state = ResearchState.model_validate(run["state"])
    identities = json.loads((run_dir.parents[1] / "candidate-proposal.json").read_text())["paper_identities"]
    pdf_proposal = ROOT / "artifacts/codex-c15-inline-20261017/candidate-proposal.json"
    pdfs = json.loads(pdf_proposal.read_text())["papers"]
    repo = ResearchRepository(str(tmp_path / "research.sqlite3"))
    repo.migrate()
    chunks_by_id = {}
    for scope in state.scope:
        identity = next(i for i in identities if i["document_id"] == str(scope.document_id))
        original = next(p for p in pdfs if p["sha256"] == identity["pdf_sha256"])
        data = Path(original["pdf_path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == original["sha256"]
        pages = extract_pages(data)
        chunks = chunk_pages(pages, scope.index_id)
        assert len(pages) == original["pages"] and len(chunks) == original["chunks"]
        # Only identity/title metadata is needed; omitted catalog fields are
        # deliberately empty, not invented provider metadata.
        repo.register_paper(PaperCandidate(
            id=identity["paper_id"], title=identity["title"], arxiv_id=identity["arxiv_id"],
            doi=None, authors=(), year=None, venue=None, abstract=None,
            source_url="", evidence_level="METADATA",
        ), [])
        repo.save_document(DocumentRead(
            id=scope.document_id, paper_id=identity["paper_id"],
            version_hash=original["sha256"], original_name=Path(original["pdf_path"]).name,
            page_count=len(pages), status="READY", active_index_id=scope.index_id,
        ))
        repo.save_pages(scope.document_id, pages)
        repo.save_index(DocumentIndex(
            id=scope.index_id, document_id=scope.document_id, parser_version="offline-original-text",
            embedding_fingerprint="synthetic-unit-vector-NOT-original-embedding",
            embedding_dimension=2, status="READY", chunk_count=len(chunks),
        ))
        repo.store_chunks(scope.index_id, chunks)
        if synthetic_vectors:
            repo.store_vectors(scope.index_id, 2, [(c.id, struct.pack("2f", 1.0, 0.0)) for c in chunks])
        for chunk in chunks:
            page = pages[chunk.page - 1]
            assert page.normalized_text[chunk.span_start:chunk.span_end] == chunk.text
            chunks_by_id[chunk.id] = chunk

    cache = json.loads((ROOT / "artifacts/codex-c11-convergence-20261015/c10-cache.json").read_text())
    for entries in cache.values():
        for entry in entries:
            assert chunks_by_id[entry["id"]] == TextChunk.model_validate(entry)

    def check_references(value):
        if isinstance(value, dict):
            if value.get("chunk_id"):
                chunk = chunks_by_id[value["chunk_id"]]
                if "page" in value:
                    assert chunk.page == value["page"]
                if "paper_id" in value:
                    assert str(repo.index_owner(chunk.index_id)[1]) == value["paper_id"]
                if "index_id" in value:
                    assert str(chunk.index_id) == value["index_id"]
                if "document_id" in value:
                    assert str(repo.index_owner(chunk.index_id)[0]) == value["document_id"]
                if "text" in value:
                    assert (value["text"], value["span_start"], value["span_end"]) == (
                        chunk.text, chunk.span_start, chunk.span_end,
                    )
            for key, item in value.items():
                if key.endswith("chunk_ids"):
                    assert all(cid in chunks_by_id for cid in item)
                check_references(item)
        elif isinstance(value, list):
            for item in value:
                check_references(item)

    check_references(run)
    for ids in state.task_passage_ids.values():
        assert all(cid in chunks_by_id for cid in ids)
    for requirements in state.task_requirement_passage_ids.values():
        for ids in requirements.values():
            assert all(cid in chunks_by_id for cid in ids)
    for answer in run["answers"]:
        for raw in answer["citations"]:
            citation = Citation.model_validate(raw)
            assert validate_citation(citation, state.scope, repo) == (citation, "")
        repo.save_answer(state.job_id, EvidenceAnswer.model_validate(answer))
    repo.save_topic(TopicRead.model_validate_json((run_dir / "topic-plan.json").read_text()))
    repo.save_job(ResearchJobRead.model_validate(run["job"]), input_payload=run["input"])
    # Preserve original sequence numbers, including gaps, so new traces can be
    # distinguished from historical events without changing test assertions.
    with repo.transaction() as connection:
        connection.executemany(
            "INSERT INTO research_events (job_id,seq,kind,payload_json,created_at) VALUES (?,?,?,?,?)",
            [(e["job_id"], e["seq"], e["kind"], json.dumps(e["payload"]), e["created_at"])
             for e in run["events"]],
        )
    for audit in run["audits"]:
        repo.save_qa_audit(audit)
    return repo
