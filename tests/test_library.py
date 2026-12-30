from paper_search.library import LibraryService
from paper_search.literature.candidate_pool import CandidatePool
from paper_search.models import SearchRead, SearchStatus
from paper_search.repository import LibraryRepository, SearchRepository, SummaryCacheRepository
from paper_search.summaries import PaperSummaryService
from tests.literature.test_candidate_pool import paper


def _service(tmp_path):
    database = str(tmp_path / "library.sqlite3")
    searches = SearchRepository(database)
    summaries = PaperSummaryService(searches, SummaryCacheRepository(database), None)
    return LibraryService(LibraryRepository(database), searches, summaries), searches


def test_default_folder_and_folder_lifecycle(tmp_path) -> None:
    service, _ = _service(tmp_path)

    assert [(folder.name, folder.paper_count) for folder in service.folders()] == [("未分类", 0)]
    folder = service.create_folder("  核心   阅读  ")
    renamed = service.rename_folder(folder.id, "方法论文")

    assert renamed is not None and renamed.name == "方法论文"
    assert service.delete_folder(folder.id) is True
    assert [folder.name for folder in service.folders()] == ["未分类"]


def test_library_paper_is_idempotent_moves_and_survives_refresh(tmp_path) -> None:
    service, searches = _service(tmp_path)
    candidate = CandidatePool().add(paper(title="Attention Is All You Need"), query_id="q0", rank=1)
    search = SearchRead(
        id="d2f94939-0532-46c9-886f-c4006d1d5056",
        query="transformer",
        top_k=5,
        status=SearchStatus.COMPLETED,
        provider_summary={},
        created_at="2026-08-11T00:00:00Z",
    )
    searches.save(search, [candidate])
    folder = service.create_folder("架构")

    first = service.add_paper(search.id, candidate.id, None)
    second = service.add_paper(search.id, candidate.id, folder.id)

    assert first is not None and first.folder_id == 1
    assert second is not None and second.folder_id == folder.id
    assert len(service.papers(query="attention")) == 1
    assert service.delete_folder(folder.id) is True
    assert service.papers()[0].folder_id == 1
    reopened = LibraryRepository(str(tmp_path / "library.sqlite3"))
    assert reopened.papers()[0].paper.title == "Attention Is All You Need"
    assert service.remove_paper(candidate.id) is True


def test_default_folder_cannot_be_deleted(tmp_path) -> None:
    service, _ = _service(tmp_path)

    try:
        service.delete_folder(1)
    except ValueError as error:
        assert str(error) == "DEFAULT_FOLDER_IMMUTABLE"
    else:
        raise AssertionError("default folder deletion should fail")


def test_create_and_save_folder_rolls_back_together_and_can_retry(tmp_path) -> None:
    import sqlite3

    import pytest

    service, searches = _service(tmp_path)
    candidate = CandidatePool().add(paper(title="Joint retrieval"), query_id="q0", rank=1)
    search = SearchRead(id="d2f94939-0532-46c9-886f-c4006d1d5056", query="retrieval",
                        top_k=5, status=SearchStatus.COMPLETED, provider_summary={},
                        created_at="2026-08-11T00:00:00Z")
    searches.save(search, [candidate])
    with sqlite3.connect(tmp_path / "library.sqlite3") as db:
        db.execute("CREATE TRIGGER fail_save BEFORE INSERT ON library_papers "
                   "BEGIN SELECT RAISE(ABORT, 'interrupted save'); END")
        with pytest.raises(sqlite3.IntegrityError, match="interrupted save"):
            service.add_paper(search.id, candidate.id, None, "检索方法")
        assert [folder.name for folder in service.folders()] == ["未分类"]
        db.execute("DROP TRIGGER fail_save")
    for _ in range(2):
        service.add_paper(search.id, candidate.id, None, "检索方法")
    assert [(f.name, f.paper_count) for f in service.folders()] == [("未分类", 0), ("检索方法", 1)]


def test_history_edits_survive_reopening_and_preserve_saved_papers(tmp_path) -> None:
    from datetime import UTC, datetime

    library, searches = _service(tmp_path)
    candidate = CandidatePool().add(paper(title="Retrieval survey"), query_id="q0", rank=1)
    run = SearchRead(
        id="d2f94939-0532-46c9-886f-c4006d1d5056",
        query="retrieval",
        top_k=5,
        status=SearchStatus.COMPLETED,
        provider_summary={},
        created_at=datetime.now(UTC),
    )
    searches.save(run, [candidate], cache_key="query")
    library.add_paper(run.id, candidate.id, None)
    assert searches.edit_history(run.id, "精读列表")
    reopened = SearchRepository(str(tmp_path / "library.sqlite3"))
    assert [(r.query, r.title) for r in reopened.recent()] == [("retrieval", "精读列表")]
    assert reopened.edit_history(run.id, None)
    assert searches.recent() == []
    assert searches.recent_search_id("query") is None
    assert searches.candidate(run.id, candidate.id) == candidate
    assert library.papers()[0].paper.id == candidate.id
