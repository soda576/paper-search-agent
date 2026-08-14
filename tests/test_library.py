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
