import sqlite3
from uuid import UUID

from paper_search.models import LibraryFolderRead, LibraryPaperRead
from paper_search.repository import LibraryRepository, SearchRepository
from paper_search.summaries import PaperSummaryService


class LibraryConflict(RuntimeError):
    pass


class LibraryService:
    def __init__(
        self,
        repository: LibraryRepository,
        searches: SearchRepository,
        summaries: PaperSummaryService,
    ) -> None:
        self.repository = repository
        self.searches = searches
        self.summaries = summaries

    def folders(self) -> list[LibraryFolderRead]:
        return self.repository.folders()

    def create_folder(self, name: str) -> LibraryFolderRead:
        try:
            return self.repository.create_folder(name)
        except sqlite3.IntegrityError as error:
            raise LibraryConflict("FOLDER_NAME_EXISTS") from error

    def rename_folder(self, folder_id: int, name: str) -> LibraryFolderRead | None:
        try:
            return self.repository.rename_folder(folder_id, name)
        except sqlite3.IntegrityError as error:
            raise LibraryConflict("FOLDER_NAME_EXISTS") from error

    def delete_folder(self, folder_id: int) -> bool:
        return self.repository.delete_folder(folder_id)

    def papers(self, *, folder_id: int | None = None, query: str = "") -> list[LibraryPaperRead]:
        return self.repository.papers(folder_id=folder_id, query=query)

    def add_paper(
        self,
        search_id: UUID,
        paper_id: UUID,
        folder_id: int | None,
        new_folder_name: str | None = None,
    ) -> LibraryPaperRead | None:
        paper = self.searches.candidate(search_id, paper_id)
        if paper is None:
            return None
        return self.repository.save_paper(
            paper,
            folder_id=folder_id,
            new_folder_name=new_folder_name,
            summary=self.summaries.cached_for(paper),
        )

    def move_paper(self, paper_id: UUID, folder_id: int) -> LibraryPaperRead | None:
        return self.repository.move_paper(paper_id, folder_id)

    def remove_paper(self, paper_id: UUID) -> bool:
        return self.repository.remove_paper(paper_id)
