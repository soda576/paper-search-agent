"""Register papers from the existing search store and library into the research store.

Reuses the project's own trusted-identifier normalisation so that the same DOI or
arXiv id found in two different searches maps to one research paper. A matching
title alone never merges two papers.
"""

from uuid import UUID

from paper_search.literature.candidate_pool import (
    normalize_arxiv_id,
    normalize_doi,
    normalize_openalex_id,
    normalize_pmid,
)
from paper_search.models import PaperCandidate
from paper_search.research.models import ResearchPaper
from paper_search.research.repository import ResearchRepository


def trusted_aliases(candidate: PaperCandidate) -> list[str]:
    """Collect only high-confidence identifiers for alias matching.

    Titles and venues are deliberately excluded: two different papers can share a
    title, and merging them would corrupt citation identity.
    """
    aliases: list[str] = []
    if candidate.doi and (doi := normalize_doi(candidate.doi)):
        aliases.append(f"doi:{doi}")
    if candidate.arxiv_id and (arxiv := normalize_arxiv_id(candidate.arxiv_id)):
        aliases.append(f"arxiv:{arxiv}")
    if candidate.pmid and (pmid := normalize_pmid(candidate.pmid)):
        aliases.append(f"pmid:{pmid}")
    if candidate.openalex_id and (openalex := normalize_openalex_id(candidate.openalex_id)):
        aliases.append(f"openalex:{openalex}")
    return aliases


class ResearchCatalog:
    """Bridges the existing search store with the research store."""

    def __init__(self, repository: ResearchRepository, searches, library=None) -> None:
        self.repository = repository
        self.searches = searches
        self.library = library

    def register_candidate(self, candidate: PaperCandidate) -> ResearchPaper:
        return self.repository.register_paper(candidate, trusted_aliases(candidate))

    def register_existing_paper(
        self,
        paper_id: UUID,
        search_id: UUID | None = None,
    ) -> ResearchPaper:
        """Read a paper from an existing search result or library entry.

        When `search_id` is given, `paper_id` must belong to that search. Otherwise
        existing research or candidate IDs resolve before the library and stored
        searches are consulted.
        """
        if search_id is None:
            existing = self.resolve(paper_id)
            if existing is not None:
                return existing
        candidate = self._lookup(paper_id, search_id)
        if candidate is None:
            raise LookupError(f"unknown paper {paper_id}")
        existing = self.repository.paper_by_candidate(paper_id)
        if existing is not None:
            return existing
        return self.register_candidate(candidate)

    def _lookup(self, paper_id: UUID, search_id: UUID | None) -> PaperCandidate | None:
        if search_id is not None and self.searches is not None:
            candidate = self.searches.repository.candidate(search_id, paper_id)
            if candidate is not None:
                return candidate
            raise LookupError(f"paper {paper_id} is not part of search {search_id}")
        if self.library is not None:
            for item in self.library.papers():
                if item.paper.id == paper_id:
                    return item.paper
        if self.searches is not None:
            for search in self.searches.recent(limit=200):
                candidate = self.searches.repository.candidate(search.id, paper_id)
                if candidate is not None:
                    return candidate
        raise LookupError(f"unknown paper {paper_id}")

    def resolve(self, paper_id: UUID) -> ResearchPaper | None:
        """Return the research paper for a research or original candidate id."""
        return self.repository.paper(paper_id) or self.repository.paper_by_candidate(paper_id)