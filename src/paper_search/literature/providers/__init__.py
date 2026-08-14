"""External academic source adapters."""

from paper_search.literature.providers.arxiv import ArxivSource
from paper_search.literature.providers.pubmed import PubMedSource
from paper_search.literature.providers.semantic_scholar import SemanticScholarSource

__all__ = ["ArxivSource", "PubMedSource", "SemanticScholarSource"]
