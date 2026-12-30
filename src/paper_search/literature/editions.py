from collections import defaultdict

from paper_search.literature.candidate_pool import normalize_title
from paper_search.models import PaperCandidate


def combine_editions(papers: list[PaperCandidate]) -> list[PaperCandidate]:
    """Join a verified preprint to its unambiguous publication after filtering."""
    groups = defaultdict(list)
    for i, paper in enumerate(papers):
        if paper.authors and paper.year:
            authors = tuple(normalize_title(a) for a in paper.authors)
            groups[normalize_title(paper.title), authors].append(i)

    merged = {}
    removed = set()
    for indices in groups.values():
        if len(indices) < 2:
            continue
        editions = [papers[i] for i in indices]
        preprints = [p for p in editions if p.arxiv_id and (
            p.venue_type == "repository" or (p.doi or "").startswith("10.48550/arxiv.")
        )]
        if len(preprints) != 1 or len({p.arxiv_id for p in editions if p.arxiv_id}) != 1:
            continue
        published = [p for p in editions if p not in preprints and (
            p.doi or (p.venue_type == "conference" and p.year == preprints[0].year and not p.pmid)
        )]
        if len(published) != 1 or len(editions) != 2:
            continue
        article, preprint = published[0], preprints[0]
        if not 0 <= article.year - preprint.year <= 2:
            continue
        merged[indices[0]] = article.model_copy(update={
            "arxiv_id": preprint.arxiv_id,
            "provenance": [*article.provenance, *preprint.provenance],
            "abstract": article.abstract or preprint.abstract,
        })
        removed.add(indices[1])
    return [merged.get(i, p) for i, p in enumerate(papers) if i not in removed]
