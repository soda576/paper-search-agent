import json
from datetime import date
from pathlib import Path

import pytest

from paper_search.literature.providers.local_bm25 import LocalBm25Source
from paper_search.literature.sources import LiteratureQuery


def write_corpus(path: Path) -> None:
    papers = [
        {
            "provider_work_id": "relevant",
            "title": "Multimodal Emotion Recognition with Cross-Modal Attention",
            "authors": ["Ada Lovelace"],
            "year": 2024,
            "venue": "Neurocomputing",
            "abstract": "Audio visual and text signals are fused for emotion recognition.",
            "doi": "10.1000/relevant",
            "source_url": "https://doi.org/10.1000/relevant",
        },
        {
            "provider_work_id": "generic",
            "title": "Emotion Recognition",
            "authors": ["Grace Hopper"],
            "year": 2020,
            "venue": "Other Journal",
            "abstract": "A generic unimodal classification study.",
            "doi": "10.1000/generic",
            "source_url": "https://doi.org/10.1000/generic",
        },
        {
            "provider_work_id": "unrelated",
            "title": "Graph Clustering",
            "authors": ["Alan Turing"],
            "year": 2025,
            "venue": "Graph Journal",
            "abstract": "Community detection in large networks.",
            "doi": "10.1000/unrelated",
            "source_url": "https://doi.org/10.1000/unrelated",
        },
    ]
    path.write_text(
        "".join(json.dumps(paper) + "\n" for paper in papers)
    )


@pytest.mark.asyncio
async def test_local_bm25_ranks_title_and_abstract_terms(tmp_path: Path) -> None:
    corpus = tmp_path / "papers.jsonl"
    write_corpus(corpus)
    source = LocalBm25Source(corpus)

    results = await source.search(
        LiteratureQuery(
            query="multimodal emotion recognition cross modal",
            limit=3,
        )
    )

    assert [paper.provider_work_id for paper in results[:2]] == [
        "relevant",
        "generic",
    ]
    assert all(paper.provider == "local_bm25" for paper in results)


@pytest.mark.asyncio
async def test_local_bm25_applies_date_author_and_venue_filters(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "papers.jsonl"
    write_corpus(corpus)
    source = LocalBm25Source(corpus)

    results = await source.search(
        LiteratureQuery(
            query="emotion recognition",
            published_before=date(2024, 10, 1),
            authors=("Ada Lovelace",),
            venues=("Neurocomputing",),
        )
    )

    assert [paper.provider_work_id for paper in results] == ["relevant"]


def test_local_bm25_rejects_empty_corpus(tmp_path: Path) -> None:
    corpus = tmp_path / "empty.jsonl"
    corpus.write_text("")

    with pytest.raises(ValueError, match="at least one"):
        LocalBm25Source(corpus)
