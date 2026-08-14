import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from paper_search.evaluation.adapters.astabench_official import (
    AstaBroadScorerCriteria,
    AstaPaperFinderCase,
    AstaQueryType,
    AstaRelevanceCriterion,
)
from paper_search.evaluation.fixed_ablation import (
    FixedAblationManifest,
    corpus_id_resolution_counts,
    percentile,
    recall_at,
    relevant_corpus_ids,
    select_fixed_cases,
)
from paper_search.models import EvidenceLevel, PaperCandidate, PaperProvenance


def semantic_case(case_id: str) -> AstaPaperFinderCase:
    return AstaPaperFinderCase(
        query_id=case_id,
        query="graph attention",
        query_type=AstaQueryType.SEMANTIC,
        upstream_split="validation",
        upstream_version="revision",
        scorer_criteria=AstaBroadScorerCriteria(
            known_to_be_good=("123",),
            relevance_criteria=(
                AstaRelevanceCriterion(
                    name="topic",
                    description="graph attention",
                    weight=1,
                ),
            ),
        ),
    )


def test_fixed_case_selection_checks_source_hash_and_order(
    tmp_path: Path,
) -> None:
    source = tmp_path / "validation.json"
    source.write_text(json.dumps([]))
    import hashlib

    manifest = FixedAblationManifest(
        dataset_id="asta",
        upstream_version="revision",
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        strata={"semantic": ("semantic_2", "semantic_7")},
    )

    selected = select_fixed_cases(
        (semantic_case("semantic_7"), semantic_case("semantic_2")),
        manifest,
        source_path=source,
    )

    assert [case.query_id for case in selected] == [
        "semantic_2",
        "semantic_7",
    ]


def test_fixed_case_selection_rejects_hash_drift(tmp_path: Path) -> None:
    source = tmp_path / "validation.json"
    source.write_text("[]")
    manifest = FixedAblationManifest(
        dataset_id="asta",
        upstream_version="revision",
        source_sha256="0" * 64,
        strata={"semantic": ("semantic_2",)},
    )

    with pytest.raises(ValueError, match="SHA-256"):
        select_fixed_cases(
            (semantic_case("semantic_2"),),
            manifest,
            source_path=source,
        )


def test_recall_uses_gold_only_after_runtime_output() -> None:
    case = semantic_case("semantic_2")

    assert relevant_corpus_ids(case) == frozenset({"123"})
    assert recall_at(("999", "123"), frozenset({"123"}), 1) == 0
    assert recall_at(("999", "123"), frozenset({"123"}), 2) == 1


def test_percentile_uses_nearest_rank() -> None:
    assert percentile([], 0.50) is None
    assert percentile([100, 200, 300, 400], 0.50) == 200
    assert percentile([100, 200, 300, 400], 0.95) == 400


def test_corpus_id_resolution_counts_separates_failure_and_no_identifier() -> None:
    before = (
        candidate("CorpusID:1"),
        candidate("W2", doi="10.1/two"),
        candidate("W3", arxiv_id="2401.00003"),
        candidate("W4"),
    )
    after = (
        before[0],
        candidate("CorpusID:2", doi="10.1/two"),
        before[2],
        before[3],
    )

    counts = corpus_id_resolution_counts(before, after)

    assert counts.candidate_count == 4
    assert counts.before_corpus_id_count == 1
    assert counts.resolution_requested_count == 2
    assert counts.resolved_count == 1
    assert counts.resolution_failed_count == 1
    assert counts.no_stable_identifier_count == 1
    assert counts.after_corpus_id_count == 2


def candidate(
    provider_work_id: str,
    *,
    doi: str | None = None,
    arxiv_id: str | None = None,
) -> PaperCandidate:
    return PaperCandidate(
        id=uuid4(),
        doi=doi,
        title="Paper",
        authors=(),
        year=2024,
        venue=None,
        abstract=None,
        source_url="https://example.test/paper",
        arxiv_id=arxiv_id,
        evidence_level=EvidenceLevel.METADATA,
        provenance=[
            PaperProvenance(
                provider="source",
                provider_work_id=provider_work_id,
                source_url="https://example.test/paper",
                query_id="q",
                provider_rank=1,
                retrieved_at=datetime(2026, 7, 30, tzinfo=UTC),
            )
        ],
    )
