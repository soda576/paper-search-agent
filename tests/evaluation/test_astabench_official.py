import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from paper_search.evaluation.adapters.astabench_official import (
    AstaBroadScorerCriteria,
    AstaPaperFinderCase,
    AstaPublicTask,
    AstaQueryType,
    AstaSpecificScorerCriteria,
    build_astabench_completion,
    build_astabench_completion_from_tool_payload,
    load_astabench_official_cases,
)
from paper_search.models import EvidenceLevel, PaperCandidate, PaperProvenance


def test_official_adapter_preserves_semantic_criteria_without_positive_ids(
    tmp_path: Path,
) -> None:
    source = tmp_path / "validation.json"
    source.write_text(
        json.dumps(
            [
                {
                    "input": {
                        "query_id": "semantic_43",
                        "query": "papers using constrained decoding",
                    },
                    "scorer_criteria": {
                        "known_to_be_good": [],
                        "known_to_be_bad": [],
                        "relevance_criteria": [
                            {
                                "name": "Constrained decoding",
                                "description": "The paper must use constrained decoding.",
                                "weight": 1.0,
                            }
                        ],
                    },
                }
            ]
        )
    )

    result = load_astabench_official_cases(
        source,
        upstream_split="validation",
        upstream_version="v0.3.1",
    )

    assert result.issues == ()
    assert len(result.cases) == 1
    case = result.cases[0]
    assert case.query_type is AstaQueryType.SEMANTIC
    assert isinstance(case.scorer_criteria, AstaBroadScorerCriteria)
    assert case.scorer_criteria.relevance_criteria[0].name == "Constrained decoding"


def test_official_adapter_preserves_exact_ids_for_metadata_and_specific(
    tmp_path: Path,
) -> None:
    source = tmp_path / "validation.json"
    source.write_text(
        json.dumps(
            [
                {
                    "input": {"query_id": "metadata_4", "query": "papers by an author"},
                    "scorer_criteria": {"corpus_ids": ["226312159", "14549281"]},
                },
                {
                    "input": {"query_id": "specific_7", "query": "the BART paper"},
                    "scorer_criteria": {"corpus_ids": ["204960716"]},
                },
            ]
        )
    )

    result = load_astabench_official_cases(
        source,
        upstream_split="validation",
        upstream_version="v0.3.1",
    )

    assert result.issues == ()
    assert [case.query_type for case in result.cases] == [
        AstaQueryType.METADATA,
        AstaQueryType.SPECIFIC,
    ]
    assert all(
        isinstance(case.scorer_criteria, AstaSpecificScorerCriteria)
        for case in result.cases
    )


def test_official_completion_uses_corpus_ids_verbatim_evidence_and_cutoff() -> None:
    case = AstaPaperFinderCase(
        query_id="semantic_2",
        query="clustering-based efficient attention",
        query_type=AstaQueryType.SEMANTIC,
        upstream_split="validation",
        upstream_version="v0.3.1",
        scorer_criteria=AstaBroadScorerCriteria(
            relevance_criteria=[
                {
                    "name": "Clustering",
                    "description": "Uses clustering in attention.",
                    "weight": 1.0,
                }
            ]
        ),
    )
    first = _candidate(
        corpus_id="212718077",
        title="Clustered Attention",
        year=2024,
        abstract="We cluster queries to reduce attention complexity.",
        match_reasons=("model-generated reason must not be exported",),
    )
    duplicate = _candidate(
        corpus_id="212718077",
        title="Duplicate",
        year=2024,
        abstract="Duplicate record.",
    )
    future = _candidate(
        corpus_id="999",
        title="Future paper",
        year=2026,
        abstract="Published after the benchmark boundary.",
    )
    missing_abstract = _candidate(
        corpus_id="888",
        title="No evidence",
        year=2024,
        abstract=None,
    )

    completion = build_astabench_completion(
        case.public_task(),
        [first, duplicate, future, missing_abstract],
    )

    assert completion.output.query_id == "semantic_2"
    assert [result.paper_id for result in completion.output.results] == ["212718077"]
    evidence = completion.output.results[0].markdown_evidence
    assert evidence == (
        "# Clustered Attention (2024)\n\n"
        "We cluster queries to reduce attention complexity."
    )
    assert "model-generated reason" not in evidence
    assert set(completion.model_dump()) == {"output"}


def test_build_completion_from_asta_tool_payload() -> None:
    task = AstaPublicTask(
        query_id="specific_7",
        query="BART by Lewis et al.",
        query_type=AstaQueryType.SPECIFIC,
    )

    completion = build_astabench_completion_from_tool_payload(
        task,
        {
            "data": [
                {
                    "corpusId": 204960716,
                    "title": "BART: Denoising Sequence-to-Sequence Pre-training",
                    "year": 2020,
                    "abstract": "A denoising autoencoder for sequence models.",
                }
            ]
        },
    )

    assert completion.output.results[0].paper_id == "204960716"
    assert "Denoising Sequence-to-Sequence" in (
        completion.output.results[0].markdown_evidence
    )


def test_specific_completion_returns_only_best_title_and_author_match() -> None:
    task = AstaPublicTask(
        query_id="specific_7",
        query="BART by Lewis et al.",
        query_type=AstaQueryType.SPECIFIC,
    )
    mbart = _candidate(
        corpus_id="210861178",
        title="Multilingual Denoising Pre-training for Neural Machine Translation",
        year=2020,
        abstract="Uses the BART objective.",
    )
    target = _candidate(
        corpus_id="204960716",
        title="BART: Denoising Sequence-to-Sequence Pre-training",
        year=2020,
        abstract="The BART paper.",
    ).model_copy(update={"authors": ("Mike Lewis", "Yinhan Liu")})

    completion = build_astabench_completion(task, [mbart, target])

    assert [result.paper_id for result in completion.output.results] == ["204960716"]


def _candidate(
    *,
    corpus_id: str,
    title: str,
    year: int | None,
    abstract: str | None,
    match_reasons: tuple[str, ...] = (),
) -> PaperCandidate:
    return PaperCandidate(
        id=uuid4(),
        doi=None,
        title=title,
        authors=(),
        year=year,
        venue=None,
        abstract=abstract,
        source_url=f"https://example.test/{corpus_id}",
        evidence_level=EvidenceLevel.ABSTRACT if abstract else EvidenceLevel.METADATA,
        provenance=[
            PaperProvenance(
                provider="semantic_scholar",
                provider_work_id=f"CorpusID:{corpus_id}",
                source_url=f"https://example.test/{corpus_id}",
                query_id="q0",
                provider_rank=1,
                retrieved_at=datetime(2026, 7, 27, tzinfo=UTC),
            )
        ],
        match_reasons=match_reasons,
    )
