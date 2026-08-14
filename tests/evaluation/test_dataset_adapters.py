import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from paper_search.evaluation.adapters.astabench import load_astabench_paper_finder
from paper_search.evaluation.adapters.pasa import (
    load_pasa_auto_scholar_query_dev,
    load_pasa_auto_scholar_query_test,
    load_pasa_real_scholar_query,
)
from paper_search.evaluation.cases import BenchmarkSplit, EvaluationRole
from paper_search.evaluation.manifest import (
    DatasetManifestEntry,
    validate_dataset_file,
)


def test_manifest_rejects_invalid_sha256() -> None:
    with pytest.raises(ValidationError):
        DatasetManifestEntry.model_validate(
            {
                "dataset_id": "astabench-paper-finder-validation",
                "role": "external_validation",
                "source_url": "https://huggingface.co/datasets/allenai/asta-bench",
                "upstream_split": "validation",
                "upstream_version": "282834d58c0e9fcdee80caad6d9ae8110b672e51",
                "license": "Ai2 gated terms",
                "local_path": "data/evaluation-external/astabench/validation.json",
                "sha256": "not-a-sha256",
            }
        )


def test_checked_in_manifest_is_valid() -> None:
    manifest_path = Path("evaluation/datasets/manifest.json")
    entries = [DatasetManifestEntry.model_validate(item) for item in json.loads(manifest_path.read_text())]

    assert {entry.role for entry in entries} == {
        "development",
        "external_test",
        "external_validation",
        "historically_exposed_test",
    }
    auto_dev = next(
        entry
        for entry in entries
        if entry.dataset_id == "pasa-auto-scholar-query-dev"
    )
    assert auto_dev.upstream_split == "dev"
    assert auto_dev.role == "development"


def test_astabench_adapter_preserves_ids_and_external_validation_split(tmp_path: Path) -> None:
    source = tmp_path / "validation.json"
    source.write_text(
        json.dumps(
            [
                {
                    "input": {"query_id": "semantic_2", "query": "clustering attention"},
                    "scorer_criteria": {
                        "known_to_be_good": ["212718077"],
                        "known_to_be_bad": [],
                        "relevance_criteria": [],
                    },
                }
            ]
        )
    )

    result = load_astabench_paper_finder(
        source,
        upstream_split="validation",
        upstream_version="upstream-revision",
    )

    assert result.issues == ()
    assert len(result.cases) == 1
    case = result.cases[0]
    assert case.case_id == "semantic_2"
    assert case.split is BenchmarkSplit.EXTERNAL_VALIDATION
    assert case.relevant_papers[0].paper_id == "212718077"
    assert str(case.relevant_papers[0].source_url).endswith("/CorpusID:212718077")


def test_astabench_test_split_never_becomes_development(tmp_path: Path) -> None:
    source = tmp_path / "test.json"
    source.write_text(
        json.dumps(
            [
                {
                    "input": {"query_id": "specific_7", "query": "BART by Lewis et al."},
                    "scorer_criteria": {"corpus_ids": ["204960716"]},
                }
            ]
        )
    )

    result = load_astabench_paper_finder(
        source,
        upstream_split="test",
        upstream_version="upstream-revision",
    )

    assert result.cases[0].split is BenchmarkSplit.EXTERNAL_TEST
    assert result.cases[0].split is not BenchmarkSplit.DEVELOPMENT


def test_astabench_adapter_reports_unlabelled_rows_by_source_id(tmp_path: Path) -> None:
    source = tmp_path / "validation.json"
    source.write_text(
        json.dumps(
            [
                {
                    "input": {"query_id": "semantic_43", "query": "a valid query"},
                    "scorer_criteria": {
                        "known_to_be_good": [],
                        "known_to_be_bad": [],
                        "relevance_criteria": [],
                    },
                }
            ]
        )
    )

    result = load_astabench_paper_finder(
        source,
        upstream_split="validation",
        upstream_version="upstream-revision",
    )

    assert result.cases == ()
    assert result.issues[0].source_row_id == "semantic_43"
    assert result.issues[0].code == "missing_relevant_paper_ids"


def test_pasa_adapter_preserves_qid_and_arxiv_labels_as_external_test(tmp_path: Path) -> None:
    source = tmp_path / "test.jsonl"
    source.write_text(
        json.dumps(
            {
                "qid": "RealScholarQuery_7",
                "question": "Papers about trustworthy paper search",
                "answer": ["Paper One", "Paper Two"],
                "answer_arxiv_id": ["2309.04564", "2309.04565v2"],
                "source_meta": {"published_time": "20241001"},
            }
        )
        + "\n"
    )

    result = load_pasa_real_scholar_query(source, upstream_version="upstream-revision")

    assert result.issues == ()
    assert len(result.cases) == 1
    case = result.cases[0]
    assert case.case_id == "RealScholarQuery_7"
    assert case.split is BenchmarkSplit.EXTERNAL_TEST
    assert case.split is not BenchmarkSplit.DEVELOPMENT
    assert case.query_date is not None
    assert case.query_date.isoformat() == "2024-10-01"
    assert [paper.paper_id for paper in case.relevant_papers] == [
        "2309.04564",
        "2309.04565",
    ]
    assert [paper.title for paper in case.relevant_papers] == [
        "Paper One",
        "Paper Two",
    ]
    assert str(case.relevant_papers[0].source_url) == "https://arxiv.org/abs/2309.04564"


def test_pasa_auto_dev_maps_to_external_validation(tmp_path: Path) -> None:
    source = tmp_path / "dev.jsonl"
    source.write_text(
        json.dumps(
            {
                "qid": "AutoScholarQuery_7",
                "question": "Papers about trustworthy paper search",
                "answer": ["Paper One"],
                "answer_arxiv_id": ["2309.04564"],
                "source_meta": {"published_time": "20241001"},
            }
        )
        + "\n"
    )

    result = load_pasa_auto_scholar_query_dev(
        source,
        upstream_version="upstream-revision",
    )

    assert result.issues == ()
    assert result.cases[0].case_id == "AutoScholarQuery_7"
    assert result.cases[0].split is BenchmarkSplit.EXTERNAL_VALIDATION
    assert result.cases[0].split is not BenchmarkSplit.EXTERNAL_TEST


def test_pasa_auto_test_maps_to_external_test(tmp_path: Path) -> None:
    source = tmp_path / "test.jsonl"
    source.write_text(
        json.dumps(
            {
                "qid": "AutoScholarQuery_test_7",
                "question": "Papers about trustworthy paper search",
                "answer": ["Paper One"],
                "answer_arxiv_id": ["2309.04564"],
                "source_meta": {"published_time": "20241001"},
            }
        )
        + "\n"
    )

    result = load_pasa_auto_scholar_query_test(
        source,
        upstream_version="pinned-revision",
    )

    assert result.issues == ()
    assert result.cases[0].split is BenchmarkSplit.EXTERNAL_TEST


def test_frozen_pasa_roles_are_distinct() -> None:
    assert EvaluationRole.FROZEN_PUBLIC_TEST.value == "frozen_public_test"
    assert (
        EvaluationRole.HISTORICALLY_EXPOSED_TEST.value
        == "historically_exposed_test"
    )


def test_dataset_file_validation_checks_manifest_sha256(tmp_path: Path) -> None:
    dataset = tmp_path / "dev.jsonl"
    dataset.write_text('{"qid":"AutoScholarQuery_0"}\n')
    entry = DatasetManifestEntry(
        dataset_id="pasa-auto-scholar-query-dev",
        role="external_validation",
        source_url="https://example.com/dev.jsonl",
        upstream_split="validation",
        upstream_version="pinned-revision",
        license="not declared",
        local_path="dev.jsonl",
        sha256="4e21b17bf788e6da32b33c9a26f0ad5eceb701618f726b9e8985887e81fa14f7",
    )

    assert validate_dataset_file(entry, root=tmp_path) == entry.sha256

    dataset.write_text('{"qid":"changed"}\n')
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_dataset_file(entry, root=tmp_path)


def test_pasa_adapter_reports_missing_or_invalid_arxiv_ids_by_qid(tmp_path: Path) -> None:
    source = tmp_path / "test.jsonl"
    source.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "qid": "RealScholarQuery_missing",
                        "question": "Papers about trustworthy paper search",
                        "answer": [],
                        "answer_arxiv_id": [],
                        "source_meta": {"published_time": "20241001"},
                    }
                ),
                json.dumps(
                    {
                        "qid": "RealScholarQuery_invalid",
                        "question": "Papers about trustworthy paper search",
                        "answer": ["Invalid"],
                        "answer_arxiv_id": ["not-an-arxiv-id"],
                        "source_meta": {"published_time": "20241001"},
                    }
                ),
            ]
        )
        + "\n"
    )

    result = load_pasa_real_scholar_query(source, upstream_version="upstream-revision")

    assert result.cases == ()
    assert [(issue.source_row_id, issue.code) for issue in result.issues] == [
        ("RealScholarQuery_missing", "missing_relevant_paper_ids"),
        ("RealScholarQuery_invalid", "invalid_arxiv_id"),
    ]


def test_pasa_adapter_rejects_unknown_legacy_arxiv_archive_prefix(tmp_path: Path) -> None:
    source = tmp_path / "test.jsonl"
    source.write_text(
        json.dumps(
            {
                "qid": "RealScholarQuery_unknown_archive",
                "question": "Papers about trustworthy paper search",
                "answer": ["Unknown"],
                "answer_arxiv_id": ["foo/1234567"],
                "source_meta": {"published_time": "20241001"},
            }
        )
        + "\n"
    )

    result = load_pasa_real_scholar_query(source, upstream_version="upstream-revision")

    assert result.cases == ()
    assert [(issue.source_row_id, issue.code) for issue in result.issues] == [
        ("RealScholarQuery_unknown_archive", "invalid_arxiv_id"),
    ]


def test_pasa_adapter_rejects_semantically_invalid_modern_arxiv_ids(tmp_path: Path) -> None:
    source = tmp_path / "test.jsonl"
    source.write_text(
        "\n".join(
            json.dumps(
                {
                    "qid": qid,
                    "question": "Papers about trustworthy paper search",
                    "answer": ["Invalid"],
                    "answer_arxiv_id": [paper_id],
                    "source_meta": {"published_time": "20241001"},
                }
            )
            for qid, paper_id in (
                ("RealScholarQuery_invalid_month", "2313.04564"),
                ("RealScholarQuery_before_arxiv", "0000.0001"),
                ("RealScholarQuery_zero_version", "2309.04564v0"),
            )
        )
        + "\n"
    )

    result = load_pasa_real_scholar_query(source, upstream_version="upstream-revision")

    assert result.cases == ()
    assert [(issue.source_row_id, issue.code) for issue in result.issues] == [
        ("RealScholarQuery_invalid_month", "invalid_arxiv_id"),
        ("RealScholarQuery_before_arxiv", "invalid_arxiv_id"),
        ("RealScholarQuery_zero_version", "invalid_arxiv_id"),
    ]


def test_pasa_adapter_reports_blank_qid_with_row_index(tmp_path: Path) -> None:
    source = tmp_path / "test.jsonl"
    source.write_text(
        json.dumps(
            {
                "qid": " ",
                "question": "Papers about trustworthy paper search",
                "answer": ["Paper One"],
                "answer_arxiv_id": ["2309.04564"],
                "source_meta": {"published_time": "20241001"},
            }
        )
        + "\n"
    )

    result = load_pasa_real_scholar_query(source, upstream_version="upstream-revision")

    assert result.cases == ()
    assert [(issue.source_row_id, issue.code) for issue in result.issues] == [
        ("row:0", "invalid_source_row"),
    ]
