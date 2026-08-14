import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from paper_search.evaluation.cases import (
    BenchmarkCase,
    BenchmarkPaper,
    BenchmarkSplit,
    CaseLanguage,
    LabelVerifier,
)


class DatasetValidationIssue(BaseModel):
    source_row_id: str
    code: str
    detail: str


class DatasetAdapterResult(BaseModel):
    cases: tuple[BenchmarkCase, ...]
    issues: tuple[DatasetValidationIssue, ...]


class _Input(BaseModel):
    query_id: str
    query: str


class _ScorerCriteria(BaseModel):
    known_to_be_good: tuple[str, ...] = ()
    corpus_ids: tuple[str, ...] = ()


class _SourceRow(BaseModel):
    input: _Input
    scorer_criteria: _ScorerCriteria


def load_astabench_paper_finder(
    path: Path,
    *,
    upstream_split: Literal["validation", "test"],
    upstream_version: str,
) -> DatasetAdapterResult:
    raw_rows = json.loads(path.read_text())
    if not isinstance(raw_rows, list):
        raise ValueError("AstaBench paper finder file must contain a JSON array")

    split = {
        "validation": BenchmarkSplit.EXTERNAL_VALIDATION,
        "test": BenchmarkSplit.EXTERNAL_TEST,
    }[upstream_split]
    cases: list[BenchmarkCase] = []
    issues: list[DatasetValidationIssue] = []

    for index, raw_row in enumerate(raw_rows):
        source_row_id = _source_row_id(raw_row, index)
        try:
            row = _SourceRow.model_validate(raw_row)
        except ValidationError as error:
            issues.append(
                DatasetValidationIssue(
                    source_row_id=source_row_id,
                    code="invalid_source_row",
                    detail=str(error),
                )
            )
            continue

        paper_ids = tuple(
            dict.fromkeys(
                (*row.scorer_criteria.known_to_be_good, *row.scorer_criteria.corpus_ids)
            )
        )
        if not paper_ids:
            issues.append(
                DatasetValidationIssue(
                    source_row_id=row.input.query_id,
                    code="missing_relevant_paper_ids",
                    detail="Neither known_to_be_good nor corpus_ids contains a paper ID.",
                )
            )
            continue

        papers = tuple(
            BenchmarkPaper(
                paper_id=paper_id,
                source_url=f"https://api.semanticscholar.org/graph/v1/paper/CorpusID:{paper_id}",
                verified_by=LabelVerifier.HUMAN,
            )
            for paper_id in paper_ids
        )
        cases.append(
            BenchmarkCase(
                benchmark_version=f"astabench:{upstream_version}",
                case_id=row.input.query_id,
                split=split,
                language=CaseLanguage.EN,
                query=row.input.query,
                relevant_papers=papers,
            )
        )

    return DatasetAdapterResult(cases=tuple(cases), issues=tuple(issues))


def _source_row_id(raw_row: object, index: int) -> str:
    if isinstance(raw_row, dict):
        input_value = raw_row.get("input")
        if isinstance(input_value, dict) and isinstance(input_value.get("query_id"), str):
            return input_value["query_id"]
    return f"row:{index}"
