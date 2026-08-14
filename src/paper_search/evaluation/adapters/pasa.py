import json
import re
from datetime import date, datetime
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError, field_validator

from paper_search.evaluation.adapters.astabench import (
    DatasetAdapterResult,
    DatasetValidationIssue,
)
from paper_search.evaluation.cases import (
    BenchmarkCase,
    BenchmarkPaper,
    BenchmarkSplit,
    CaseLanguage,
    LabelVerifier,
)
from paper_search.literature.candidate_pool import normalize_arxiv_id

_ARXIV_ID_PATTERN = re.compile(
    r"^(?P<year>\d{2})(?P<month>\d{2})\.\d{4,5}(?:v(?P<version>\d+))?$"
)


class _SourceMeta(BaseModel):
    published_time: str

    @field_validator("published_time")
    @classmethod
    def validate_published_time(cls, value: str) -> str:
        try:
            datetime.strptime(value, "%Y%m%d")
        except ValueError:
            raise ValueError("published_time must use YYYYMMDD") from None
        return value


class _SourceRow(BaseModel):
    qid: str = Field(min_length=1)
    question: str = Field(min_length=2)
    answer: tuple[str, ...]
    answer_arxiv_id: tuple[str, ...]
    source_meta: _SourceMeta

    @field_validator("qid")
    @classmethod
    def reject_blank_qid(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("qid must not be blank")
        return value


def _is_valid_arxiv_id(paper_id: str) -> bool:
    match = _ARXIV_ID_PATTERN.fullmatch(paper_id)
    if match is None:
        return False

    year = int(match["year"])
    month = int(match["month"])
    version = match["version"]
    return (
        1 <= month <= 12
        and (year > 7 or (year == 7 and month >= 4))
        and (version is None or int(version) >= 1)
    )


def _load_pasa_query(
    path: Path,
    *,
    upstream_version: str,
    split: BenchmarkSplit,
    label_verifier: LabelVerifier = LabelVerifier.HUMAN,
) -> DatasetAdapterResult:
    cases: list[BenchmarkCase] = []
    issues: list[DatasetValidationIssue] = []

    for index, raw_line in enumerate(path.read_text().splitlines()):
        source_row_id = f"row:{index}"
        try:
            raw_row = json.loads(raw_line)
            row = _SourceRow.model_validate(raw_row)
            source_row_id = row.qid
        except (json.JSONDecodeError, ValidationError) as error:
            issues.append(
                DatasetValidationIssue(
                    source_row_id=source_row_id,
                    code="invalid_source_row",
                    detail=str(error),
                )
            )
            continue

        if not row.answer_arxiv_id or not row.answer:
            issues.append(
                DatasetValidationIssue(
                    source_row_id=row.qid,
                    code="missing_relevant_paper_ids",
                    detail="answer and answer_arxiv_id must both be non-empty.",
                )
            )
            continue
        if len(row.answer) != len(row.answer_arxiv_id):
            issues.append(
                DatasetValidationIssue(
                    source_row_id=row.qid,
                    code="answer_alignment_mismatch",
                    detail="answer and answer_arxiv_id must have the same length.",
                )
            )
            continue

        invalid_id = next(
            (paper_id for paper_id in row.answer_arxiv_id if not _is_valid_arxiv_id(paper_id)),
            None,
        )
        if invalid_id is not None:
            issues.append(
                DatasetValidationIssue(
                    source_row_id=row.qid,
                    code="invalid_arxiv_id",
                    detail=f"answer_arxiv_id contains an invalid arXiv ID: {invalid_id}",
                )
            )
            continue

        cases.append(
            BenchmarkCase(
                benchmark_version=f"pasa:{upstream_version}",
                case_id=row.qid,
                split=split,
                language=CaseLanguage.EN,
                query=row.question,
                query_date=date.fromisoformat(
                    f"{row.source_meta.published_time[:4]}-"
                    f"{row.source_meta.published_time[4:6]}-"
                    f"{row.source_meta.published_time[6:]}"
                ),
                relevant_papers=tuple(
                    BenchmarkPaper(
                        paper_id=normalize_arxiv_id(paper_id) or paper_id,
                        title=title,
                        source_url=(
                            f"https://arxiv.org/abs/"
                            f"{normalize_arxiv_id(paper_id) or paper_id}"
                        ),
                        verified_by=label_verifier,
                    )
                    for title, paper_id in zip(
                        row.answer,
                        row.answer_arxiv_id,
                        strict=True,
                    )
                ),
            )
        )

    return DatasetAdapterResult(cases=tuple(cases), issues=tuple(issues))


def load_pasa_auto_scholar_query_dev(
    path: Path,
    *,
    upstream_version: str,
) -> DatasetAdapterResult:
    return _load_pasa_query(
        path,
        upstream_version=upstream_version,
        split=BenchmarkSplit.EXTERNAL_VALIDATION,
    )


def load_pasa_auto_scholar_query_test(
    path: Path,
    *,
    upstream_version: str,
) -> DatasetAdapterResult:
    return _load_pasa_query(
        path,
        upstream_version=upstream_version,
        split=BenchmarkSplit.EXTERNAL_TEST,
        label_verifier=LabelVerifier.ORGANIZER,
    )


def load_pasa_real_scholar_query(
    path: Path,
    *,
    upstream_version: str,
) -> DatasetAdapterResult:
    return _load_pasa_query(
        path,
        upstream_version=upstream_version,
        split=BenchmarkSplit.EXTERNAL_TEST,
    )
