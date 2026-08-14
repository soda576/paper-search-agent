import json
import re
from collections.abc import Sequence
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from paper_search.evaluation.adapters.astabench import DatasetValidationIssue
from paper_search.models import PaperCandidate

CorpusId = Annotated[str, StringConstraints(pattern=r"^\d+$")]
PAPER_FINDER_INSERTED_BEFORE = date(2025, 6, 1)
PAPER_FINDER_MAX_RESULTS = 250


class AstaQueryType(StrEnum):
    SEMANTIC = "semantic"
    METADATA = "metadata"
    SPECIFIC = "specific"


class AstaYearRange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: int | None = None
    end: int | None = None


class AstaRelevanceCriterion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    weight: float = Field(ge=0, le=1)


class AstaBroadScorerCriteria(BaseModel):
    model_config = ConfigDict(extra="forbid")

    known_to_be_good: tuple[CorpusId, ...] = ()
    known_to_be_bad: tuple[CorpusId, ...] = ()
    relevance_criteria: tuple[AstaRelevanceCriterion, ...]
    venue_must_be_one_of: tuple[str, ...] | None = None
    author_must_be_one_of: tuple[str, ...] | None = None
    year_must_be_in_range: AstaYearRange | None = None


class AstaSpecificScorerCriteria(BaseModel):
    model_config = ConfigDict(extra="forbid")

    corpus_ids: tuple[CorpusId, ...] = Field(min_length=1)


class AstaPublicTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_id: str
    query: str
    query_type: AstaQueryType
    inserted_before: date = PAPER_FINDER_INSERTED_BEFORE


class AstaPaperFinderCase(BaseModel):
    query_id: str
    query: str
    query_type: AstaQueryType
    upstream_split: Literal["validation", "test"]
    upstream_version: str
    scorer_criteria: AstaBroadScorerCriteria | AstaSpecificScorerCriteria
    inserted_before: date = PAPER_FINDER_INSERTED_BEFORE

    def public_task(self) -> AstaPublicTask:
        return AstaPublicTask(
            query_id=self.query_id,
            query=self.query,
            query_type=self.query_type,
            inserted_before=self.inserted_before,
        )


class AstaOfficialAdapterResult(BaseModel):
    cases: tuple[AstaPaperFinderCase, ...]
    issues: tuple[DatasetValidationIssue, ...]


class AstaPaperResult(BaseModel):
    paper_id: CorpusId
    markdown_evidence: str = Field(min_length=1)


class AstaAgentOutput(BaseModel):
    query_id: str | None = None
    results: tuple[AstaPaperResult, ...]


class AstaCompletion(BaseModel):
    output: AstaAgentOutput


def load_astabench_official_cases(
    path: Path,
    *,
    upstream_split: Literal["validation", "test"],
    upstream_version: str,
) -> AstaOfficialAdapterResult:
    raw_rows = json.loads(path.read_text())
    if not isinstance(raw_rows, list):
        raise ValueError("AstaBench paper finder file must contain a JSON array")

    cases: list[AstaPaperFinderCase] = []
    issues: list[DatasetValidationIssue] = []
    for index, raw_row in enumerate(raw_rows):
        source_row_id = _source_row_id(raw_row, index)
        try:
            cases.append(
                _parse_case(
                    raw_row,
                    upstream_split=upstream_split,
                    upstream_version=upstream_version,
                )
            )
        except (TypeError, ValueError, ValidationError) as error:
            issues.append(
                DatasetValidationIssue(
                    source_row_id=source_row_id,
                    code="invalid_official_source_row",
                    detail=str(error),
                )
            )

    return AstaOfficialAdapterResult(cases=tuple(cases), issues=tuple(issues))


def build_astabench_completion(
    task: AstaPublicTask,
    candidates: Sequence[PaperCandidate],
    *,
    max_results: int = PAPER_FINDER_MAX_RESULTS,
) -> AstaCompletion:
    if not 1 <= max_results <= PAPER_FINDER_MAX_RESULTS:
        raise ValueError(f"max_results must be between 1 and {PAPER_FINDER_MAX_RESULTS}")

    ordered_candidates = candidates
    if task.query_type is AstaQueryType.SPECIFIC:
        ordered_candidates = sorted(
            candidates,
            key=lambda candidate: -_specific_candidate_score(task.query, candidate),
        )

    results: list[AstaPaperResult] = []
    seen: set[str] = set()
    for candidate in ordered_candidates:
        corpus_id = _semantic_scholar_corpus_id(candidate)
        if (
            corpus_id is None
            or corpus_id in seen
            or candidate.year is None
            or candidate.year > task.inserted_before.year
            or (task.query_type is AstaQueryType.SEMANTIC and not candidate.abstract)
        ):
            continue

        evidence = f"# {candidate.title} ({candidate.year})"
        if candidate.abstract:
            evidence = f"{evidence}\n\n{candidate.abstract.strip()}"
        results.append(
            AstaPaperResult(
                paper_id=corpus_id,
                markdown_evidence=evidence,
            )
        )
        seen.add(corpus_id)
        if (
            task.query_type is AstaQueryType.SPECIFIC
            or len(results) == max_results
        ):
            break

    return AstaCompletion(
        output=AstaAgentOutput(query_id=task.query_id, results=tuple(results))
    )


def _specific_candidate_score(query: str, candidate: PaperCandidate) -> float:
    cleaned_query = re.sub(r"\bet\s+al\.?\b", "", query, flags=re.IGNORECASE)
    query_parts = re.split(r"\s+by\s+", cleaned_query, maxsplit=1, flags=re.IGNORECASE)
    title_hint = query_parts[0]
    author_hint = query_parts[1] if len(query_parts) == 2 else ""
    ignored = {"a", "an", "paper", "the"}
    expected_title = {
        token
        for token in re.findall(r"[a-z0-9]+", title_hint.casefold())
        if token not in ignored
    }
    actual_title = set(re.findall(r"[a-z0-9]+", candidate.title.casefold()))
    title_coverage = len(expected_title & actual_title) / max(1, len(expected_title))

    author_score = 0.0
    author_tokens = set(re.findall(r"[a-z0-9]+", author_hint.casefold()))
    if author_tokens:
        candidate_author_tokens = {
            token
            for author in candidate.authors
            for token in re.findall(r"[a-z0-9]+", author.casefold())
        }
        author_score = len(author_tokens & candidate_author_tokens) / len(author_tokens)
    return title_coverage + author_score


def build_astabench_completion_from_tool_payload(
    task: AstaPublicTask,
    payload: object,
    *,
    max_results: int = PAPER_FINDER_MAX_RESULTS,
) -> AstaCompletion:
    if not 1 <= max_results <= PAPER_FINDER_MAX_RESULTS:
        raise ValueError(f"max_results must be between 1 and {PAPER_FINDER_MAX_RESULTS}")

    papers = payload.get("data") if isinstance(payload, dict) else payload
    if isinstance(papers, dict):
        papers = [papers]
    if not isinstance(papers, list):
        papers = []

    results: list[AstaPaperResult] = []
    seen: set[str] = set()
    for paper in papers:
        if not isinstance(paper, dict):
            continue
        corpus_id = str(paper.get("corpusId", ""))
        title = paper.get("title")
        year = paper.get("year")
        if (
            not corpus_id.isdigit()
            or corpus_id in seen
            or not isinstance(title, str)
            or not isinstance(year, int)
            or year > task.inserted_before.year
        ):
            continue
        evidence = f"# {title.strip()} ({year})"
        abstract = paper.get("abstract")
        if isinstance(abstract, str) and abstract.strip():
            evidence = f"{evidence}\n\n{abstract.strip()}"
        results.append(
            AstaPaperResult(
                paper_id=corpus_id,
                markdown_evidence=evidence,
            )
        )
        seen.add(corpus_id)
        if len(results) == max_results:
            break

    return AstaCompletion(
        output=AstaAgentOutput(query_id=task.query_id, results=tuple(results))
    )


def _parse_case(
    raw_row: object,
    *,
    upstream_split: Literal["validation", "test"],
    upstream_version: str,
) -> AstaPaperFinderCase:
    if not isinstance(raw_row, dict):
        raise TypeError("Source row must be an object")
    raw_input = raw_row.get("input")
    raw_criteria = raw_row.get("scorer_criteria")
    if not isinstance(raw_input, dict) or not isinstance(raw_criteria, dict):
        raise TypeError("Source row must contain input and scorer_criteria objects")

    query_id = raw_input.get("query_id")
    query = raw_input.get("query")
    if not isinstance(query_id, str) or not isinstance(query, str):
        raise TypeError("input.query_id and input.query must be strings")

    query_type_value = query_id.split("_", 1)[0]
    query_type = AstaQueryType(query_type_value)
    if query_type is AstaQueryType.SEMANTIC:
        scorer_criteria: AstaBroadScorerCriteria | AstaSpecificScorerCriteria
        scorer_criteria = AstaBroadScorerCriteria.model_validate(raw_criteria)
    else:
        scorer_criteria = AstaSpecificScorerCriteria.model_validate(raw_criteria)

    return AstaPaperFinderCase(
        query_id=query_id,
        query=query,
        query_type=query_type,
        upstream_split=upstream_split,
        upstream_version=upstream_version,
        scorer_criteria=scorer_criteria,
    )


def _semantic_scholar_corpus_id(candidate: PaperCandidate) -> str | None:
    for provenance in candidate.provenance:
        prefix, separator, value = provenance.provider_work_id.partition(":")
        if (
            separator
            and prefix.casefold() == "corpusid"
            and value.isdigit()
        ):
            return value
    return None


def _source_row_id(raw_row: object, index: int) -> str:
    if isinstance(raw_row, dict):
        input_value = raw_row.get("input")
        if isinstance(input_value, dict) and isinstance(input_value.get("query_id"), str):
            return input_value["query_id"]
    return f"row:{index}"
