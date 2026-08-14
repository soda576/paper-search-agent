import pytest
from pydantic import ValidationError

from paper_search.evaluation.cases import BenchmarkCase, QueryPlanningCase


def test_benchmark_truth_requires_source_url_and_verifier() -> None:
    with pytest.raises(ValidationError):
        BenchmarkCase.model_validate(
            {
                "benchmark_version": "v1",
                "case_id": "missing-source",
                "split": "development",
                "language": "zh",
                "query": "语音文本抑郁识别",
                "relevant_papers": [{"paper_id": "W1"}],
            }
        )


def test_query_planning_case_rejects_empty_query() -> None:
    with pytest.raises(ValidationError):
        QueryPlanningCase.model_validate(
            {
                "case_id": "empty",
                "query": " ",
                "expectation": {},
            }
        )
