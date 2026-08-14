from uuid import uuid4

import pytest

from paper_search.evaluation.cases import (
    BenchmarkCase,
    BenchmarkPaper,
    BenchmarkSplit,
    CaseLanguage,
    LabelVerifier,
)
from paper_search.evaluation.external_test_runner import evaluate_external_test


def case(split: BenchmarkSplit) -> BenchmarkCase:
    return BenchmarkCase(
        benchmark_version="external-test",
        case_id=str(uuid4()),
        split=split,
        language=CaseLanguage.EN,
        query="find the relevant paper",
        relevant_papers=(
            BenchmarkPaper(
                paper_id="1706.03762",
                source_url="https://arxiv.org/abs/1706.03762",
                verified_by=LabelVerifier.HUMAN,
            ),
        ),
    )


@pytest.mark.asyncio
async def test_external_test_runner_rejects_non_test_split() -> None:
    with pytest.raises(ValueError, match="frozen test cases only"):
        await evaluate_external_test(
            [case(BenchmarkSplit.EXTERNAL_VALIDATION)],
            dataset_id="external",
            upstream_version="revision",
            system_version="working-tree",
        )
