import pytest
from pydantic import ValidationError

from paper_search.planning.models import (
    GeneratedQuery,
    ParsedSearchIntent,
    QualityConstraint,
    QualitySystem,
    QueryPurpose,
)


def test_intent_requires_original_query_as_q0() -> None:
    with pytest.raises(ValidationError):
        ParsedSearchIntent(
            original_query="multimodal depression",
            generated_queries=(
                GeneratedQuery(
                    query_id="q1",
                    text="speech depression",
                    language="en",
                    purpose=QueryPurpose.TOPIC,
                ),
            ),
        )


def test_quality_systems_remain_distinct() -> None:
    cas = QualityConstraint(
        system=QualitySystem.CAS,
        level="2_or_better",
        original_text="中科院二区及以上",
    )
    jcr = QualityConstraint(
        system=QualitySystem.JCR,
        level="Q2_or_better",
        original_text="JCR Q2以上",
    )

    assert cas.system is not jcr.system
