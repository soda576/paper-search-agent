from unittest.mock import AsyncMock

import pytest

from paper_search.planning.models import VerificationCriterion
from paper_search.ranking import original_work
from paper_search.verification.models import CriterionJudgement, CriterionVerdict
from tests.ranking.test_pre_ranker import candidate, intent_for


def example(query="查找 2017 年提出 Transformer 架构的论文"):
    criterion = VerificationCriterion(criterion_id="c0", kind="METHOD", value="self-attention")
    intent = intent_for(query, year_from=2017, year_to=2017).model_copy(
        update={"verification_criteria": (criterion,), "title_hint": "Attention Is All You Need"}
    )
    judgement = CriterionJudgement(
        criterion_id="c0", kind="METHOD", value=criterion.value,
        verdict="UNKNOWN", reason="No evidence in abstract", evidence_level="ABSTRACT",
    )
    paper = candidate(
        year=2017, title="Attention Is All You Need",
        abstract="We propose a new architecture, the Transformer, based on attention.",
    ).model_copy(update={"arxiv_id": "1706.03762", "criterion_judgements": [judgement]})
    return intent, paper


@pytest.mark.asyncio
async def test_uses_paper_text_and_preserves_source_abstract(monkeypatch):
    intent, paper = example()
    fetch = AsyncMock(return_value=["Our architecture uses self-attention."])
    monkeypatch.setattr(original_work, "_read_opening", fetch)
    result = await original_work.verify_original(intent, [paper])
    fetch.assert_awaited_once_with(paper.arxiv_id, paper.title)
    assert result.id == paper.id and result.abstract == paper.abstract
    assert result.criterion_judgements[0].verdict is CriterionVerdict.SUPPORT
    assert result.criterion_judgements[0].evidence_level == "FULL_TEXT"
    assert "原文第 1 页" in result.criterion_judgements[0].reason
    assert paper.criterion_judgements[0].verdict is CriterionVerdict.UNKNOWN


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["wrong year", "followup", "ordinary topic", "missing judgement"])
async def test_no_unverified_promotion_or_pdf_request(monkeypatch, change):
    query = (
        "搜索使用 Transformer 的相关论文" if change == "ordinary topic" else "哪篇论文提出 Transformer 架构"
    )
    intent, paper = example(query)
    updates = {
        "wrong year": {"year": 2018},
        "followup": {"abstract": "We propose an extension of the Transformer using self-attention."},
        "ordinary topic": {}, "missing judgement": {"criterion_judgements": []},
    }
    fetch = AsyncMock()
    monkeypatch.setattr(original_work, "_read_opening", fetch)
    assert await original_work.verify_original(intent, [paper.model_copy(update=updates[change])]) is None
    fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_unresolved_and_negated_text_remain_unverified(monkeypatch):
    intent, paper = example()
    fetch = AsyncMock(return_value=["Our model operates without self-attention."])
    monkeypatch.setattr(original_work, "_read_opening", fetch)
    assert await original_work.verify_original(intent, [paper, paper]) is None
    fetch.assert_awaited_once()


def test_desktop_does_not_require_an_unrequested_broader_topic():
    from paper_search.literature.search_service import SearchService

    intent, _ = example()
    topics = ("Transformer architecture", "sequence modeling")
    intent = intent.model_copy(update={
        "topics": topics, "methods": ("Transformer",),
        "semantic_query": "Transformer architecture using self-attention instead of recurrent networks",
        "verification_criteria": tuple(
            VerificationCriterion(criterion_id=f"c{i}", kind="TOPIC", value=topic)
            for i, topic in enumerate(topics)
        ),
    })
    required = [c.value for c in SearchService._desktop_intent(intent).verification_criteria if c.required]
    assert required == ["Transformer architecture"]


def test_known_work_does_not_require_a_planner_only_topic():
    from paper_search.literature.search_service import SearchService
    from paper_search.planning.models import QueryTaskType

    intent, _ = example("找出 2017 年提出 Transformer、用自注意力代替循环网络的那篇论文")
    topics = ("Transformer", "sequence modeling")
    intent = intent.model_copy(update={
        "task_type": QueryTaskType.KNOWN_PAPER, "topics": topics,
        "semantic_query": "Transformer using self-attention instead of recurrent networks",
        "verification_criteria": (*intent.verification_criteria, *(
            VerificationCriterion(criterion_id=f"c{i + 1}", kind="TOPIC", value=value)
            for i, value in enumerate(topics)
        )),
    })
    required = {c.value for c in SearchService._desktop_intent(intent).verification_criteria if c.required}
    assert required == {"Transformer", "self-attention"}


def test_named_architecture_is_not_a_prefixed_derivative():
    intent, paper = example()
    derivative = paper.model_copy(update={"abstract": "We propose Transformer-XL for long sequences."})
    assert original_work._contribution(intent, derivative) is None
