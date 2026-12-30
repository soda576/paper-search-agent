import pytest
from pydantic import ValidationError

from paper_search.models import CreateSearch, requested_paper_count


@pytest.mark.parametrize(("query", "expected"), [
    ("我想找十篇语音和文本论文", 10),
    ("请推荐二十五篇声音方向的论文", 25),
    ("想要一百零三篇文献", 103),
    ("Find 7 recent speech papers", 7),
    ("帮我搜索十篇同时使用语音和文本的论文", 10),
    ("查找一下 5 篇关于自注意力的论文", 5),
    ("查询一下十二篇文献", 12),
    ("找十篇关于语音的论文\n追加条件：2024 年以后", 10),
    ("找十篇关于语音的论文\n追加条件：改成三篇", 3),
    ("查找 2017 年的论文，被 10 篇文献引用", None),
])
def test_desktop_query_quantity(query, expected):
    assert requested_paper_count(query) == expected
    command = CreateSearch(query=query, desktop_mode="balanced", top_k=20)
    assert command.top_k == (expected or 20)
    assert CreateSearch(query=query, top_k=20).top_k == 20


def test_quantity_above_api_limit_is_explicit():
    with pytest.raises(ValidationError, match="250"):
        CreateSearch(query="找 251 篇文本检索论文", desktop_mode="deep")


def test_quota_counts_distinct_papers_with_joint_modality_evidence():
    from paper_search.literature.search_service import SearchService
    from paper_search.planning.models import VerificationCriterion
    from paper_search.ranking.evidence_reranker import EvidenceReranker
    from paper_search.ranking.pre_ranker import PreRanker
    from paper_search.verification.verifier import DeterministicVerifier
    from tests.ranking.test_pre_ranker import candidate, intent_for

    intent = intent_for("找十篇同时使用语音和文本模态的论文").model_copy(update={
        "verification_criteria": tuple(
            VerificationCriterion(criterion_id=f"c{i}", kind="MODALITY", value=value)
            for i, value in enumerate(["speech", "text"])
        )
    })
    records = [
        ("Speech and text fusion", "We fuse speech and text."),
        ("Speech and text fusion", "We fuse speech and text."),
        ("Speech vs. text", "We compare two multimodal approaches using speech and text separately."),
        ("Hate speech in text", "We combine written text and textual metadata."),
    ]
    papers = [candidate(candidate_id=f"00000000-0000-0000-0000-{i:012d}", title=title, abstract=abstract)
              for i, (title, abstract) in enumerate(records, 1)]
    ranked = EvidenceReranker(DeterministicVerifier(expand_modalities=True)).rank(
        intent, PreRanker().rank(intent, papers)
    )
    matches = SearchService._desktop_matches(None, intent, ranked)
    assert len(matches) == 1
    assert matches <= {papers[0].id, papers[1].id}


@pytest.mark.parametrize(("domain", "required"), [("", False), ("抑郁识别", True)])
def test_joint_modalities_only_add_a_topic_constraint_when_the_user_names_one(domain, required):
    from paper_search.literature.search_service import SearchService
    from paper_search.planning.models import VerificationCriterion
    from tests.ranking.test_pre_ranker import intent_for

    topic = "depression recognition" if domain else "spoken language processing"
    intent = intent_for(f"帮我搜索十篇同时使用语音和文本模态的{domain}论文").model_copy(update={
        "modalities": ("speech", "text"), "topics": (topic,),
        "verification_criteria": (
            VerificationCriterion(criterion_id="c0", kind="TOPIC", value=topic),
            VerificationCriterion(criterion_id="c1", kind="MODALITY", value="speech"),
            VerificationCriterion(criterion_id="c2", kind="MODALITY", value="text"),
        ),
    })
    checks = SearchService._desktop_intent(intent).verification_criteria
    assert [item.required for item in checks] == [required, True, True]
