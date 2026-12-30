"""C9: semantic labels are distinct from verifiable answer anchors."""

import json
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from paper_search.research.completion import review_completion
from paper_search.research.models import AnswerRequirement, Citation, Claim
from paper_search.research.providers import OpenAICompatibleResearchModel
from tests.research import fakes
from tests.research.replay import load_replay
from tests.research.test_relation_witnesses import source


async def review_payload(claims, citations, requirements, payload):
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(payload)}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 7},
            },
        )

    model = OpenAICompatibleResearchModel(
        "https://offline.invalid", "fixture", None, transport=httpx.MockTransport(respond)
    )
    result = await review_completion(
        "Explain each corresponding role",
        claims,
        citations,
        model,
        fakes.job_context(),
        requirements=requirements,
    )
    assert len(calls) == 1
    return result


def c8_cases():
    root = Path(__file__).resolve().parents[2]
    run = load_replay(root / "artifacts/codex-c7-candidate-20261015/real/execution-01/run.json")
    for event in run["events"]:
        p = event["payload"]
        if event["kind"] == "MODEL_ATTEMPT" and p.get("purpose") == "COMPLETION":
            answer = next(a for a in run["answers"] if a["question_id"] == p["task_id"])
            task = next(t for t in run["state"]["plan"]["tasks"] if t["id"] == p["task_id"])
            yield answer, task, json.loads(p["response"]["choices"][0]["message"]["content"])


@pytest.mark.asyncio
async def test_c8_actual_reviews_do_not_turn_anchor_contract_failures_into_fact_gaps():
    total_pending = 0
    for answer, task, payload in c8_cases():
        result = await review_payload(
            [Claim.model_validate(c) for c in answer["claims"]],
            [Citation.model_validate(c) for c in answer["citations"]],
            [AnswerRequirement.model_validate(r) for r in task["answer_requirements"]],
            payload,
        )
        assert result.missing_evidence == []
        total_pending += len(getattr(result, "verification_errors", []))
    assert (
        total_pending > 0
    )  # Invalid narrow/paraphrased legacy anchors remain pending, never ANSWERED by fiat.


@pytest.mark.asyncio
async def test_explicit_c8_answer_anchors_accept_chinese_with_english_semantic_labels():
    for answer, task, payload in c8_cases():
        claims = {c["id"]: c for c in answer["claims"]}
        for check in payload["requirements"]:
            rid = check["requirement_id"]
            for w in check["witnesses"]:
                text = claims[w["claim_id"]]["text"]
                item = check["items"][w["item_index"]]
                w["answer_quote"] = text
                w["mapping"] = "DIRECT"
                if rid == "base":
                    anchors = ("MLlm-DR", "LLaMA-3-8B", "使用")
                elif rid == "construction":
                    anchors = ("GPT-4o", "训练数据集", "构造")
                elif rid == "metrics":
                    anchors = (item["subject"], "评价预测分数与真实值差异", "三个指标是")
                    w["mapping"] = "SHARED"
                elif rid == "stability":
                    anchors = (
                        ("稳定性实验", "LLaMA-3.2-8B", "版本表述为")
                        if w["item_index"] == 0
                        else ("正文", "LLaMA-3-8B", "表述不同")
                    )
                elif rid == "nig-outputs":
                    anchors = ("NIG 分布", item["target"], "输出")
                elif rid == "score-role":
                    anchors = ("δ", "预测的连续抑郁分数", "是")
                elif rid == "precision-role":
                    anchors = ("γ", "虚拟观测数（估计器的精度尺度）", "是")
                else:
                    anchors = (
                        "α" if w["item_index"] == 0 else "β",
                        "形状" if w["item_index"] == 0 else "尺度",
                        "分别决定",
                    )
                    w["mapping"] = "RESPECTIVE"
                w.update(zip(("subject_quote", "target_quote", "relation_quote"), anchors, strict=True))
        result = await review_payload(
            [Claim.model_validate(c) for c in answer["claims"]],
            [Citation.model_validate(c) for c in answer["citations"]],
            [AnswerRequirement.model_validate(r) for r in task["answer_requirements"]],
            payload,
        )
        assert result.complete and not result.missing_evidence
        assert not getattr(result, "verification_errors", [])


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [False, True])
async def test_different_entities_can_share_predicate_and_purpose_but_not_borrow_source_answer(bad):
    citation = source(uuid4(), "甲、乙用于计算速度")
    claim = Claim(text="甲、乙" if bad else "甲、乙用于计算速度", citation_ids=[citation.id])
    req = AnswerRequirement(
        id="purpose", description="Explain both entities and their purpose", paper_ids=[citation.paper_id]
    )
    payload = {
        "requirements": [
            {
                "requirement_id": req.id,
                "complete": True,
                "supported": True,
                "claim_ids": [str(claim.id)],
                "items": [
                    {"subject": "A entity", "target": "speed calculation"},
                    {"subject": "B entity", "target": "speed calculation"},
                ],
                "witnesses": [
                    {
                        "item_index": i,
                        "claim_id": str(claim.id),
                        "answer_quote": "甲、乙用于计算速度",
                        "relation": "used to compute speed",
                        "subject_quote": subject,
                        "target_quote": "计算速度",
                        "relation_quote": "用于",
                        "mapping": "SHARED",
                    }
                    for i, subject in enumerate(["甲", "乙"])
                ],
            }
        ]
    }
    result = await review_payload([claim], [citation], [req], payload)
    assert result.complete is not bad
    if bad:
        assert not result.missing_evidence and getattr(result, "verification_errors", [])


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["wrong_target", "source_anchor", "grouped", "reversed", "illegal_id"])
async def test_anchor_schema_does_not_disable_existing_mapping_guards(bad):
    text = "Atlas uses amber; Boreal uses blue"
    if bad == "grouped":
        text = "Atlas and Boreal use amber and blue"
    if bad == "reversed":
        text = "Atlas and Boreal respectively use blue and amber"
    citation = source(uuid4(), "Atlas uses amber; Boreal uses blue")
    claim = Claim(text=text, citation_ids=[citation.id])
    req = AnswerRequirement(id="pairs", description="Map each item", paper_ids=[citation.paper_id])
    witnesses = [
        {
            "item_index": i,
            "claim_id": str(claim.id),
            "answer_quote": text,
            "relation": "uses",
            "subject_quote": subject,
            "target_quote": target,
            "relation_quote": "use" if bad in ("grouped", "reversed") else "uses",
            "mapping": "RESPECTIVE" if bad == "reversed" else "DIRECT",
        }
        for i, (subject, target) in enumerate([("Atlas", "amber"), ("Boreal", "blue")])
    ]
    if bad == "wrong_target":
        witnesses[0]["target_quote"] = "blue"
    if bad == "source_anchor":
        witnesses[0]["relation_quote"] = "a phrase only in source"
    if bad == "illegal_id":
        witnesses[0]["claim_id"] = str(uuid4())
    payload = {
        "requirements": [
            {
                "requirement_id": req.id,
                "complete": True,
                "supported": True,
                "claim_ids": [str(claim.id)],
                "items": [{"subject": "Atlas", "target": "amber"}, {"subject": "Boreal", "target": "blue"}],
                "witnesses": witnesses,
            }
        ]
    }
    result = await review_payload([claim], [citation], [req], payload)
    assert not result.complete
