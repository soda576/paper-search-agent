"""C6: answer coverage must be witnessed in claims, not supplied by quotations."""

import json
from uuid import uuid4

import httpx
import pytest

from paper_search.research.completion import review_completion
from paper_search.research.models import AnswerRequirement, Citation, Claim
from paper_search.research.providers import OpenAICompatibleResearchModel
from tests.research import fakes
from tests.research.replay import load_replay


def source(paper, quote):
    return Citation(
        paper_id=paper,
        document_id=uuid4(),
        index_id=uuid4(),
        page=1,
        source_kind="TEXT_CHUNK",
        chunk_id="fixture",
        quoted_span=quote,
        span_start=0,
        span_end=len(quote),
    )


async def check(claims, citations, items, witnesses, *, papers=None):
    req = AnswerRequirement(
        id="relations",
        description="Explain each requested item and its corresponding role",
        paper_ids=papers or [citations[0].paper_id],
    )
    output = {
        "requirements": [
            {
                "requirement_id": req.id,
                "complete": True,
                "supported": True,
                "claim_ids": [str(c.id) for c in claims],
                "items": items,
                "witnesses": witnesses,
            }
        ]
    }
    calls = []

    def respond(request):
        calls.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(output)}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 7},
            },
        )

    model = OpenAICompatibleResearchModel(
        "https://offline.invalid", "fixture", None, transport=httpx.MockTransport(respond)
    )
    ctx = fakes.job_context()
    result = await review_completion(
        "Explain each item and corresponding role", claims, citations, model, ctx, requirements=[req]
    )
    assert len(calls) == ctx.ledger.snapshot().model_calls == ctx.ledger.snapshot().http_requests == 1
    return result


def witness(index, claim, quote, relation="uses"):
    return {"item_index": index, "claim_id": str(claim.id), "answer_quote": quote, "relation": relation}


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["source_only", "missing_item", "wrong_pair", "unknown_id", "no_witness"])
async def test_valid_provider_payload_cannot_complete_unexpressed_pairings(bad):
    paper = uuid4()
    citation = source(paper, "Atlas uses amber; Boreal uses blue")
    text = "Atlas" if bad == "source_only" else "Atlas uses amber; Boreal uses blue"
    claim = Claim(text=text, citation_ids=[citation.id])
    items = [{"subject": "Atlas", "target": "amber"}, {"subject": "Boreal", "target": "blue"}]
    witnesses = [witness(0, claim, "Atlas uses amber"), witness(1, claim, "Boreal uses blue")]
    if bad == "missing_item":
        witnesses.pop()
    if bad == "wrong_pair":
        claim.text = "Atlas uses blue; Boreal uses amber"
        witnesses = [witness(0, claim, "Atlas uses blue"), witness(1, claim, "Boreal uses amber")]
    if bad == "unknown_id":
        witnesses[0]["claim_id"] = str(uuid4())
    if bad == "no_witness":
        witnesses = []
    review = await check([claim], [citation], items, witnesses)
    assert not review.complete and (review.missing_evidence or review.verification_errors)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text,quotes,relation",
    [
        ("Atlas uses amber; Boreal uses blue", ["Atlas uses amber", "Boreal uses blue"], "uses"),
        (
            "Atlas corresponds to amber. Boreal corresponds to blue.",
            ["Atlas corresponds to amber", "Boreal corresponds to blue"],
            "corresponds to",
        ),
        ("Atlas和Boreal分别采用amber和blue", ["Atlas和Boreal分别采用amber和blue"] * 2, "分别采用"),
    ],
)
async def test_explicit_or_equivalent_pairing_witnesses_pass(text, quotes, relation):
    paper = uuid4()
    citation = source(paper, "Atlas uses amber; Boreal uses blue")
    claim = Claim(text=text, citation_ids=[citation.id])
    review = await check(
        [claim],
        [citation],
        [{"subject": "Atlas", "target": "amber"}, {"subject": "Boreal", "target": "blue"}],
        [witness(i, claim, quote, relation) for i, quote in enumerate(quotes)],
    )
    assert review.complete


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit", [False, True])
async def test_grouped_roles_are_distinguished_from_explicit_respective_roles(explicit):
    paper = uuid4()
    citation = source(paper, "alpha is shape; beta is scale")
    text = "alpha和beta分别决定shape和scale" if explicit else "alpha和beta决定shape和scale"
    claim = Claim(text=text, citation_ids=[citation.id])
    review = await check(
        [claim],
        [citation],
        [{"subject": "alpha", "target": "shape"}, {"subject": "beta", "target": "scale"}],
        [witness(i, claim, text, "分别决定" if explicit else "决定") for i in range(2)],
    )
    assert review.complete is explicit


@pytest.mark.asyncio
async def test_cross_paper_witness_cannot_borrow_unrelated_claim_scope():
    a, b = uuid4(), uuid4()
    ca, cb = source(a, "North uses red"), source(b, "South uses green")
    relation = Claim(text="North corresponds to South", kind="SYSTEM_INFERENCE", citation_ids=[ca.id])
    unrelated = Claim(text="Other fact", citation_ids=[cb.id])
    review = await check(
        [relation, unrelated],
        [ca, cb],
        [{"subject": "North", "target": "South"}],
        [witness(0, relation, relation.text, "corresponds to")],
        papers=[a, b],
    )
    assert not review.complete


@pytest.mark.asyncio
async def test_non_paper_entity_relation_has_same_coverage_rules():
    paper = uuid4()
    citation = source(paper, "Marseille's station is Saint Charles; Lyon's station is Part Dieu")
    claim = Claim(text="Marseille's station is Saint Charles", citation_ids=[citation.id])
    items = [{"subject": "Marseille", "target": "Saint Charles"}, {"subject": "Lyon", "target": "Part Dieu"}]
    review = await check([claim], [citation], items, [witness(0, claim, claim.text, "station is")])
    assert not review.complete


@pytest.mark.asyncio
async def test_c5_frozen_name_only_claims_still_fail_with_new_valid_witness_schema():
    from pathlib import Path

    run = load_replay(Path("artifacts/codex-c4-report-20261015/real/execution-01/run.json"))
    cell = run["comparisons"][0]["cells"][0]
    claims = [Claim.model_validate(c) for c in cell["claims"]]
    citations = [Citation.model_validate(c) for c in cell["citations"]]
    items = [
        {"subject": c.text, "target": "BDI-II" if i < 2 else "PHQ-8"} for i, c in enumerate(claims)
    ]  # observed frozen case, never production constants
    witnesses = [witness(i, c, c.text, "uses") for i, c in enumerate(claims)]
    review = await check(claims, citations, items, witnesses)
    assert not review.complete


@pytest.mark.asyncio
async def test_multi_paper_requirement_accepts_separate_grounded_items():
    a, b = uuid4(), uuid4()
    ca, cb = source(a, "Atlas uses amber"), source(b, "Boreal uses blue")
    one = Claim(text="Atlas uses amber", citation_ids=[ca.id])
    two = Claim(text="Boreal uses blue", citation_ids=[cb.id])
    result = await check(
        [one, two],
        [ca, cb],
        [{"subject": "Atlas", "target": "amber"}, {"subject": "Boreal", "target": "blue"}],
        [witness(0, one, one.text), witness(1, two, two.text)],
        papers=[a, b],
    )
    assert result.complete


@pytest.mark.asyncio
async def test_respective_witness_with_reversed_mapping_is_not_accepted():
    citation = source(uuid4(), "Atlas uses amber; Boreal uses blue")
    claim = Claim(text="Atlas和Boreal分别采用blue和amber", citation_ids=[citation.id])
    result = await check(
        [claim],
        [citation],
        [{"subject": "Atlas", "target": "amber"}, {"subject": "Boreal", "target": "blue"}],
        [witness(i, claim, claim.text, "分别采用") for i in range(2)],
    )
    assert not result.complete


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "subjects,targets,relation,joiner",
    [
        (["Atlas", "Boreal"], ["amber", "blue"], "uses", "; "),
        (["alpha", "beta"], ["shape", "scale"], "is", "; "),
        (["Atlas", "Boreal"], ["amber", "blue"], "uses", " and "),
    ],
)
async def test_explicit_relations_accept_short_and_full_sentence_witnesses(
    subjects, targets, relation, joiner
):
    clauses = [f"{subject} {relation} {target}" for subject, target in zip(subjects, targets, strict=True)]
    text = joiner.join(clauses)
    citation = source(uuid4(), text)
    claim = Claim(text=text, citation_ids=[citation.id])
    items = [
        {"subject": subject, "target": target} for subject, target in zip(subjects, targets, strict=True)
    ]
    for quotes in [clauses, [text, text]]:
        result = await check(
            [claim], [citation], items, [witness(i, claim, quote, relation) for i, quote in enumerate(quotes)]
        )
        assert result.complete
