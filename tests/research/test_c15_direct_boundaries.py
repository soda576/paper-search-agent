"""DIRECT witnesses cannot borrow a predicate or a repeated tail entity."""

from uuid import uuid4

import pytest

from paper_search.research.models import Claim
from tests.research.test_relation_witnesses import check, source


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text,complete",
    [
        ("Atlas and Boreal are datasets. Atlas uses amber; Boreal uses blue.", True),
        ("Atlas uses blue; Boreal uses amber.", False),
        ("Atlas uses blue; Boreal uses amber. Atlas and Boreal are datasets.", False),
        ("Atlas uses blue; Boreal uses amber; Atlas and Boreal are datasets.", False),
        ("Atlas uses blue; Boreal uses amber and Atlas and Boreal are datasets.", False),
        ("Atlas and Boreal are datasets. Amber uses blue. Atlas amber; Boreal blue.", False),
        ("Atlas and Boreal are datasets. Amber uses blue. Atlas uses amber; Boreal uses blue.", True),
        ("amber is used by Atlas; blue is used by Boreal. Atlas and Boreal are datasets.", True),
        ("Atlas uses. amber; Boreal uses. blue.", False),
    ],
)
async def test_direct_relationship_is_local_with_unchanged_inventory_and_support(text, complete):
    citation = source(uuid4(), "Atlas uses amber; Boreal uses blue.")
    claim = Claim(text=text, citation_ids=[citation.id])
    items = [{"subject": "Atlas", "target": "amber"}, {"subject": "Boreal", "target": "blue"}]
    predicate = "is used by" if "is used by" in text else "uses"
    witnesses = [
        {
            "item_index": i,
            "claim_id": str(claim.id),
            "answer_quote": text,
            "relation": "uses",
            "mapping": "DIRECT",
            "subject_quote": item["subject"],
            "target_quote": item["target"],
            "relation_quote": predicate,
        }
        for i, item in enumerate(items)
    ]
    # check uses the actual model adapter and MockTransport, with complete/support=true.
    result = await check([claim], [citation], items, witnesses)
    assert result.complete is complete
    if not complete:
        assert result.verification_errors
        assert result.requirements[0].supported
