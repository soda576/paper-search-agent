"""Supported synthesized relations survive real provider decoding and citation filtering."""

import json
import re

import httpx
import pytest

from paper_search.research.models import ComparisonField, DocumentScope
from paper_search.research.providers import OpenAICompatibleResearchModel
from tests.research import fakes
from tests.research.test_repair_regressions import build_real_stack


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["qa", "comparison"])
async def test_generator_decodes_complete_relation_supported_by_two_same_paper_passages(tmp_path, mode):
    services, repo, _ = build_real_stack(tmp_path)
    scopes, papers = [], []
    for name, scale in [("Atlas", "amber"), ("Boreal", "blue")]:
        candidate = fakes.fixture_paper(name)
        paper = repo.register_paper(candidate, [f"fixture:{name}"])
        doc = services["documents"].import_pdf(
            paper.id,
            fakes.write_pdf(
                [[f"{name} is the evaluation dataset."], [f"Its corresponding scale is {scale}."]]
            ),
            name + ".pdf",
        )
        ready = await services["documents"].ingest(doc.id, fakes.job_context(), services["index"])
        scopes.append(DocumentScope(document_id=ready.id, index_id=ready.active_index_id))
        papers.append(paper)
    calls = []

    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        prompt = body["messages"][-1]["content"]
        blocks = re.findall(
            r"\[(\d+)\] paper=([^ ]+) page=\d+\n(.*?)(?=\n\n\[|\n\nAnswer with|\n\nPaper ids:)", prompt, re.S
        )
        records = []
        for paper, name, scale in zip(papers, ["Atlas", "Boreal"], ["amber", "blue"], strict=True):
            refs = []
            for quote in [f"{name} is the evaluation dataset.", f"Its corresponding scale is {scale}."]:
                found = next(
                    (
                        (int(i), text)
                        for i, pid, text in blocks
                        if pid == str(paper.id) and fakes_quote(quote, text)
                    ),
                    None,
                )
                if found is not None:
                    refs.append({"passage": found[0], "quote": quote})
            if not refs:
                continue
            assert len(refs) == 2
            text = f"{name} uses the {scale} scale."
            records.append(
                {"field": "DATASET", "paper_id": str(paper.id), "value": text, "references": refs}
                if mode == "comparison"
                else {"text": text, "kind": "PAPER_FACT", "citations": refs}
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps({"cells" if mode == "comparison" else "claims": records})
                        },
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 30},
            },
        )

    model = OpenAICompatibleResearchModel(
        "https://offline.invalid", "fixture", None, transport=httpx.MockTransport(respond)
    )
    ctx = fakes.job_context()
    if mode == "qa":
        services["qa"].model = model
        answer = await services["qa"].answer("Explain the dataset and corresponding scale", scopes[:1], ctx)
        assert [c.text for c in answer.claims] == ["Atlas uses the amber scale."]
        assert len(answer.citations) == 2
    else:
        services["comparison"].model = model
        result = await services["comparison"].compare(
            scopes, [ComparisonField.DATASET], ctx, question="List every dataset and its corresponding scale"
        )
        assert [c.value for c in result.cells] == [
            "Atlas uses the amber scale.",
            "Boreal uses the blue scale.",
        ]
        assert all(c.status == "SUPPORTED" and len(c.citations) == 2 for c in result.cells)
    assert len(calls) == ctx.ledger.snapshot().model_calls == 1


def fakes_quote(quote, text):
    from paper_search.research.evidence import quote_is_substring

    return quote_is_substring(quote, text)
