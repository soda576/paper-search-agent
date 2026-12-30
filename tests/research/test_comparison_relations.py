import pytest

from paper_search.research.comparison import CellDraft, ComparisonDraft
from paper_search.research.models import ComparisonField, DocumentScope
from tests.research import fakes
from tests.research.test_repair_regressions import indexed_scope


@pytest.mark.asyncio
async def test_one_relation_uses_multiple_passages_without_foreign_paper(tmp_path):
    services, repo, _, paper, _, scope = await indexed_scope(tmp_path)
    passages = (await services["index"].retrieve("grounding NQ", scope, fakes.job_context())).passages
    method = next(i for i, p in enumerate(passages) if "optimizes" in p.chunk.text)
    result = next(i for i, p in enumerate(passages) if "41.2 EM" in p.chunk.text)
    draft = CellDraft.model_validate(
        {
            "field": "DATASET",
            "paper_id": str(paper.id),
            "value": "The evaluated NQ setup uses evidence grounding",
            "references": [
                {"passage": method, "quote": fakes.A_PAGE1_METHOD},
                {"passage": result, "quote": fakes.A_PAGE2_RESULT},
            ],
        }
    )
    cell = services["comparison"]._build_cell(ComparisonField.DATASET, paper.id, [draft], passages)
    assert len(cell.claims) == 1
    assert len(cell.claims[0].citation_ids) == 2
    assert len(cell.citations) == 2
    bad = CellDraft.model_validate(
        {
            **draft.model_dump(),
            "references": [*[r.model_dump() for r in draft.references], {"passage": 99, "quote": "bad"}],
        }
    )
    assert not services["comparison"]._build_cell(ComparisonField.DATASET, paper.id, [bad], passages).claims


@pytest.mark.asyncio
async def test_cross_paper_relationship_requires_both_sides_and_is_inference(tmp_path):
    services, repo, model, paper, _, scope = await indexed_scope(tmp_path)
    other = repo.register_paper(fakes.fixture_papers()["b"], ["doi:10.1000/b"])
    imported = services["documents"].import_pdf(other.id, fakes.fixture_pdf("b.pdf"), "b.pdf")
    ready = await services["documents"].ingest(imported.id, fakes.job_context(), services["index"])
    scope += [DocumentScope(document_id=ready.id, index_id=ready.active_index_id)]
    retrieval = await services["index"].retrieve("NQ HotpotQA", scope, fakes.job_context(), top_k=16)
    passages = services["index"].expand_context(retrieval, 16).passages
    # Both result passages exist verbatim in the supplied fixture PDFs.
    refs = [
        {"passage": i, "quote": fakes.A_PAGE2_RESULT if p.paper_id == paper.id else fakes.B_PAGE2_RESULT}
        for i, p in enumerate(passages)
        if "41.2 EM" in p.chunk.text or "29.4 EM" in p.chunk.text
    ]
    assert {passages[r["passage"]].paper_id for r in refs} == {paper.id, other.id}
    model.outputs = [
        ComparisonDraft.model_validate(
            {
                "relationships": [
                    {
                        "text": "The reported benchmarks differ",
                        "paper_ids": [str(paper.id), str(other.id)],
                        "citations": refs,
                    }
                ]
            }
        )
    ]
    comparison = await services["comparison"].compare(
        scope, [ComparisonField.DATASET], fakes.job_context(), retrieval=retrieval
    )
    assert len(comparison.model_dump().get("relationship_claims", [])) == 1
    assert comparison.relationship_claims[0].kind.value == "SYSTEM_INFERENCE"
    assert {c.paper_id for c in comparison.relationship_citations} == {paper.id, other.id}
    model.outputs = [
        ComparisonDraft.model_validate(
            {
                "relationships": [
                    {
                        "text": "Same relationship",
                        "paper_ids": [str(paper.id), str(other.id)],
                        "citations": refs[:1],
                    }
                ]
            }
        )
    ]
    rejected = await services["comparison"].compare(
        scope, [ComparisonField.DATASET], fakes.job_context(), retrieval=retrieval
    )
    assert not rejected.relationship_claims
