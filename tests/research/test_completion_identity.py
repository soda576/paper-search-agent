import pytest

from paper_search.research.completion import CompletionReview
from paper_search.research.evidence import citation_from_passage
from paper_search.research.models import Claim
from tests.research import fakes
from tests.research.test_evidence_handoff import state_for
from tests.research.test_repair_regressions import indexed_scope


@pytest.mark.asyncio
async def test_review_receives_reliable_paper_identity(tmp_path):
    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    passage = (await services["index"].retrieve("evidence", scope, fakes.job_context())).passages[0]
    citation = citation_from_passage(passage, quoted_span=fakes.A_PAGE1_METHOD)
    claim = Claim(text="Some evidence", citation_ids=[citation.id])
    state = state_for(repo, paper, ready, scope, "Explain each fact")
    model.outputs = [CompletionReview(complete=True, claim_ids=[str(claim.id)])]
    await services["tools"]._review_completion(
        "Explain each fact", [claim], [citation], model, fakes.job_context(state.job_id), None, state
    )
    prompt = model.calls[-1][0]["content"]
    assert f'"{paper.id}": "{paper.candidate.title}"' in prompt
    assert str(paper.id) in prompt
