from types import SimpleNamespace
from uuid import uuid4

import pytest

from paper_search.research.models import Citation, Claim, ClaimKind, EvidenceAnswer
from paper_search.research.reports import ReportService


def test_new_report_collection_merges_only_exact_same_kind_and_sources():
    paper, document, index = uuid4(), uuid4(), uuid4()
    first = Citation(paper_id=paper, document_id=document, index_id=index, page=1, quoted_span='10 trials')
    second = first.model_copy(update={'id': uuid4(), 'page': 2, 'quoted_span': 'repeated 10 trials'})
    other = first.model_copy(update={'id': uuid4(), 'paper_id': uuid4(), 'document_id': uuid4()})
    claims = [
        Claim(text='Uses 10 trials', citation_ids=[first.id]),
        Claim(text=' Uses   10 trials ', citation_ids=[second.id]),
        Claim(text='Uses 11 trials', citation_ids=[first.id]),
        Claim(text='Does not use 10 trials', citation_ids=[first.id]),
        Claim(text='Uses 10 trials', kind=ClaimKind.AUTHOR_LIMITATION, citation_ids=[first.id]),
        Claim(text='Uses 10 trials', kind=ClaimKind.SYSTEM_INFERENCE, citation_ids=[first.id]),
        Claim(text='Uses 10 trials', citation_ids=[other.id]),
        Claim(text='Uses 10 trials on dataset A', citation_ids=[first.id]),
    ]
    answer = EvidenceAnswer(claims=claims, citations=[first, second, other])
    repo = SimpleNamespace(answers_for_job=lambda _: [answer])
    state = SimpleNamespace(job_id=uuid4(), plan=SimpleNamespace(tasks=[]), comparison_ids=[],
                            task_completion_reviews={}, missing_evidence=[])
    merged, citations, _ = ReportService(repo)._collect_evidence(state)
    assert len(merged) == 7
    assert merged[0].id == claims[0].id
    assert merged[0].citation_ids == [first.id, second.id]
    assert merged[1:] == claims[2:]
    assert citations == [first, second, other]
    assert answer.claims == claims
    assert answer.claims[0].citation_ids == [first.id]  # audit inputs untouched


@pytest.mark.asyncio
async def test_new_report_storage_and_markdown_agree_without_rewriting_history(tmp_path):
    from paper_search.research.models import ReportRead, ResearchState
    from paper_search.research.repository import ResearchRepository

    repo = ResearchRepository(str(tmp_path / 'research.sqlite3'))
    repo.migrate()
    state = ResearchState(topic_id=uuid4(), job_id=uuid4())
    citation = Citation(paper_id=uuid4(), document_id=uuid4(), index_id=uuid4(),
                        page=3, quoted_span='Exact source quote')
    first = Claim(text='Same claim', citation_ids=[citation.id])
    duplicate = first.model_copy(update={'id': uuid4(), 'text': ' Same   claim '})
    answer = EvidenceAnswer(claims=[first, duplicate], citations=[citation])
    repo.save_answer(state.job_id, answer)
    old = ReportRead(topic_id=state.topic_id, claims=[first, duplicate], citations=[citation],
                     markdown='Historical Markdown retained verbatim')
    repo.save_report(old)
    report = await ReportService(repo).write_report(state, None, review=False)
    reopened = ResearchRepository(repo.path)
    assert len(report.claims) == 1
    assert reopened.report(report.id) == report
    assert '1. Same claim [1]' in report.markdown
    assert '2. Same' not in report.markdown
    assert reopened.report(old.id) == old
    assert reopened.answers_for_job(state.job_id) == [answer]
