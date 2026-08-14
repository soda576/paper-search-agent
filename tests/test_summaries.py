from dataclasses import replace

import pytest

from paper_search.literature.candidate_pool import CandidatePool
from paper_search.models import SearchRead, SearchStatus, SummaryStatus
from paper_search.repository import SearchRepository, SummaryCacheRepository
from paper_search.summaries import PaperSummaryService, SummaryProviderResult
from tests.literature.test_candidate_pool import paper


class FakeSummaryProvider:
    model = "deepseek-v4-flash"

    def __init__(self) -> None:
        self.calls = 0

    async def summarize(self, papers):
        self.calls += 1
        return SummaryProviderResult(
            summaries={
                item.id: f"该研究围绕{item.title}，仅根据摘要概括其研究问题与核心方法。"
                for item in papers
            },
            prompt_tokens=120,
            completion_tokens=30,
        )


def _saved_search(tmp_path, candidates):
    repository = SearchRepository(str(tmp_path / "search.sqlite3"))
    search = SearchRead(
        id="4f92e4ee-02d7-47c6-bc2a-ac8dd0d8243a",
        query="graph attention",
        top_k=5,
        status=SearchStatus.COMPLETED,
        provider_summary={},
        created_at="2026-08-11T00:00:00Z",
    )
    repository.save(search, candidates)
    return repository, search


@pytest.mark.asyncio
async def test_summary_uses_saved_candidates_and_cache(tmp_path) -> None:
    candidate = CandidatePool().add(paper(title="Graph Attention"), query_id="q0", rank=1)
    repository, search = _saved_search(tmp_path, [candidate])
    provider = FakeSummaryProvider()
    service = PaperSummaryService(
        repository,
        SummaryCacheRepository(str(tmp_path / "search.sqlite3")),
        provider,
    )

    first = await service.summarize(search.id, [candidate.id])
    second = await service.summarize(search.id, [candidate.id])

    assert first is not None and first.items[0].basis == "ABSTRACT"
    assert first.provider_calls == 1 and first.prompt_tokens == 120
    assert second is not None and second.items[0].cached is True
    assert second.provider_calls == 0
    assert provider.calls == 1


@pytest.mark.asyncio
async def test_missing_abstract_never_calls_provider(tmp_path) -> None:
    source = replace(paper(title="Metadata only"), abstract=None)
    candidate = CandidatePool().add(source, query_id="q0", rank=1)
    repository, search = _saved_search(tmp_path, [candidate])
    provider = FakeSummaryProvider()
    service = PaperSummaryService(
        repository,
        SummaryCacheRepository(str(tmp_path / "search.sqlite3")),
        provider,
    )

    result = await service.summarize(search.id, [candidate.id])

    assert result is not None
    assert result.items[0].status is SummaryStatus.ABSTRACT_UNAVAILABLE
    assert provider.calls == 0


@pytest.mark.asyncio
async def test_summary_rejects_paper_outside_saved_search(tmp_path) -> None:
    candidate = CandidatePool().add(paper(), query_id="q0", rank=1)
    repository, search = _saved_search(tmp_path, [candidate])
    service = PaperSummaryService(
        repository,
        SummaryCacheRepository(str(tmp_path / "search.sqlite3")),
        FakeSummaryProvider(),
    )

    with pytest.raises(ValueError, match="PAPER_NOT_IN_SEARCH"):
        await service.summarize(search.id, ["2ce0954d-8b07-49a6-897b-9d556ff8e8fe"])
