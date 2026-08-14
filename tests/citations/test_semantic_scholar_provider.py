import httpx
import pytest

from paper_search.citations.models import RelationType
from paper_search.citations.providers.semantic_scholar import (
    SemanticScholarCitationProvider,
)
from paper_search.config import Settings
from paper_search.literature.providers.semantic_scholar import (
    SemanticScholarSource,
)
from paper_search.literature.sources import LiteratureSourceError
from paper_search.orchestration.budget import ApiCallLedger, AsyncRateGate
from tests.ranking.test_pre_ranker import candidate


@pytest.mark.asyncio
async def test_provider_fetches_bounded_reference_page_and_normalizes_paper() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/paper/CorpusID:123/references")
        assert request.url.params["limit"] == "5"
        assert request.headers["x-api-key"] == "test-secret"
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "citedPaper": {
                            "paperId": "related-id",
                            "corpusId": 456,
                            "externalIds": {"ArXiv": "2103.00020"},
                            "title": "Learning Transferable Visual Models",
                            "authors": [{"name": "A. Author"}],
                            "year": 2021,
                            "venue": "ICML",
                            "abstract": "Image text pre-training.",
                            "url": "https://www.semanticscholar.org/paper/related-id",
                            "openAccessPdf": None,
                        }
                    }
                ]
            },
        )

    source = SemanticScholarSource(
        Settings(semantic_scholar_api_key="test-secret"),
        transport=httpx.MockTransport(handler),
        rate_gate=AsyncRateGate(0),
    )
    seed = candidate(providers=("semantic_scholar",))
    seed.provenance[0].provider_work_id = "CorpusID:123"
    ledger = ApiCallLedger(1)

    related = await SemanticScholarCitationProvider(source).related(
        seed,
        limit=5,
        ledger=ledger,
    )

    assert ledger.used == 1
    assert related[0].relation_type is RelationType.REFERENCES
    assert related[0].paper.arxiv_id == "2103.00020"


@pytest.mark.asyncio
async def test_provider_fetches_papers_that_cite_the_seed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/paper/CorpusID:123/citations")
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "citingPaper": {
                            "paperId": "citing-id",
                            "corpusId": 789,
                            "externalIds": {},
                            "title": "A Paper Citing the Seed",
                            "authors": [],
                            "year": 2024,
                            "venue": "ACL",
                            "abstract": "This paper builds on the seed.",
                            "url": "https://www.semanticscholar.org/paper/citing-id",
                            "openAccessPdf": None,
                        }
                    }
                ]
            },
        )

    source = SemanticScholarSource(
        Settings(),
        transport=httpx.MockTransport(handler),
        rate_gate=AsyncRateGate(0),
    )
    seed = candidate(providers=("semantic_scholar",))
    seed.provenance[0].provider_work_id = "CorpusID:123"

    related = await SemanticScholarCitationProvider(source).related(
        seed,
        limit=5,
        ledger=ApiCallLedger(1),
        relation_type=RelationType.CITED_BY,
    )

    assert related[0].relation_type is RelationType.CITED_BY
    assert related[0].paper.provider_work_id == "CorpusID:789"


@pytest.mark.asyncio
async def test_provider_uses_doi_when_semantic_provenance_is_missing() -> None:
    requested_path = ""

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requested_path
        requested_path = request.url.path
        return httpx.Response(200, json={"data": []})

    source = SemanticScholarSource(
        Settings(),
        transport=httpx.MockTransport(handler),
        rate_gate=AsyncRateGate(0),
    )
    seed = candidate(providers=("openalex",))

    await SemanticScholarCitationProvider(source).related(
        seed,
        limit=5,
        ledger=ApiCallLedger(1),
    )

    assert requested_path.endswith("/paper/DOI:10.1000/example/references")


@pytest.mark.asyncio
async def test_provider_rejects_seed_without_compatible_identifier() -> None:
    source = SemanticScholarSource(Settings())
    seed = candidate(providers=("openalex",)).model_copy(
        update={"doi": None, "arxiv_id": None}
    )

    with pytest.raises(
        LiteratureSourceError,
        match="CITATION_SEED_UNRESOLVED",
    ):
        await SemanticScholarCitationProvider(source).related(
            seed,
            limit=5,
            ledger=ApiCallLedger(1),
        )
