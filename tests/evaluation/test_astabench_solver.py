import json
from collections.abc import Sequence
from datetime import UTC, datetime
from uuid import uuid4

import httpx
import pytest

from paper_search.config import Settings
from paper_search.evaluation.adapters.astabench_official import (
    AstaBroadScorerCriteria,
    AstaPaperFinderCase,
    AstaPublicTask,
    AstaQueryType,
    AstaSpecificScorerCriteria,
)
from paper_search.evaluation.astabench_solver import (
    AstaSolverBridge,
    SemanticScholarCorpusIdResolver,
)
from paper_search.models import EvidenceLevel, PaperCandidate, PaperProvenance


class RecordingBackend:
    def __init__(self, candidates: Sequence[PaperCandidate]) -> None:
        self.candidates = candidates
        self.tasks: list[AstaPublicTask] = []

    async def search(self, task: AstaPublicTask) -> Sequence[PaperCandidate]:
        self.tasks.append(task)
        return self.candidates


@pytest.mark.asyncio
async def test_solver_boundary_never_exposes_hidden_scorer_criteria() -> None:
    hidden_marker = "HIDDEN_EXPECTED_ANSWER_212718077"
    case = AstaPaperFinderCase(
        query_id="semantic_2",
        query="clustering-based efficient attention",
        query_type=AstaQueryType.SEMANTIC,
        upstream_split="validation",
        upstream_version="v0.3.1",
        scorer_criteria=AstaBroadScorerCriteria(
            relevance_criteria=[
                {
                    "name": hidden_marker,
                    "description": hidden_marker,
                    "weight": 1.0,
                }
            ],
            known_to_be_good=("212718077",),
        ),
    )
    backend = RecordingBackend([_candidate("212718077", abstract="Verbatim evidence.")])

    output = await AstaSolverBridge(backend).solve_json(case.public_task())

    public_payload = backend.tasks[0].model_dump_json()
    assert hidden_marker not in public_payload
    assert "known_to_be_good" not in public_payload
    assert hidden_marker not in output
    assert json.loads(output)["output"]["results"][0]["paper_id"] == "212718077"


@pytest.mark.asyncio
async def test_solver_rejects_full_case_at_runtime() -> None:
    case = AstaPaperFinderCase(
        query_id="specific_7",
        query="the BART paper",
        query_type=AstaQueryType.SPECIFIC,
        upstream_split="validation",
        upstream_version="v0.3.1",
        scorer_criteria=AstaSpecificScorerCriteria(corpus_ids=("204960716",)),
    )
    bridge = AstaSolverBridge(RecordingBackend([]))

    with pytest.raises(TypeError, match="AstaPublicTask only"):
        await bridge.solve(case)  # type: ignore[arg-type]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query_id", "query_type", "criteria"),
    [
        (
            "semantic_2",
            AstaQueryType.SEMANTIC,
            AstaBroadScorerCriteria(
                relevance_criteria=[
                    {
                        "name": "Relevant topic",
                        "description": "The paper must address the topic.",
                        "weight": 1.0,
                    }
                ]
            ),
        ),
        (
            "metadata_4",
            AstaQueryType.METADATA,
            AstaSpecificScorerCriteria(corpus_ids=("226312159",)),
        ),
        (
            "specific_7",
            AstaQueryType.SPECIFIC,
            AstaSpecificScorerCriteria(corpus_ids=("204960716",)),
        ),
    ],
)
async def test_solver_dry_run_supports_all_official_query_types(
    query_id: str,
    query_type: AstaQueryType,
    criteria: AstaBroadScorerCriteria | AstaSpecificScorerCriteria,
) -> None:
    case = AstaPaperFinderCase(
        query_id=query_id,
        query=f"public query for {query_type.value}",
        query_type=query_type,
        upstream_split="validation",
        upstream_version="v0.3.1",
        scorer_criteria=criteria,
    )
    backend = RecordingBackend([_candidate("123", abstract="Source abstract.")])

    completion = await AstaSolverBridge(backend).solve(case.public_task())

    assert backend.tasks == [case.public_task()]
    assert completion.output.query_id == query_id
    assert completion.output.results[0].paper_id == "123"


@pytest.mark.asyncio
async def test_corpus_id_resolver_enriches_doi_candidate() -> None:
    candidate = _candidate("123", abstract="Source abstract.").model_copy(
        update={
            "doi": "10.18653/v1/2020.acl-main.703",
            "provenance": [
                PaperProvenance(
                    provider="openalex",
                    provider_work_id="W2982399380",
                    source_url="https://openalex.org/W2982399380",
                    query_id="q0",
                    provider_rank=1,
                    retrieved_at=datetime(2026, 7, 27, tzinfo=UTC),
                )
            ],
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/graph/v1/paper/batch"
        assert json.loads(request.content)["ids"] == [
            "DOI:10.18653/v1/2020.acl-main.703"
        ]
        return httpx.Response(
            200,
            json=[
                {
                    "corpusId": 204960716,
                    "url": "https://www.semanticscholar.org/paper/example",
                }
            ],
        )

    resolver = SemanticScholarCorpusIdResolver(
        Settings(semantic_scholar_api_key="test-key"),
        transport=httpx.MockTransport(handler),
    )

    resolved = await resolver.resolve([candidate])

    assert resolved[0] is not candidate
    assert resolved[0].provenance[-1].provider_work_id == "CorpusID:204960716"
    assert all(
        provenance.provider_work_id != "CorpusID:204960716"
        for provenance in candidate.provenance
    )


@pytest.mark.asyncio
async def test_corpus_id_resolver_retries_rate_limit(monkeypatch) -> None:
    candidate = _candidate("123", abstract="Source abstract.").model_copy(
        update={"arxiv_id": "2003.05997", "doi": None, "provenance": []}
    )
    attempts = 0

    async def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(
        "paper_search.evaluation.astabench_solver.asyncio.sleep",
        no_sleep,
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429)
        return httpx.Response(
            200,
            json=[
                {
                    "corpusId": 212718077,
                    "url": "https://www.semanticscholar.org/paper/example",
                }
            ],
        )

    resolver = SemanticScholarCorpusIdResolver(
        Settings(semantic_scholar_api_key="test-key"),
        transport=httpx.MockTransport(handler),
    )

    resolved = await resolver.resolve([candidate])

    assert attempts == 2
    assert resolved[0].provenance[-1].provider_work_id == "CorpusID:212718077"


@pytest.mark.asyncio
async def test_corpus_id_resolver_degrades_safely_on_provider_failure() -> None:
    candidate = _candidate("123", abstract="Source abstract.").model_copy(
        update={
            "doi": "10.1000/example",
            "provenance": [],
        }
    )
    resolver = SemanticScholarCorpusIdResolver(
        Settings(),
        transport=httpx.MockTransport(
            lambda request: httpx.Response(503, request=request)
        ),
    )

    resolved = await resolver.resolve([candidate])

    assert resolved[0].provenance == []


def _candidate(corpus_id: str, *, abstract: str | None) -> PaperCandidate:
    return PaperCandidate(
        id=uuid4(),
        doi=None,
        title="Source title",
        authors=(),
        year=2024,
        venue=None,
        abstract=abstract,
        source_url=f"https://example.test/{corpus_id}",
        evidence_level=EvidenceLevel.ABSTRACT if abstract else EvidenceLevel.METADATA,
        provenance=[
            PaperProvenance(
                provider="semantic_scholar",
                provider_work_id=f"CorpusID:{corpus_id}",
                source_url=f"https://example.test/{corpus_id}",
                query_id="q0",
                provider_rank=1,
                retrieved_at=datetime(2026, 7, 27, tzinfo=UTC),
            )
        ],
    )
