import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from paper_search.evaluation.cases import BenchmarkCase
from paper_search.evaluation.comparison_runner import (
    ComparisonStage,
    LiveComparisonBackend,
    StageReport,
    StageSearchOutput,
    candidate_paper_id_aliases,
    evaluate_comparison,
    evaluate_stage,
    load_benchmark_cases,
    main,
    replace_stage,
    stable_paper_id,
)
from paper_search.literature.snapshots import CandidatePoolSnapshotStore
from paper_search.literature.sources import LiteratureQuery, SourcePaper
from paper_search.models import (
    CreateSearch,
    EvidenceLevel,
    PaperCandidate,
    PaperProvenance,
)
from paper_search.orchestration.models import (
    ProviderCallStatus,
    SearchExecution,
    StopReason,
)
from paper_search.planning.models import PlanningWarning, QueryAnalysisTrace
from paper_search.planning.planner import QueryPlanner
from paper_search.planning.provider import OpenAICompatibleQueryAugmenter
from paper_search.planning.query_generator import QueryAugmentation
from paper_search.ranking.cross_encoder import CrossEncoderReranker
from paper_search.ranking.evidence_reranker import EvidenceReranker
from paper_search.ranking.pre_ranker import PreRanker
from paper_search.ranking.rrf_ranker import ReciprocalRankFusionRanker
from paper_search.verification.model_selector import (
    ModelVerificationTrace,
    SelectionOutcome,
)
from paper_search.verification.models import RelevanceBand, VerificationResult
from paper_search.verification.verifier import DeterministicVerifier


class RecordingSource:
    def __init__(self, name: str) -> None:
        self.name = name
        self.queries: list[LiteratureQuery] = []

    async def search(self, query: LiteratureQuery, *, ledger: object) -> list[SourcePaper]:
        self.queries.append(query)
        await ledger.reserve()
        return [
            SourcePaper(
                provider=self.name,
                provider_work_id=f"{self.name}:work",
                title="An Image is Worth 16x16 Words",
                authors=(),
                year=2020,
                venue=None,
                abstract=None,
                doi=None,
                arxiv_id="2010.11929",
                source_url="https://arxiv.org/abs/2010.11929",
            )
        ]


class FakeBackend:
    async def search(
        self, stage: ComparisonStage, case: BenchmarkCase
    ) -> StageSearchOutput:
        expected = case.relevant_papers[0].paper_id
        if stage is ComparisonStage.B0:
            return StageSearchOutput(paper_ids=(), api_calls=2, elapsed_ms=20)
        if stage is ComparisonStage.B1:
            return StageSearchOutput(
                paper_ids=(expected,), api_calls=2, elapsed_ms=25
            )
        if stage is ComparisonStage.B3:
            return StageSearchOutput(
                paper_ids=(expected,), api_calls=3, elapsed_ms=31
            )
        return StageSearchOutput(
            paper_ids=(expected, "unrelated"), api_calls=3, elapsed_ms=30
        )


class OneInfrastructureFailureBackend:
    async def search(
        self,
        stage: ComparisonStage,
        case: BenchmarkCase,
    ) -> StageSearchOutput:
        if case.case_id == "zh-transformer":
            return StageSearchOutput(
                paper_ids=(),
                api_calls=4,
                elapsed_ms=50,
                failed=True,
            )
        return StageSearchOutput(
            paper_ids=(case.relevant_papers[0].paper_id,),
            api_calls=4,
            elapsed_ms=50,
        )


@pytest.mark.asyncio
async def test_stage_report_excludes_infrastructure_failures_from_quality_metrics() -> None:
    cases = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[:2]

    report = await evaluate_stage(
        cases,
        OneInfrastructureFailureBackend(),
        ComparisonStage.B2,
    )

    assert report.case_count == 2
    assert report.quality_eligible_case_count == 1
    assert report.infrastructure_failed_case_count == 1
    assert report.macro_recall == 1
    assert report.micro_recall == 1
    assert report.failed_case_ids == ("zh-transformer",)
    assert [case.quality_eligible for case in report.cases] == [False, True]


def candidate(**changes: object) -> PaperCandidate:
    values: dict[str, object] = {
        "id": uuid4(),
        "doi": None,
        "title": "Paper",
        "authors": (),
        "year": 2020,
        "venue": None,
        "abstract": None,
        "source_url": "https://example.test/paper",
        "evidence_level": EvidenceLevel.METADATA,
        "provenance": [],
    }
    values.update(changes)
    return PaperCandidate.model_validate(values)


def test_stable_paper_id_prefers_arxiv_and_normalizes_arxiv_doi() -> None:
    assert stable_paper_id(candidate(arxiv_id="2103.00020", doi="10.1/other")) == "2103.00020"
    assert (
        stable_paper_id(candidate(doi="https://doi.org/10.48550/arXiv.2103.00020"))
        == "2103.00020"
    )


def test_candidate_aliases_include_semantic_scholar_corpus_id() -> None:
    paper = candidate(
        arxiv_id="2103.00020",
        provenance=[
            PaperProvenance(
                provider="semantic_scholar",
                provider_work_id="CorpusID:212718077",
                source_url="https://www.semanticscholar.org/paper/example",
                query_id="q1",
                provider_rank=1,
                retrieved_at=datetime(2026, 7, 27, tzinfo=UTC),
            )
        ],
    )

    assert candidate_paper_id_aliases(paper) == (
        "2103.00020",
        "212718077",
    )


def test_frozen_development_benchmark_has_exactly_40_cases() -> None:
    cases = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))

    assert len(cases) == 40
    assert {case.benchmark_version for case in cases} == {"development-v1"}


def test_c4_diverse_gate_is_unchanged_subset_of_frozen_development() -> None:
    development = {
        case.case_id: case
        for case in load_benchmark_cases(
            Path("evaluation/benchmark_cases.jsonl")
        )
    }
    diverse = load_benchmark_cases(Path("evaluation/c4_diverse_cases.jsonl"))

    assert len(diverse) == 8
    assert len({case.case_id for case in diverse}) == 8
    assert all(
        case == development[case.case_id]
        for case in diverse
    )


@pytest.mark.asyncio
async def test_comparison_reports_quality_cost_and_b2_delta() -> None:
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0]

    report = await evaluate_comparison(
        [case], FakeBackend(), system_version="a" * 40
    )

    assert report.formal is False
    assert [stage.stage for stage in report.stages] == [
        ComparisonStage.B0,
        ComparisonStage.B1,
        ComparisonStage.B2,
        ComparisonStage.B3,
    ]
    assert report.stages[0].macro_recall == 0
    assert report.stages[1].macro_recall == 1
    assert report.stages[2].macro_recall == 1
    assert report.b2_minus_b0.macro_recall == 1
    assert report.b2_minus_b0.api_calls == 1
    assert report.b2_minus_b0.elapsed_ms == 10
    assert report.b3_minus_b2 is not None
    assert report.b3_minus_b2.macro_f1 > 0


@pytest.mark.asyncio
async def test_replacing_one_stage_recalculates_delta() -> None:
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0]
    report = await evaluate_comparison(
        [case], FakeBackend(), system_version="a" * 40
    )
    replacement = await evaluate_stage([case], FakeBackend(), ComparisonStage.B1)
    replacement = replacement.model_copy(
        update={
            "stage": ComparisonStage.B2,
            "macro_recall": 0.25,
            "macro_f1": 0.2,
            "total_api_calls": 7,
            "total_elapsed_ms": 90,
        }
    )

    updated = replace_stage(report, replacement)

    assert updated.stages[2] is replacement
    assert updated.b2_minus_b0.macro_recall == 0.25
    assert updated.b2_minus_b0.macro_f1 == 0.2
    assert updated.b2_minus_b0.api_calls == 5
    assert updated.b2_minus_b0.elapsed_ms == 70


def test_replacing_stage_rejects_case_count_mismatch() -> None:
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0]
    replacement = StageReport(
        stage=ComparisonStage.B2,
        case_count=2,
        macro_precision=0,
        macro_recall=0,
        macro_f1=0,
        micro_f1=0,
        total_api_calls=0,
        total_elapsed_ms=0,
        p50_ms=0,
        p95_ms=0,
        failed_case_ids=(),
        cases=(),
    )

    async def build_report():
        return await evaluate_comparison(
            [case], FakeBackend(), system_version="a" * 40
        )

    with pytest.raises(ValueError, match="case count"):
        replace_stage(asyncio.run(build_report()), replacement)


@pytest.mark.asyncio
async def test_new_b3_stage_can_be_added_to_legacy_report() -> None:
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0]
    report = await evaluate_comparison([case], FakeBackend(), system_version="a" * 40)
    legacy = report.model_copy(
        update={
            "stages": report.stages[:3],
            "b3_minus_b2": None,
        }
    )
    b3 = await evaluate_stage([case], FakeBackend(), ComparisonStage.B3)

    updated = replace_stage(legacy, b3)

    assert updated.stages[-1].stage is ComparisonStage.B3
    assert updated.b3_minus_b2 is not None


class CachedComparisonService:
    sources: list[object] = []

    def __init__(self, *, candidate_count: int = 1) -> None:
        self.calls = 0
        self.run_options = []
        self.planner = QueryPlanner(reference_year=2026)
        self.controller = self
        self.pre_ranker = PreRanker()
        self.fusion_ranker = ReciprocalRankFusionRanker()
        self.semantic_reranker = CrossEncoderReranker(
            FakePairScorer(),
            output_limit=100,
        )
        self.reranker = EvidenceReranker(DeterministicVerifier())
        self.model_selector = None
        self.candidates = [
            candidate(
                title=(
                    "Attention Is All You Need"
                    if index == 1
                    else f"Transformer candidate {index}"
                ),
                arxiv_id=(
                    "1706.03762"
                    if index == 1
                    else f"9999.{index:05d}"
                ),
                abstract="Transformer attention architecture",
                provenance=[
                    PaperProvenance(
                        provider="fixture",
                        provider_work_id=f"work-{index}",
                        source_url="https://example.test/paper",
                        query_id="q0",
                        provider_rank=index,
                        retrieved_at=datetime(2026, 7, 29, tzinfo=UTC),
                    )
                ],
            )
            for index in range(1, candidate_count + 1)
        ]

    async def run(self, intent, budget, **options):
        self.calls += 1
        self.run_options.append((budget, options))
        return SimpleNamespace(
            candidates=tuple(self.candidates),
            rounds=(
                SimpleNamespace(
                    calls=(
                        SimpleNamespace(status=ProviderCallStatus.COMPLETED),
                    )
                ),
            ),
            api_calls=3,
            elapsed_ms=10,
            crawler_traces=(),
        )

    async def continue_with_crawler(self, intent, initial, budget):
        self.calls += 1
        return initial


class FakePairScorer:
    def compute_score(self, pairs, *, normalize):
        assert normalize is True
        return [
            1.0 if "Attention Is All You Need" in passage else 0.0
            for _, passage in pairs
        ]


class FakeCorpusIdResolver:
    async def resolve(self, candidates):
        resolved = []
        for item in candidates:
            updated = item.model_copy(deep=True)
            updated.provenance.append(
                PaperProvenance(
                    provider="semantic_scholar",
                    provider_work_id="CorpusID:12345",
                    source_url="https://www.semanticscholar.org/paper/12345",
                    query_id="resolver",
                    provider_rank=1,
                    retrieved_at=datetime(2026, 7, 29, tzinfo=UTC),
                )
            )
            resolved.append(updated)
        return resolved


class FakeModelSelector:
    async def select(self, _, candidates) -> SelectionOutcome:
        return SelectionOutcome(
            results={
                item.id: VerificationResult(
                    candidate_id=item.id,
                    band=RelevanceBand.HIGH,
                    score=0.9,
                    reasons=("model match",),
                )
                for item in candidates
            },
            trace=ModelVerificationTrace(
                status="completed",
                provider="fixture",
                model="fixture-model",
                candidate_count=len(candidates),
                batch_count=1,
                prompt_tokens=120,
                completion_tokens=30,
                total_tokens=150,
                elapsed_ms=5,
                fallback_count=0,
            ),
        )


class OneHighModelSelector:
    limits = SimpleNamespace(max_candidates=100)

    async def select(self, _, candidates) -> SelectionOutcome:
        return SelectionOutcome(
            results={
                item.id: VerificationResult(
                    candidate_id=item.id,
                    band=(
                        RelevanceBand.HIGH
                        if index == 0
                        else RelevanceBand.EXCLUDED
                    ),
                    score=0.9 if index == 0 else 0.1,
                )
                for index, item in enumerate(candidates)
            },
            trace=ModelVerificationTrace(
                status="completed",
                provider="fixture",
                model="fixture-model",
                candidate_count=len(candidates),
                batch_count=1,
                prompt_tokens=120,
                completion_tokens=30,
                total_tokens=150,
                elapsed_ms=5,
                fallback_count=0,
            ),
        )


@pytest.mark.asyncio
async def test_b3_reuses_b2_candidates_without_new_provider_calls() -> None:
    service = CachedComparisonService()
    backend = LiveComparisonBackend(service)
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0]

    b2 = await backend.search(ComparisonStage.B2, case)
    b3 = await backend.search(ComparisonStage.B3, case)

    assert service.calls == 1
    assert b2.api_calls == b3.api_calls == 3
    assert b2.paper_ids == b3.paper_ids == ("1706.03762",)


@pytest.mark.asyncio
async def test_rrf_and_semantic_stages_reuse_fixed_b2_candidate_pool() -> None:
    service = CachedComparisonService(candidate_count=3)
    backend = LiveComparisonBackend(service)
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0]

    await backend.search(ComparisonStage.B2, case)
    rrf = await backend.search(ComparisonStage.B2_RRF, case)
    semantic = await backend.search(ComparisonStage.B2_SEMANTIC, case)

    assert service.calls == 1
    assert rrf.paper_ids[0] == "1706.03762"
    assert semantic.paper_ids[0] == "1706.03762"
    assert rrf.api_calls == semantic.api_calls == 3


@pytest.mark.asyncio
async def test_b2_resolves_corpus_ids_before_caching_candidate_pool() -> None:
    service = CachedComparisonService()
    backend = LiveComparisonBackend(
        service,
        corpus_id_resolver=FakeCorpusIdResolver(),
    )
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0]

    await backend.search(ComparisonStage.B2, case)

    cached = backend._b2_cache[case.case_id].candidates[0]
    assert "12345" in candidate_paper_id_aliases(cached)


@pytest.mark.asyncio
async def test_b3_model_reuses_b2_candidates_and_records_tokens() -> None:
    service = CachedComparisonService()
    service.model_selector = FakeModelSelector()
    backend = LiveComparisonBackend(service)
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0]

    await backend.search(ComparisonStage.B2, case)
    model_stage = await backend.search(ComparisonStage.B3_MODEL, case)

    assert service.calls == 1
    assert model_stage.paper_ids == ("1706.03762",)
    assert model_stage.model_tokens == 150
    assert model_stage.model_fallback_reasons == ()


@pytest.mark.asyncio
async def test_b2_cache_preserves_full_pool_below_top_hundred_cut() -> None:
    service = CachedComparisonService(candidate_count=35)
    backend = LiveComparisonBackend(service)
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0]

    b2 = await backend.search(ComparisonStage.B2, case)

    assert len(b2.paper_ids) == 35
    assert len(backend._b2_cache[case.case_id].candidates) == 35
    assert service.calls == 1


@pytest.mark.asyncio
async def test_b2_keeps_query_evolution_disabled_in_baseline() -> None:
    service = CachedComparisonService()
    backend = LiveComparisonBackend(service)
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0]

    await backend.search(ComparisonStage.B2, case)

    budget, options = service.run_options[0]
    assert budget.max_api_calls == 60
    assert budget.max_rounds == 8
    assert budget.max_elapsed_ms == 180_000
    assert options["use_query_evolution"] is False


@pytest.mark.asyncio
async def test_e1_enables_query_router_without_query_evolution() -> None:
    service = CachedComparisonService()
    commands = []
    planner = service.planner

    async def record_plan(command):
        commands.append(command)
        return await planner.plan(command)

    service.planner = SimpleNamespace(plan=record_plan)
    backend = LiveComparisonBackend(service)
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0]

    await backend.search(ComparisonStage.E1, case)

    assert commands[0].use_crawler is True
    _, options = service.run_options[0]
    assert options["use_query_evolution"] is False


def _resumable_router_intent(intent):
    return intent.model_copy(
        update={
            "analysis_trace": QueryAnalysisTrace(
                provider="fixture",
                model="deepseek-v4-pro",
                prompt_tokens=10,
                completion_tokens=20,
                total_tokens=30,
                elapsed_ms=5,
            )
        }
    )


def _failed_router_intent(intent):
    return intent.model_copy(
        update={
            "warnings": (
                *intent.warnings,
                PlanningWarning(
                    code="QUERY_AUGMENTATION_FAILED",
                    detail="query augmentation provider request failed",
                    original_text=intent.original_query,
                    error_type="TIMEOUT",
                    attempt_number=1,
                    model="deepseek-v4-pro",
                    safe_error_code="REQUEST_TIMEOUT",
                ),
            )
        }
    )


def _saveable_run(service):
    original_run = service.run

    async def saveable_run(*args, **kwargs):
        result = await original_run(*args, **kwargs)
        return SearchExecution(
            candidates=result.candidates,
            rounds=(),
            api_calls=result.api_calls,
            elapsed_ms=result.elapsed_ms,
            stop_reason=StopReason.COMPLETE,
        )

    return saveable_run


@pytest.mark.asyncio
async def test_e1_resume_reuses_valid_router_snapshot_without_overwrite(
    tmp_path: Path,
) -> None:
    service = CachedComparisonService()
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0]
    intent = _resumable_router_intent(
        await service.planner.plan(CreateSearch(query=case.query))
    )
    store = CandidatePoolSnapshotStore(tmp_path)
    snapshot_path = store.save(
        case_id=case.case_id,
        retrieval_mode="query-router",
        query=case.query,
        query_date=case.query_date,
        intent=intent,
        execution=SearchExecution(
            candidates=tuple(service.candidates),
            rounds=(),
            api_calls=7,
            elapsed_ms=25,
            stop_reason=StopReason.COMPLETE,
        ),
    )
    before = snapshot_path.read_text()
    backend = LiveComparisonBackend(
        service,
        candidate_snapshot_store=store,
        candidate_snapshot_mode="resume",
    )

    output = await backend.search(ComparisonStage.E1, case)

    assert service.calls == 0
    assert output.model_tokens == 30
    assert snapshot_path.read_text() == before


@pytest.mark.asyncio
async def test_e1_resume_runs_and_records_only_missing_snapshot(
    tmp_path: Path,
) -> None:
    service = CachedComparisonService()
    service.run = _saveable_run(service)

    class ValidRouter:
        max_attempts = 3

        async def augment(self, _intent):
            return QueryAugmentation(
                analysis_trace=QueryAnalysisTrace(
                    provider="fixture",
                    model="deepseek-v4-pro",
                    prompt_tokens=10,
                    completion_tokens=20,
                    total_tokens=30,
                    elapsed_ms=5,
                )
            )

    service.planner = QueryPlanner(reference_year=2026, augmenter=ValidRouter())
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0]
    store = CandidatePoolSnapshotStore(tmp_path)
    backend = LiveComparisonBackend(
        service,
        candidate_snapshot_store=store,
        candidate_snapshot_mode="resume",
    )

    await backend.search(ComparisonStage.E1, case)

    assert service.calls == 1
    assert store.load(
        case.case_id,
        "query-router",
        query=case.query,
        query_date=case.query_date,
    ) is not None


@pytest.mark.asyncio
async def test_e1_resume_archives_failed_attempt_and_retries_canonically(
    tmp_path: Path,
) -> None:
    service = CachedComparisonService()
    service.run = _saveable_run(service)
    model_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal model_calls
        model_calls += 1
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"semantic_query": "transformer attention"}
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4},
            },
            request=request,
        )

    augmenter = OpenAICompatibleQueryAugmenter(
        base_url="https://example.test/v1",
        api_key="secret",
        model="deepseek-v4-pro",
        retry_backoff_seconds=0,
        transport=httpx.MockTransport(handler),
    )
    service.planner = QueryPlanner(reference_year=2026, augmenter=augmenter)
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0]
    failed = _failed_router_intent(
        await QueryPlanner(reference_year=2026).plan(
            CreateSearch(query=case.query, published_before=case.query_date)
        )
    )
    store = CandidatePoolSnapshotStore(tmp_path)
    initial_path = store.save(
        case_id=case.case_id,
        retrieval_mode="query-router",
        query=case.query,
        query_date=case.query_date,
        intent=failed,
        execution=SearchExecution(
            candidates=tuple(service.candidates),
            rounds=(),
            api_calls=0,
            elapsed_ms=0,
            stop_reason=StopReason.COMPLETE,
        ),
    )
    initial_content = initial_path.read_text()

    output = await LiveComparisonBackend(
        service,
        candidate_snapshot_store=store,
        candidate_snapshot_mode="resume",
    ).search(ComparisonStage.E1, case)

    archived = initial_path.with_name("query-router.failed-attempt-1.json")
    canonical = store.load(
        case.case_id,
        "query-router",
        query=case.query,
        query_date=case.query_date,
    )
    assert archived.read_text() == initial_content
    assert store.failed_attempt_count(case.case_id, "query-router") == 1
    assert canonical is not None
    assert canonical.intent.analysis_trace is not None
    assert canonical.intent.analysis_trace.model == "deepseek-v4-pro"
    assert canonical.intent.analysis_trace.total_tokens > 0
    assert not canonical.intent.warnings
    assert model_calls == 1
    assert service.calls == 1
    assert output.model_tokens == 14
    assert augmenter.max_attempts == 3


@pytest.mark.asyncio
async def test_e1_resume_stops_when_router_attempt_limit_is_exhausted(
    tmp_path: Path,
) -> None:
    service = CachedComparisonService()
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0]
    failed = _failed_router_intent(
        await service.planner.plan(
            CreateSearch(query=case.query, published_before=case.query_date)
        )
    )
    store = CandidatePoolSnapshotStore(tmp_path)
    for _ in range(2):
        store.save(
            case_id=case.case_id,
            retrieval_mode="query-router",
            query=case.query,
            query_date=case.query_date,
            intent=failed,
            execution=SearchExecution(
                candidates=tuple(service.candidates),
                rounds=(),
                api_calls=0,
                elapsed_ms=0,
                stop_reason=StopReason.COMPLETE,
            ),
        )
        store.archive_failed_attempt(case.case_id, "query-router")
    store.save(
        case_id=case.case_id,
        retrieval_mode="query-router",
        query=case.query,
        query_date=case.query_date,
        intent=failed,
        execution=SearchExecution(
            candidates=tuple(service.candidates),
            rounds=(),
            api_calls=0,
            elapsed_ms=0,
            stop_reason=StopReason.COMPLETE,
        ),
    )

    with pytest.raises(RuntimeError, match="retry limit exhausted"):
        await LiveComparisonBackend(
            service,
            candidate_snapshot_store=store,
            candidate_snapshot_mode="resume",
        ).search(ComparisonStage.E1, case)

    assert service.calls == 0
    assert store.failed_attempt_count(case.case_id, "query-router") == 3


@pytest.mark.asyncio
async def test_e1_resume_rejects_invalid_router_snapshot(tmp_path: Path) -> None:
    service = CachedComparisonService()
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0]
    intent = _resumable_router_intent(
        await service.planner.plan(CreateSearch(query=case.query))
    ).model_copy(
        update={
            "analysis_trace": QueryAnalysisTrace(
                provider="fixture",
                model="wrong-model",
                prompt_tokens=10,
                completion_tokens=20,
                total_tokens=30,
                elapsed_ms=5,
            )
        }
    )
    store = CandidatePoolSnapshotStore(tmp_path)
    store.save(
        case_id=case.case_id,
        retrieval_mode="query-router",
        query=case.query,
        query_date=case.query_date,
        intent=intent,
        execution=SearchExecution(
            candidates=tuple(service.candidates),
            rounds=(),
            api_calls=7,
            elapsed_ms=25,
            stop_reason=StopReason.COMPLETE,
        ),
    )
    backend = LiveComparisonBackend(
        service,
        candidate_snapshot_store=store,
        candidate_snapshot_mode="resume",
    )

    with pytest.raises(ValueError, match="deepseek-v4-pro"):
        await backend.search(ComparisonStage.E1, case)
    assert service.calls == 0


@pytest.mark.asyncio
async def test_router_citation_replay_uses_derived_snapshot_without_continuation(
    tmp_path: Path,
) -> None:
    service = CachedComparisonService()
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0]
    intent = await service.planner.plan(
        CreateSearch(
            query=case.query,
            published_before=case.query_date,
        )
    )
    store = CandidatePoolSnapshotStore(tmp_path)
    store.save(
        case_id=case.case_id,
        retrieval_mode="router-citation-one-hop",
        query=case.query,
        query_date=case.query_date,
        intent=intent,
        execution=SearchExecution(
            candidates=tuple(service.candidates),
            rounds=(),
            api_calls=7,
            elapsed_ms=25,
            stop_reason=StopReason.COMPLETE,
        ),
    )
    backend = LiveComparisonBackend(
        service,
        candidate_snapshot_store=store,
        candidate_snapshot_mode="replay",
    )

    output = await backend.search(ComparisonStage.E1_CITATION, case)

    assert service.calls == 0
    assert output.api_calls == 7


@pytest.mark.asyncio
async def test_e4_unions_judge_output_with_retrieval_top_five(
    tmp_path: Path,
) -> None:
    service = CachedComparisonService(candidate_count=6)
    service.model_selector = OneHighModelSelector()
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0]
    intent = await service.planner.plan(
        CreateSearch(
            query=case.query,
            published_before=case.query_date,
        )
    )
    store = CandidatePoolSnapshotStore(tmp_path)
    store.save(
        case_id=case.case_id,
        retrieval_mode="evidence-judge",
        query=case.query,
        query_date=case.query_date,
        intent=intent,
        execution=SearchExecution(
            candidates=tuple(service.candidates),
            rounds=(),
            api_calls=7,
            elapsed_ms=25,
            stop_reason=StopReason.COMPLETE,
        ),
    )
    backend = LiveComparisonBackend(
        service,
        candidate_snapshot_store=store,
        candidate_snapshot_mode="replay",
    )

    output = await backend.search(ComparisonStage.E4, case)

    assert len(output.paper_ids) == 5
    assert output.model_tokens == 150


@pytest.mark.asyncio
async def test_b4_runs_opt_in_query_evolution_without_overwriting_b2_cache() -> None:
    service = CachedComparisonService()
    backend = LiveComparisonBackend(service)
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0]

    b2 = await backend.search(ComparisonStage.B2, case)
    b4 = await backend.search(ComparisonStage.B4, case)

    assert service.calls == 2
    assert b4.paper_ids == b2.paper_ids
    assert backend._b2_cache[case.case_id].candidates


@pytest.mark.asyncio
async def test_b0_and_b1_keep_two_sources_but_only_b1_applies_parsed_year() -> None:
    crossref = RecordingSource("crossref")
    openalex = RecordingSource("openalex")
    backend = LiveComparisonBackend(
        SimpleNamespace(
            sources=[crossref, openalex],
            planner=QueryPlanner(reference_year=2026),
        )
    )
    case = next(
        case
        for case in load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))
        if case.case_id == "zh-vit-2020"
    )

    b0 = await backend.search(ComparisonStage.B0, case)
    b1 = await backend.search(ComparisonStage.B1, case)

    assert b0.paper_ids == ("2010.11929",)
    assert b1.paper_ids == ("2010.11929",)
    assert b0.api_calls == 2
    assert b1.api_calls == 2
    assert crossref.queries[0].year_from is None
    assert crossref.queries[1].year_from == 2020


def test_strict_agent_execution_detects_model_and_source_fallbacks() -> None:
    failures = LiveComparisonBackend._strict_agent_failures(
        SimpleNamespace(
            intent=SimpleNamespace(
                warnings=(
                    SimpleNamespace(code="QUERY_AUGMENTATION_FAILED"),
                )
            )
        ),
        {
            "rounds": [
                {
                    "calls": [
                        {
                            "provider": "semantic_scholar",
                            "status": "timeout",
                            "error_code": "PROVIDER_TIMEOUT",
                        }
                    ]
                }
            ],
            "supervisor_traces": [
                {"reason": "continue search after SUPERVISOR_REQUEST_FAILED"}
            ],
            "model_verifications": [
                {
                    "fallback_count": 1,
                    "fallback_reasons": ["SELECTOR_REQUEST_FAILED"],
                }
            ],
        },
    )

    assert failures == (
        "QUERY_AUGMENTATION_FAILED",
        "semantic_scholar:PROVIDER_TIMEOUT",
        "continue search after SUPERVISOR_REQUEST_FAILED",
        "SELECTOR_REQUEST_FAILED",
    )


@pytest.mark.asyncio
async def test_strict_failure_is_preserved_in_report_instead_of_aborting() -> None:
    case = load_benchmark_cases(
        Path("evaluation/benchmark_cases.jsonl")
    )[0]

    class StrictFailureBackend:
        async def search(self, stage, received_case):
            return StageSearchOutput(
                paper_ids=(),
                api_calls=1,
                elapsed_ms=10,
                strict_failures=("semantic_scholar:PROVIDER_TIMEOUT",),
                relevant_verifications={
                    "1710.10903": {
                        "band": "PARTIAL",
                        "score": 0.6,
                    }
                },
                failed=True,
            )

    report = await evaluate_stage(
        [case],
        StrictFailureBackend(),
        ComparisonStage.B5_AGENT,
    )

    assert report.failed_case_ids == (case.case_id,)
    assert report.cases[0].strict_failures == (
        "semantic_scholar:PROVIDER_TIMEOUT",
    )
    assert report.cases[0].relevant_verifications == {
        "1710.10903": {
            "band": "PARTIAL",
            "score": 0.6,
        }
    }


def test_cli_rejects_missing_live_before_reading_cases(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(
            [
                "--cases",
                str(tmp_path / "missing.jsonl"),
                "--output",
                str(tmp_path / "report.json"),
                "--system-version",
                "a" * 40,
            ]
        )
