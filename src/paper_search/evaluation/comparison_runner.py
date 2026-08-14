import argparse
import asyncio
import json
import os
import re
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field

from paper_search.agents.evidence_judge import EvidenceJudge, JudgeLimits
from paper_search.bootstrap import build_default_service
from paper_search.citations.models import RelationType
from paper_search.config import Settings
from paper_search.evaluation.c2_smoke_runner import summarize_latency
from paper_search.evaluation.cases import BenchmarkCase, BenchmarkSplit
from paper_search.evaluation.metrics import precision_recall_f1
from paper_search.evaluation.pasa_scorer import (
    normalize_pasa_title,
    score_pasa_titles,
)
from paper_search.graph.frontier import OneHopFrontier
from paper_search.literature.candidate_pool import CandidatePool
from paper_search.literature.identity import is_published_after_cutoff
from paper_search.literature.snapshots import CandidatePoolSnapshotStore
from paper_search.literature.sources import LiteratureQuery
from paper_search.models import CreateSearch, PaperCandidate
from paper_search.orchestration.budget import ApiCallLedger
from paper_search.orchestration.models import (
    ProviderCallStatus,
    SearchBudget,
    SearchExecution,
    SearchState,
)
from paper_search.planning.models import ParsedSearchIntent
from paper_search.verification.models import RelevanceBand

TOP_K = 100
DEVELOPMENT_CASE_COUNT = 40


class ComparisonStage(StrEnum):
    E0 = "E0"
    E1 = "E1"
    E1_CITATION = "E1_CITATION"
    E2 = "E2"
    E3 = "E3"
    E4 = "E4"
    B0 = "B0"
    B1 = "B1"
    B2 = "B2"
    B2_RRF = "B2_RRF"
    B2_SEMANTIC = "B2_SEMANTIC"
    B3 = "B3"
    B3_MODEL = "B3_MODEL"
    B4 = "B4"
    B5_AGENT = "B5_AGENT"


DEFAULT_STAGES = (
    ComparisonStage.B0,
    ComparisonStage.B1,
    ComparisonStage.B2,
    ComparisonStage.B3,
)


class StageSearchOutput(BaseModel):
    paper_ids: tuple[str, ...]
    paper_titles: tuple[str, ...] = ()
    crawler_paper_titles: tuple[str, ...] = ()
    api_calls: int = Field(ge=0)
    elapsed_ms: int = Field(ge=0)
    model_tokens: int = Field(default=0, ge=0)
    model_fallback_reasons: tuple[str, ...] = ()
    model_fallback_diagnostics: tuple[str, ...] = ()
    strict_failures: tuple[str, ...] = ()
    crawler_actions: tuple[str, ...] = ()
    crawler_queries: tuple[str, ...] = ()
    crawler_provider_statuses: tuple[str, ...] = ()
    supervisor_actions: tuple[str, ...] = ()
    supervisor_reasons: tuple[str, ...] = ()
    relevant_pool_ranks: dict[str, int | None] = Field(default_factory=dict)
    relevant_verifications: dict[str, dict[str, object]] = Field(
        default_factory=dict
    )
    citation_added_count: int = 0
    citation_failures: tuple[str, ...] = ()
    source_candidate_counts: dict[str, int] = Field(default_factory=dict)
    failed: bool = False


class ComparisonBackend(Protocol):
    async def search(
        self, stage: ComparisonStage, case: BenchmarkCase
    ) -> StageSearchOutput: ...


class StageCaseReport(BaseModel):
    case_id: str
    predicted_paper_ids: tuple[str, ...]
    precision: float
    recall: float
    f1: float
    crawler_recall: float = 0.0
    recall_at_20: float = 0.0
    recall_at_50: float = 0.0
    recall_at_100: float = 0.0
    api_calls: int
    elapsed_ms: int
    model_tokens: int = 0
    model_fallback_reasons: tuple[str, ...] = ()
    model_fallback_diagnostics: tuple[str, ...] = ()
    strict_failures: tuple[str, ...] = ()
    crawler_actions: tuple[str, ...] = ()
    crawler_queries: tuple[str, ...] = ()
    crawler_provider_statuses: tuple[str, ...] = ()
    supervisor_actions: tuple[str, ...] = ()
    supervisor_reasons: tuple[str, ...] = ()
    relevant_pool_ranks: dict[str, int | None] = Field(default_factory=dict)
    relevant_verifications: dict[str, dict[str, object]] = Field(
        default_factory=dict
    )
    citation_added_count: int = 0
    citation_failures: tuple[str, ...] = ()
    source_candidate_counts: dict[str, int] = Field(default_factory=dict)
    failed: bool
    quality_eligible: bool


class StageReport(BaseModel):
    stage: ComparisonStage
    case_count: int
    quality_eligible_case_count: int = 0
    infrastructure_failed_case_count: int = 0
    macro_precision: float
    macro_recall: float
    macro_f1: float
    macro_crawler_recall: float = 0.0
    macro_recall_at_20: float = 0.0
    macro_recall_at_50: float = 0.0
    macro_recall_at_100: float = 0.0
    micro_precision: float = 0.0
    micro_recall: float = 0.0
    micro_f1: float
    output_count_min: int = 0
    output_count_max: int = 0
    output_count_mean: float = 0.0
    total_api_calls: int
    total_elapsed_ms: int
    total_model_tokens: int = 0
    model_fallback_reasons: tuple[str, ...] = ()
    p50_ms: int
    p95_ms: int
    failed_case_ids: tuple[str, ...]
    cases: tuple[StageCaseReport, ...]


class ComparisonDelta(BaseModel):
    macro_recall: float
    macro_f1: float
    api_calls: int
    elapsed_ms: int
    model_tokens: int = 0


class ComparisonReport(BaseModel):
    formal: bool
    dataset_version: str
    system_version: str = Field(pattern=r"^[0-9a-f]{40}$")
    top_k: int = TOP_K
    case_count: int
    stages: tuple[StageReport, ...]
    b2_minus_b0: ComparisonDelta
    b3_minus_b2: ComparisonDelta | None = None
    b3_model_minus_b3: ComparisonDelta | None = None
    b4_minus_b2: ComparisonDelta | None = None


@dataclass(frozen=True)
class _CachedB2:
    intent: ParsedSearchIntent
    candidates: tuple[PaperCandidate, ...]
    api_calls: int
    elapsed_ms: int
    failed: bool
    execution: SearchExecution


def load_benchmark_cases(path: Path) -> list[BenchmarkCase]:
    cases = [
        BenchmarkCase.model_validate_json(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    case_ids = [case.case_id for case in cases]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("benchmark case IDs must be unique")
    if any(case.split is not BenchmarkSplit.DEVELOPMENT for case in cases):
        raise ValueError("comparison runner accepts development cases only")
    return cases


def stable_paper_id(candidate: PaperCandidate) -> str:
    if candidate.arxiv_id:
        return candidate.arxiv_id.casefold()
    if candidate.doi:
        doi = candidate.doi.casefold().removeprefix("https://doi.org/")
        arxiv_prefix = "10.48550/arxiv."
        return doi.removeprefix(arxiv_prefix) if doi.startswith(arxiv_prefix) else doi
    if candidate.pmid:
        return candidate.pmid.casefold().removeprefix("pmid:")
    if candidate.openalex_id:
        return candidate.openalex_id.casefold().removeprefix("https://openalex.org/")
    return candidate.source_url.casefold()


def candidate_paper_id_aliases(candidate: PaperCandidate) -> tuple[str, ...]:
    aliases = [stable_paper_id(candidate)]
    if candidate.arxiv_id:
        aliases.append(candidate.arxiv_id.casefold())
    if candidate.doi:
        aliases.append(
            candidate.doi.casefold().removeprefix("https://doi.org/")
        )
    if candidate.pmid:
        aliases.append(candidate.pmid.casefold().removeprefix("pmid:"))
    if candidate.openalex_id:
        aliases.append(
            candidate.openalex_id.casefold().removeprefix("https://openalex.org/")
        )
    aliases.extend(
        provenance.provider_work_id.casefold().removeprefix("corpusid:")
        for provenance in candidate.provenance
        if provenance.provider == "semantic_scholar"
        and provenance.provider_work_id.casefold().startswith("corpusid:")
    )
    return tuple(dict.fromkeys(aliases))


def _paper_id_for_case(
    candidate: PaperCandidate,
    relevant_ids: set[str],
) -> str:
    aliases = candidate_paper_id_aliases(candidate)
    return next(
        (paper_id for paper_id in aliases if paper_id in relevant_ids),
        aliases[0],
    )


def _recall_from_pool(
    ranks: dict[str, int | None],
    relevant_count: int,
    limit: int | None,
) -> float:
    matched = sum(
        rank is not None and (limit is None or rank <= limit)
        for rank in ranks.values()
    )
    return matched / relevant_count


def _provider_call_status(call: object) -> str:
    provider = str(getattr(call, "provider", "unknown"))
    raw_status = getattr(call, "status", "unknown")
    status = str(getattr(raw_status, "value", raw_status))
    error_code = str(getattr(call, "error_code", "") or "-")
    return f"{provider}:{status}:{error_code}"


def _build_stage_report(
    stage: ComparisonStage,
    cases: Sequence[BenchmarkCase],
    outputs: Sequence[StageSearchOutput],
) -> StageReport:
    case_reports: list[StageCaseReport] = []
    total_true_positives = 0
    total_predictions = 0
    total_relevant = 0
    for case, output in zip(cases, outputs, strict=True):
        relevant = {paper.paper_id.casefold() for paper in case.relevant_papers}
        relevant_titles = tuple(
            paper.title
            for paper in case.relevant_papers
            if paper.title is not None
        )
        if len(relevant_titles) == len(case.relevant_papers):
            score = score_pasa_titles(
                predicted_titles=output.paper_titles,
                relevant_titles=relevant_titles,
            )
            metrics = score.metrics
            crawler_titles = (
                output.crawler_paper_titles or output.paper_titles
            )
            normalized_crawler_titles = [
                normalize_pasa_title(title) for title in crawler_titles
            ]
            pool_ranks = {
                title: (
                    normalized_crawler_titles.index(title) + 1
                    if title in normalized_crawler_titles
                    else None
                )
                for title in score.normalized_relevant
            }
        else:
            metrics = precision_recall_f1(
                predicted=output.paper_ids,
                relevant=relevant,
            )
            pool_ranks = output.relevant_pool_ranks or {
                paper_id: (
                    output.paper_ids.index(paper_id) + 1
                    if paper_id in output.paper_ids
                    else None
                )
                for paper_id in relevant
            }

        if not output.failed:
            total_true_positives += metrics.true_positives
            total_predictions += metrics.predicted_count
            total_relevant += metrics.relevant_count
        case_reports.append(
            StageCaseReport(
                case_id=case.case_id,
                predicted_paper_ids=output.paper_ids,
                precision=metrics.precision,
                recall=metrics.recall,
                f1=metrics.f1,
                crawler_recall=_recall_from_pool(
                    pool_ranks, len(relevant), None
                ),
                recall_at_20=_recall_from_pool(
                    pool_ranks, len(relevant), 20
                ),
                recall_at_50=_recall_from_pool(
                    pool_ranks, len(relevant), 50
                ),
                recall_at_100=_recall_from_pool(
                    pool_ranks, len(relevant), 100
                ),
                api_calls=output.api_calls,
                elapsed_ms=output.elapsed_ms,
                model_tokens=output.model_tokens,
                model_fallback_reasons=output.model_fallback_reasons,
                model_fallback_diagnostics=output.model_fallback_diagnostics,
                strict_failures=output.strict_failures,
                crawler_actions=output.crawler_actions,
                crawler_queries=output.crawler_queries,
                crawler_provider_statuses=output.crawler_provider_statuses,
                supervisor_actions=output.supervisor_actions,
                supervisor_reasons=output.supervisor_reasons,
                relevant_pool_ranks=output.relevant_pool_ranks,
                relevant_verifications=output.relevant_verifications,
                citation_added_count=output.citation_added_count,
                citation_failures=output.citation_failures,
                source_candidate_counts=output.source_candidate_counts,
                failed=output.failed,
                quality_eligible=not output.failed,
            )
        )
    micro_precision = total_true_positives / total_predictions if total_predictions else 0.0
    micro_recall = total_true_positives / total_relevant if total_relevant else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall
        else 0.0
    )
    latency = summarize_latency([output.elapsed_ms for output in outputs])
    count = len(case_reports)
    eligible_reports = [
        case for case in case_reports if case.quality_eligible
    ]
    eligible_count = len(eligible_reports)
    output_counts = [
        len(case.predicted_paper_ids) for case in eligible_reports
    ]
    return StageReport(
        stage=stage,
        case_count=count,
        quality_eligible_case_count=eligible_count,
        infrastructure_failed_case_count=count - eligible_count,
        macro_precision=(
            sum(case.precision for case in eligible_reports)
            / eligible_count
            if eligible_count
            else 0.0
        ),
        macro_recall=(
            sum(case.recall for case in eligible_reports)
            / eligible_count
            if eligible_count
            else 0.0
        ),
        macro_f1=(
            sum(case.f1 for case in eligible_reports) / eligible_count
            if eligible_count
            else 0.0
        ),
        macro_crawler_recall=sum(
            case.crawler_recall for case in eligible_reports
        )
        / eligible_count
        if eligible_count
        else 0.0,
        macro_recall_at_20=(
            sum(case.recall_at_20 for case in eligible_reports)
            / eligible_count
            if eligible_count
            else 0.0
        ),
        macro_recall_at_50=(
            sum(case.recall_at_50 for case in eligible_reports)
            / eligible_count
            if eligible_count
            else 0.0
        ),
        macro_recall_at_100=(
            sum(case.recall_at_100 for case in eligible_reports)
            / eligible_count
            if eligible_count
            else 0.0
        ),
        micro_precision=micro_precision,
        micro_recall=micro_recall,
        micro_f1=micro_f1,
        output_count_min=min(output_counts) if output_counts else 0,
        output_count_max=max(output_counts) if output_counts else 0,
        output_count_mean=(
            sum(output_counts) / eligible_count
            if eligible_count
            else 0.0
        ),
        total_api_calls=sum(output.api_calls for output in outputs),
        total_elapsed_ms=sum(output.elapsed_ms for output in outputs),
        total_model_tokens=sum(output.model_tokens for output in outputs),
        model_fallback_reasons=tuple(
            dict.fromkeys(
                reason
                for output in outputs
                for reason in output.model_fallback_reasons
            )
        ),
        p50_ms=latency.p50_ms,
        p95_ms=latency.p95_ms,
        failed_case_ids=tuple(
            case.case_id for case, output in zip(cases, outputs, strict=True) if output.failed
        ),
        cases=tuple(case_reports),
    )


async def evaluate_comparison(
    cases: Sequence[BenchmarkCase],
    backend: ComparisonBackend,
    *,
    system_version: str,
    stages: Sequence[ComparisonStage] = DEFAULT_STAGES,
) -> ComparisonReport:
    if not cases:
        raise ValueError("at least one development case is required")
    versions = {case.benchmark_version for case in cases}
    if len(versions) != 1:
        raise ValueError("all cases must use one benchmark version")
    if not {ComparisonStage.B0, ComparisonStage.B2}.issubset(stages):
        raise ValueError("comparison stages must include B0 and B2")
    stage_reports: list[StageReport] = []
    for stage in stages:
        outputs = [await backend.search(stage, case) for case in cases]
        stage_reports.append(_build_stage_report(stage, cases, outputs))
    by_stage = {report.stage: report for report in stage_reports}
    b0 = by_stage[ComparisonStage.B0]
    b2 = by_stage[ComparisonStage.B2]
    b3 = by_stage.get(ComparisonStage.B3)
    b3_model = by_stage.get(ComparisonStage.B3_MODEL)
    b4 = by_stage.get(ComparisonStage.B4)
    return ComparisonReport(
        formal=len(cases) == DEVELOPMENT_CASE_COUNT,
        dataset_version=versions.pop(),
        system_version=system_version,
        case_count=len(cases),
        stages=tuple(stage_reports),
        b2_minus_b0=ComparisonDelta(
            macro_recall=b2.macro_recall - b0.macro_recall,
            macro_f1=b2.macro_f1 - b0.macro_f1,
            api_calls=b2.total_api_calls - b0.total_api_calls,
            elapsed_ms=b2.total_elapsed_ms - b0.total_elapsed_ms,
            model_tokens=b2.total_model_tokens - b0.total_model_tokens,
        ),
        b3_minus_b2=(
            _comparison_delta(b3, b2)
            if b3 is not None
            else None
        ),
        b3_model_minus_b3=(
            _comparison_delta(b3_model, b3)
            if b3_model is not None and b3 is not None
            else None
        ),
        b4_minus_b2=_comparison_delta(b4, b2) if b4 is not None else None,
    )


def _comparison_delta(current: StageReport, baseline: StageReport) -> ComparisonDelta:
    return ComparisonDelta(
        macro_recall=current.macro_recall - baseline.macro_recall,
        macro_f1=current.macro_f1 - baseline.macro_f1,
        api_calls=current.total_api_calls - baseline.total_api_calls,
        elapsed_ms=current.total_elapsed_ms - baseline.total_elapsed_ms,
        model_tokens=current.total_model_tokens - baseline.total_model_tokens,
    )


async def evaluate_stage(
    cases: Sequence[BenchmarkCase],
    backend: ComparisonBackend,
    stage: ComparisonStage,
) -> StageReport:
    if not cases:
        raise ValueError("at least one development case is required")
    outputs = [await backend.search(stage, case) for case in cases]
    return _build_stage_report(stage, cases, outputs)


def replace_stage(
    report: ComparisonReport,
    replacement: StageReport,
) -> ComparisonReport:
    if replacement.case_count != report.case_count:
        raise ValueError("replacement stage case count must match the report")
    existing = any(stage.stage is replacement.stage for stage in report.stages)
    stages = tuple(
        replacement if stage.stage is replacement.stage else stage for stage in report.stages
    )
    if not existing:
        stages = (*stages, replacement)
    by_stage = {stage.stage: stage for stage in stages}
    b0 = by_stage[ComparisonStage.B0]
    b2 = by_stage[ComparisonStage.B2]
    b3 = by_stage.get(ComparisonStage.B3)
    b3_model = by_stage.get(ComparisonStage.B3_MODEL)
    b4 = by_stage.get(ComparisonStage.B4)
    return report.model_copy(
        update={
            "stages": stages,
            "b2_minus_b0": ComparisonDelta(
                macro_recall=b2.macro_recall - b0.macro_recall,
                macro_f1=b2.macro_f1 - b0.macro_f1,
                api_calls=b2.total_api_calls - b0.total_api_calls,
                elapsed_ms=b2.total_elapsed_ms - b0.total_elapsed_ms,
                model_tokens=b2.total_model_tokens - b0.total_model_tokens,
            ),
            "b3_minus_b2": (
                _comparison_delta(b3, b2)
                if b3 is not None
                else None
            ),
            "b3_model_minus_b3": (
                _comparison_delta(b3_model, b3)
                if b3_model is not None and b3 is not None
                else None
            ),
            "b4_minus_b2": (
                _comparison_delta(b4, b2)
                if b4 is not None
                else None
            ),
        }
    )


class LiveComparisonBackend:
    def __init__(
        self,
        service: object,
        *,
        corpus_id_resolver=None,
        strict_agent_execution: bool = False,
        candidate_snapshot_store: CandidatePoolSnapshotStore | None = None,
        candidate_snapshot_mode: str = "off",
    ) -> None:
        self.service = service
        self.corpus_id_resolver = corpus_id_resolver
        self.strict_agent_execution = strict_agent_execution
        self.candidate_snapshot_store = candidate_snapshot_store
        self.candidate_snapshot_mode = candidate_snapshot_mode
        self.sources = {source.name: source for source in service.sources}
        self._b2_cache: dict[str, _CachedB2] = {}

    async def search(
        self, stage: ComparisonStage, case: BenchmarkCase
    ) -> StageSearchOutput:
        if stage is ComparisonStage.B5_AGENT:
            return await self._search_supervised(case)
        if stage in {
            ComparisonStage.E0,
            ComparisonStage.E1,
            ComparisonStage.E1_CITATION,
            ComparisonStage.E2,
            ComparisonStage.E3,
            ComparisonStage.E4,
            ComparisonStage.B2,
            ComparisonStage.B2_RRF,
            ComparisonStage.B2_SEMANTIC,
            ComparisonStage.B3,
            ComparisonStage.B3_MODEL,
            ComparisonStage.B4,
        }:
            if stage in {
                ComparisonStage.B2_RRF,
                ComparisonStage.B2_SEMANTIC,
            }:
                if case.case_id not in self._b2_cache:
                    await self._search_budgeted(
                        case,
                        apply_evidence_reranking=False,
                    )
                return await self._rank_cached_b2(
                    case,
                    apply_semantic_reranker=(
                        stage is ComparisonStage.B2_SEMANTIC
                    ),
                )
            if stage is ComparisonStage.B4 and case.case_id in self._b2_cache:
                return await self._expand_cached_b2(case)
            if stage in {ComparisonStage.B3, ComparisonStage.B3_MODEL} and (
                case.case_id in self._b2_cache
            ):
                return await self._rerank_cached_b2(
                    case,
                    apply_model_selector=stage is ComparisonStage.B3_MODEL,
                )
            return await self._search_budgeted(
                case,
                apply_evidence_reranking=stage
                in {ComparisonStage.B3, ComparisonStage.B3_MODEL},
                apply_model_selector=stage is ComparisonStage.B3_MODEL,
                apply_query_evolution=stage is ComparisonStage.B4,
                apply_query_router=stage
                in {ComparisonStage.E1, ComparisonStage.E2},
                apply_single_query_evolution=stage is ComparisonStage.E2,
                apply_one_hop_citation=stage is ComparisonStage.E3,
                apply_router_citation=(
                    stage is ComparisonStage.E1_CITATION
                ),
                apply_evidence_judge=stage is ComparisonStage.E4,
            )
        return await self._search_two_source(case, use_planner=stage is ComparisonStage.B1)

    async def _search_supervised(self, case: BenchmarkCase) -> StageSearchOutput:
        search = await self.service.search(
            CreateSearch(
                query=case.query,
                top_k=TOP_K,
                published_before=case.query_date,
                use_supervisor=True,
            )
        )
        persisted = self.service.results(search.id)
        if persisted is None:
            raise RuntimeError("supervised search results were not persisted")
        candidates = persisted.items
        if self.corpus_id_resolver is not None:
            candidates = list(
                await self.corpus_id_resolver.resolve(candidates)
            )
        relevant_ids = {
            paper.paper_id.casefold() for paper in case.relevant_papers
        }
        paper_ids = tuple(
            _paper_id_for_case(candidate, relevant_ids)
            for candidate in candidates
        )
        trace = search.execution_trace or {}
        strict_failures = (
            self._strict_agent_failures(search, trace)
            if self.strict_agent_execution
            else ()
        )
        pool_aliases = trace.get("candidate_pool_ids", [])
        crawler_traces = trace.get("crawler_traces", [])
        selector_traces = trace.get("model_verifications", [])
        rounds = trace.get("rounds", [])
        source_contributions = trace.get("source_contributions", [])
        candidate_verifications = trace.get(
            "candidate_verifications",
            [],
        )
        fallback_reasons = tuple(
            dict.fromkeys(
                reason
                for selector_trace in selector_traces
                if isinstance(selector_trace, dict)
                for reason in selector_trace.get("fallback_reasons", [])
                if isinstance(reason, str)
            )
        )
        fallback_diagnostics = tuple(
            dict.fromkeys(
                diagnostic
                for selector_trace in selector_traces
                if isinstance(selector_trace, dict)
                for diagnostic in selector_trace.get("fallback_diagnostics", [])
                if isinstance(diagnostic, str)
            )
        )
        return StageSearchOutput(
            paper_ids=paper_ids,
            paper_titles=tuple(candidate.title for candidate in candidates),
            crawler_paper_titles=tuple(
                str(title)
                for title in trace.get("candidate_pool_titles", [])
                if isinstance(title, str)
            ),
            api_calls=search.metrics.api_calls if search.metrics else 0,
            elapsed_ms=search.metrics.total_elapsed_ms if search.metrics else 0,
            model_tokens=search.metrics.model_tokens if search.metrics else 0,
            model_fallback_reasons=fallback_reasons,
            model_fallback_diagnostics=fallback_diagnostics,
            strict_failures=strict_failures,
            crawler_actions=tuple(
                str(crawler_trace.get("action"))
                for crawler_trace in crawler_traces
                if isinstance(crawler_trace, dict)
            ),
            crawler_queries=tuple(
                str(crawler_trace["query"])
                for crawler_trace in crawler_traces
                if isinstance(crawler_trace, dict) and crawler_trace.get("query")
            ),
            crawler_provider_statuses=tuple(
                f"{call.get('provider')}:{call.get('status')}:{call.get('error_code') or '-'}"
                for search_round in rounds
                if isinstance(search_round, dict)
                for call in search_round.get("calls", [])
                if isinstance(call, dict)
            ),
            supervisor_actions=tuple(
                str(supervisor_trace.get("action"))
                for supervisor_trace in trace.get("supervisor_traces", [])
                if isinstance(supervisor_trace, dict)
            ),
            supervisor_reasons=tuple(
                str(supervisor_trace.get("reason"))
                for supervisor_trace in trace.get("supervisor_traces", [])
                if isinstance(supervisor_trace, dict)
            ),
            relevant_pool_ranks={
                paper_id: (
                    next(
                        (
                            index
                            for index, aliases in enumerate(
                                pool_aliases, start=1
                            )
                            if isinstance(aliases, list)
                            and paper_id in aliases
                        ),
                        None,
                    )
                )
                for paper_id in sorted(relevant_ids)
            },
            relevant_verifications={
                paper_id: verification
                for paper_id in sorted(relevant_ids)
                for verification in candidate_verifications
                if isinstance(verification, dict)
                and isinstance(verification.get("paper_ids"), list)
                and paper_id in verification["paper_ids"]
            },
            citation_added_count=len(
                trace.get("citation_added_candidate_ids", [])
            ),
            citation_failures=tuple(trace.get("citation_failures", [])),
            source_candidate_counts={
                str(contribution["provider"]): int(
                    contribution["retrieved_candidate_count"]
                )
                for contribution in source_contributions
                if isinstance(contribution, dict)
                and contribution.get("provider")
                and isinstance(
                    contribution.get("retrieved_candidate_count"),
                    int,
                )
            },
            failed=search.status.value == "FAILED" or bool(strict_failures),
        )

    @staticmethod
    def _strict_agent_failures(search, trace: dict[str, object]) -> tuple[str, ...]:
        failures: list[str] = []
        if search.intent is not None:
            failures.extend(
                warning.code
                for warning in search.intent.warnings
                if warning.code == "QUERY_AUGMENTATION_FAILED"
            )
        for search_round in trace.get("rounds", []):
            if not isinstance(search_round, dict):
                continue
            for call in search_round.get("calls", []):
                if not isinstance(call, dict):
                    continue
                if call.get("status") != ProviderCallStatus.COMPLETED.value:
                    failures.append(
                        f"{call.get('provider')}:{call.get('error_code') or call.get('status')}"
                    )
        for supervisor_trace in trace.get("supervisor_traces", []):
            if not isinstance(supervisor_trace, dict):
                continue
            reason = str(supervisor_trace.get("reason", ""))
            if "SUPERVISOR_" in reason or reason.startswith("safe stop:"):
                failures.append(reason)
        for selector_trace in trace.get("model_verifications", []):
            if not isinstance(selector_trace, dict):
                continue
            if int(selector_trace.get("fallback_count", 0)) > 0:
                failures.extend(
                    str(reason)
                    for reason in selector_trace.get("fallback_reasons", [])
                )
        failures.extend(
            str(reason)
            for reason in trace.get("citation_failures", [])
            if isinstance(reason, str)
        )
        return tuple(dict.fromkeys(failures))

    async def _search_two_source(
        self, case: BenchmarkCase, *, use_planner: bool
    ) -> StageSearchOutput:
        started = time.monotonic()
        query = LiteratureQuery(
            query=case.query,
            published_before=case.query_date,
            limit=50,
        )
        if use_planner:
            intent = await self.service.planner.plan(
                CreateSearch(
                    query=case.query,
                    top_k=TOP_K,
                    published_before=case.query_date,
                )
            )
            query = LiteratureQuery(
                query=intent.generated_queries[0].text,
                year_from=intent.year_from,
                year_to=intent.year_to,
                published_before=intent.published_before,
                publication_types=intent.publication_types,
                limit=50,
            )
        ledger = ApiCallLedger(max_calls=12)
        pool = CandidatePool()
        completed = 0
        for provider_name in ("crossref", "openalex"):
            source = self.sources[provider_name]
            try:
                papers = await source.search(query, ledger=ledger)
            except Exception:
                continue
            completed += 1
            for rank, paper in enumerate(papers, start=1):
                if is_published_after_cutoff(
                    paper.year,
                    query.published_before,
                ):
                    continue
                pool.add(paper, query_id="q0", rank=rank)
        candidates = pool.items()[:TOP_K]
        relevant_ids = {
            paper.paper_id.casefold() for paper in case.relevant_papers
        }
        return StageSearchOutput(
            paper_ids=tuple(
                _paper_id_for_case(candidate, relevant_ids)
                for candidate in candidates
            ),
            paper_titles=tuple(candidate.title for candidate in candidates),
            crawler_paper_titles=tuple(
                candidate.title for candidate in pool.items()
            ),
            api_calls=ledger.used,
            elapsed_ms=int((time.monotonic() - started) * 1000),
            failed=completed == 0,
        )

    async def _search_budgeted(
        self,
        case: BenchmarkCase,
        *,
        apply_evidence_reranking: bool,
        apply_model_selector: bool = False,
        apply_query_evolution: bool = False,
        apply_query_router: bool = False,
        apply_single_query_evolution: bool = False,
        apply_one_hop_citation: bool = False,
        apply_router_citation: bool = False,
        apply_evidence_judge: bool = False,
    ) -> StageSearchOutput:
        started = time.monotonic()
        retrieval_mode = (
            "evidence-judge"
            if apply_evidence_judge
            else "router-citation-one-hop"
            if apply_router_citation
            else "citation-one-hop"
            if apply_one_hop_citation
            else
            "query-evolver-once"
            if apply_single_query_evolution
            else
            "query-evolution"
            if apply_query_evolution
            else "query-router"
            if apply_query_router
            else "quality"
        )
        base_retrieval_mode = (
            "citation-one-hop"
            if apply_evidence_judge
            else "query-router"
            if apply_router_citation
            else "query-evolver-once"
            if apply_one_hop_citation
            else "query-router"
        )
        derived_stage = (
            apply_single_query_evolution
            or apply_one_hop_citation
            or apply_router_citation
            or apply_evidence_judge
        )
        router_attempt_limit: int | None = None
        snapshot = (
            self.candidate_snapshot_store.load(
                case.case_id,
                retrieval_mode,
                query=case.query,
                query_date=case.query_date,
            )
            if self.candidate_snapshot_store is not None
            and self.candidate_snapshot_mode in {"replay", "resume"}
            else None
        )
        if snapshot is not None and self.candidate_snapshot_mode == "resume":
            try:
                self._validate_resumed_snapshot(snapshot, retrieval_mode)
            except ValueError as error:
                if not self._is_retryable_router_failure(snapshot, retrieval_mode):
                    raise
                if self.candidate_snapshot_store is None:
                    raise AssertionError(
                        "resume snapshot store is required"
                    ) from error
                self.candidate_snapshot_store.archive_failed_attempt(
                    case.case_id,
                    retrieval_mode,
                )
                prior_attempts = self.candidate_snapshot_store.failed_attempt_count(
                    case.case_id,
                    retrieval_mode,
                )
                if prior_attempts >= 3:
                    raise RuntimeError(
                        "Query Router retry limit exhausted for "
                        f"{case.case_id}"
                    ) from error
                router_attempt_limit = 3 - prior_attempts
                snapshot = None
        base_snapshot = (
            self.candidate_snapshot_store.load(
                case.case_id,
                base_retrieval_mode,
                query=case.query,
                query_date=case.query_date,
            )
            if derived_stage
            and self.candidate_snapshot_store is not None
            and snapshot is None
            else None
        )
        if (
            self.candidate_snapshot_mode == "replay"
            and snapshot is None
        ):
            raise RuntimeError(
                f"candidate snapshot missing for {case.case_id}:{retrieval_mode}"
            )
        if derived_stage and snapshot is None and base_snapshot is None:
            raise RuntimeError(
                f"{retrieval_mode} requires {base_retrieval_mode} "
                f"candidate snapshot for {case.case_id}"
            )
        if snapshot is not None:
            intent = snapshot.intent
            execution = snapshot.execution
        elif base_snapshot is not None:
            intent = base_snapshot.intent
            initial = base_snapshot.execution
            continuation_budget = SearchBudget(
                max_api_calls=min(500, initial.api_calls + 12),
                max_rounds=min(50, len(initial.rounds) + 2),
                max_elapsed_ms=min(
                    3_600_000,
                    initial.elapsed_ms + 180_000,
                ),
                max_model_tokens=40_000,
            )
            if apply_one_hop_citation or apply_router_citation:
                frontier = OneHopFrontier(max_seeds=3)
                seeds = frontier.rank(
                    SearchState(original_query=intent.original_query),
                    initial.candidates,
                )
                execution = (
                    await self.service.controller.continue_with_expansion(
                        intent,
                        initial,
                        tuple(seed.candidate.id for seed in seeds),
                        continuation_budget,
                        relation_type=RelationType.REFERENCES,
                    )
                )
            elif apply_evidence_judge:
                execution = initial
            else:
                execution = await self.service.controller.continue_with_crawler(
                    intent,
                    initial,
                    continuation_budget,
                    max_query_evolution_steps=1,
                    allow_citation_expansion=False,
                )
        else:
            augmenter = None
            previous_attempt_limit = None
            if router_attempt_limit is not None:
                augmenter = self.service.planner.augmenter
                previous_attempt_limit = getattr(augmenter, "max_attempts", None)
                if previous_attempt_limit is None:
                    raise RuntimeError(
                        "Query Router resume requires a bounded retry provider"
                    )
                augmenter.max_attempts = router_attempt_limit
            try:
                intent = await self.service.planner.plan(
                    CreateSearch(
                        query=case.query,
                        top_k=TOP_K,
                        published_before=case.query_date,
                        use_crawler=(
                            apply_query_router or apply_query_evolution
                        ),
                    )
                )
            finally:
                if previous_attempt_limit is not None:
                    augmenter.max_attempts = previous_attempt_limit
            if apply_query_evolution:
                execution = await self.service.controller.run(
                    intent,
                    SearchBudget(
                        max_api_calls=60,
                        max_rounds=8,
                        max_elapsed_ms=180_000,
                        max_model_tokens=40_000,
                    ),
                    use_query_evolution=True,
                )
            else:
                execution = await self.service.controller.run(
                    intent,
                    SearchBudget(
                        max_api_calls=60,
                        max_rounds=8,
                        max_elapsed_ms=180_000,
                    ),
                    use_query_evolution=False,
                )
            if self.corpus_id_resolver is not None:
                resolved_candidates = await self.corpus_id_resolver.resolve(
                    execution.candidates
                )
                if isinstance(execution, SearchExecution):
                    execution = execution.model_copy(
                        update={"candidates": tuple(resolved_candidates)}
                    )
                else:
                    execution.candidates = tuple(resolved_candidates)
        if (
            self.candidate_snapshot_store is not None
            and self.candidate_snapshot_mode in {"record", "resume"}
            and snapshot is None
        ):
            self.candidate_snapshot_store.save(
                case_id=case.case_id,
                retrieval_mode=retrieval_mode,
                query=case.query,
                query_date=case.query_date,
                intent=intent,
                execution=execution,
            )
            if (
                self.candidate_snapshot_mode == "resume"
                and retrieval_mode == "query-router"
            ):
                saved = self.candidate_snapshot_store.load(
                    case.case_id,
                    retrieval_mode,
                    query=case.query,
                    query_date=case.query_date,
                )
                try:
                    self._validate_resumed_snapshot(saved, retrieval_mode)
                except ValueError as error:
                    self.candidate_snapshot_store.archive_failed_attempt(
                        case.case_id,
                        retrieval_mode,
                    )
                    raise RuntimeError(
                        "Query Router did not produce a canonical snapshot for "
                        f"{case.case_id}"
                    ) from error
        cutoff_candidates = tuple(
            candidate
            for candidate in execution.candidates
            if not is_published_after_cutoff(
                candidate.year,
                intent.published_before,
            )
        )
        if isinstance(execution, SearchExecution):
            execution = execution.model_copy(
                update={"candidates": cutoff_candidates}
            )
        else:
            execution.candidates = cutoff_candidates
        pre_ranked = self.service.pre_ranker.rank(intent, execution.candidates)
        model_tokens = sum(
            trace.total_tokens for trace in getattr(execution, "crawler_traces", ())
        )
        if intent.analysis_trace is not None:
            model_tokens += intent.analysis_trace.total_tokens
        fallback_reasons = tuple(
            dict.fromkeys(
                (
                    *(
                        trace.fallback_reason
                        for trace in getattr(
                            execution,
                            "crawler_traces",
                            (),
                        )
                        if trace.fallback_reason
                    ),
                    *(
                        warning.code
                        for warning in intent.warnings
                        if warning.code == "QUERY_AUGMENTATION_FAILED"
                    ),
                )
            )
        )
        judge_all_failed = False
        judge_elapsed_ms = 0
        if apply_evidence_judge:
            if self.service.model_selector is None:
                raise ValueError("E4 requires selector configuration")
            judged_candidates = [
                item.candidate for item in pre_ranked[:20]
            ]
            judgement = await EvidenceJudge(
                self.service.model_selector,
                limits=JudgeLimits(
                    max_candidates=20,
                    max_model_tokens=120_000,
                ),
            ).judge(intent, judged_candidates)
            model_tokens += judgement.trace.total_tokens
            judge_elapsed_ms = judgement.trace.elapsed_ms
            fallback_reasons = tuple(
                dict.fromkeys(
                    (
                        *fallback_reasons,
                        *judgement.trace.fallback_reasons,
                    )
                )
            )
            judge_all_failed = (
                bool(judged_candidates)
                and judgement.trace.fallback_count
                >= len(judged_candidates)
            )
            related = set(judgement.related_pool)
            review = set(judgement.review_pool)
            selected_ids = related or {
                candidate.id
                for candidate in judged_candidates
                if candidate.id in review
            }
            candidates = [
                candidate
                for candidate in judged_candidates
                if candidate.id in selected_ids
            ]
            selected_candidate_ids = {
                candidate.id for candidate in candidates
            }
            candidates.extend(
                candidate
                for candidate in judged_candidates[:5]
                if candidate.id not in selected_candidate_ids
            )
        elif apply_evidence_reranking:
            verifications = None
            if apply_model_selector:
                if self.service.model_selector is None:
                    raise ValueError("B3_MODEL requires selector configuration")
                outcome = await self.service.model_selector.select(
                    intent,
                    [item.candidate for item in pre_ranked[:20]],
                )
                verifications = outcome.results
                model_tokens += outcome.trace.total_tokens
                fallback_reasons = outcome.trace.fallback_reasons
            candidates = [
                candidate
                for candidate in self.service.reranker.rank(
                    intent,
                    pre_ranked,
                    verifications,
                )
                if candidate.relevance_band is not RelevanceBand.EXCLUDED
            ][:TOP_K]
        else:
            candidates = [item.candidate for item in pre_ranked[:TOP_K]]
        calls = [
            call
            for search_round in execution.rounds
            for call in search_round.calls
        ]
        failed = bool(calls) and not any(
            call.status is ProviderCallStatus.COMPLETED for call in calls
        )
        if apply_query_router and "QUERY_AUGMENTATION_FAILED" in fallback_reasons:
            failed = True
        if judge_all_failed:
            failed = True
        output = StageSearchOutput(
            paper_ids=tuple(
                _paper_id_for_case(
                    candidate,
                    {
                        paper.paper_id.casefold()
                        for paper in case.relevant_papers
                    },
                )
                for candidate in candidates
            ),
            paper_titles=tuple(candidate.title for candidate in candidates),
            crawler_paper_titles=tuple(
                item.candidate.title for item in pre_ranked
            ),
            api_calls=execution.api_calls,
            elapsed_ms=(
                execution.elapsed_ms + judge_elapsed_ms
                if snapshot is not None or base_snapshot is not None
                else int((time.monotonic() - started) * 1000)
            ),
            model_tokens=model_tokens,
            model_fallback_reasons=fallback_reasons,
            crawler_actions=tuple(
                trace.action.value
                for trace in getattr(execution, "crawler_traces", ())
            ),
            crawler_queries=tuple(
                trace.query
                for trace in getattr(execution, "crawler_traces", ())
                if trace.query
            ),
            crawler_provider_statuses=tuple(
                _provider_call_status(call)
                for search_round in execution.rounds
                for call in search_round.calls
            ),
            citation_added_count=len(
                getattr(execution, "citation_added_candidate_ids", ())
            ),
            citation_failures=getattr(execution, "citation_failures", ()),
            source_candidate_counts={
                contribution.provider: contribution.retrieved_candidate_count
                for contribution in getattr(
                    execution,
                    "source_contributions",
                    (),
                )
            },
            failed=failed,
        )
        if (
            not apply_evidence_reranking
            and not apply_query_evolution
            and not apply_query_router
        ):
            self._b2_cache[case.case_id] = _CachedB2(
                intent=intent,
                candidates=tuple(execution.candidates),
                api_calls=output.api_calls,
                elapsed_ms=output.elapsed_ms,
                failed=output.failed,
                execution=execution,
            )
        return output

    @staticmethod
    def _validate_resumed_snapshot(snapshot, retrieval_mode: str) -> None:
        if retrieval_mode != "query-router":
            return
        trace = snapshot.intent.analysis_trace
        if (
            trace is None
            or trace.total_tokens <= 0
            or trace.model != "deepseek-v4-pro"
        ):
            raise ValueError(
                "resume requires a valid deepseek-v4-pro Query Router trace"
            )
        if any(
            warning.code == "QUERY_AUGMENTATION_FAILED"
            for warning in snapshot.intent.warnings
        ):
            raise ValueError(
                "resume rejects QUERY_AUGMENTATION_FAILED snapshots"
            )

    @staticmethod
    def _is_retryable_router_failure(snapshot, retrieval_mode: str) -> bool:
        return (
            retrieval_mode == "query-router"
            and snapshot.intent.analysis_trace is None
            and any(
                warning.code == "QUERY_AUGMENTATION_FAILED"
                for warning in snapshot.intent.warnings
            )
        )

    async def _rank_cached_b2(
        self,
        case: BenchmarkCase,
        *,
        apply_semantic_reranker: bool,
    ) -> StageSearchOutput:
        cached = self._b2_cache[case.case_id]
        started = time.monotonic()
        ranked = self.service.fusion_ranker.rank(
            cached.intent,
            cached.candidates,
        )
        if apply_semantic_reranker:
            if self.service.semantic_reranker is None:
                raise ValueError(
                    "B2_SEMANTIC requires SEMANTIC_RERANKER_MODEL"
                )
            ranked = await self.service.semantic_reranker.rerank(
                cached.intent,
                ranked,
            )
        candidates = [item.candidate for item in ranked[:TOP_K]]
        relevant_ids = {
            paper.paper_id.casefold() for paper in case.relevant_papers
        }
        rerank_ms = int((time.monotonic() - started) * 1000)
        return StageSearchOutput(
            paper_ids=tuple(
                _paper_id_for_case(candidate, relevant_ids)
                for candidate in candidates
            ),
            paper_titles=tuple(candidate.title for candidate in candidates),
            crawler_paper_titles=tuple(
                item.candidate.title for item in ranked
            ),
            crawler_provider_statuses=tuple(
                _provider_call_status(call)
                for search_round in cached.execution.rounds
                for call in search_round.calls
            ),
            api_calls=cached.api_calls,
            elapsed_ms=cached.elapsed_ms + rerank_ms,
            source_candidate_counts={
                contribution.provider: contribution.retrieved_candidate_count
                for contribution in getattr(
                    cached.execution,
                    "source_contributions",
                    (),
                )
            },
            failed=cached.failed,
        )

    async def _expand_cached_b2(self, case: BenchmarkCase) -> StageSearchOutput:
        cached = self._b2_cache[case.case_id]
        execution = await self.service.controller.continue_with_crawler(
            cached.intent,
            cached.execution,
            SearchBudget(max_rounds=4, max_model_tokens=4_000),
        )
        pre_ranked = self.service.pre_ranker.rank(
            cached.intent,
            execution.candidates,
            supplemental_queries=tuple(
                trace.query
                for trace in execution.crawler_traces
                if trace.query
            ),
        )
        candidates = [item.candidate for item in pre_ranked[:TOP_K]]
        relevant_ids = {
            paper.paper_id.casefold() for paper in case.relevant_papers
        }
        ranked_ids = [
            _paper_id_for_case(item.candidate, relevant_ids)
            for item in pre_ranked
        ]
        calls = [
            call
            for search_round in execution.rounds
            for call in search_round.calls
        ]
        return StageSearchOutput(
            paper_ids=tuple(
                _paper_id_for_case(candidate, relevant_ids)
                for candidate in candidates
            ),
            paper_titles=tuple(candidate.title for candidate in candidates),
            crawler_paper_titles=tuple(
                item.candidate.title for item in pre_ranked
            ),
            api_calls=execution.api_calls,
            elapsed_ms=execution.elapsed_ms,
            model_tokens=sum(trace.total_tokens for trace in execution.crawler_traces),
            model_fallback_reasons=tuple(
                dict.fromkeys(
                    trace.fallback_reason
                    for trace in execution.crawler_traces
                    if trace.fallback_reason
                )
            ),
            crawler_actions=tuple(
                trace.action.value for trace in execution.crawler_traces
            ),
            crawler_queries=tuple(
                trace.query
                for trace in execution.crawler_traces
                if trace.query
            ),
            crawler_provider_statuses=tuple(
                _provider_call_status(call)
                for search_round in execution.rounds
                for call in search_round.calls
            ),
            relevant_pool_ranks={
                paper_id: (
                    ranked_ids.index(paper_id) + 1
                    if paper_id in ranked_ids
                    else None
                )
                for paper_id in sorted(relevant_ids)
            },
            citation_added_count=len(
                getattr(execution, "citation_added_candidate_ids", ())
            ),
            citation_failures=getattr(execution, "citation_failures", ()),
            source_candidate_counts={
                contribution.provider: contribution.retrieved_candidate_count
                for contribution in getattr(
                    execution,
                    "source_contributions",
                    (),
                )
            },
            failed=bool(calls)
            and not any(call.status is ProviderCallStatus.COMPLETED for call in calls),
        )

    async def _rerank_cached_b2(
        self,
        case: BenchmarkCase,
        *,
        apply_model_selector: bool,
    ) -> StageSearchOutput:
        cached = self._b2_cache[case.case_id]
        started = time.monotonic()
        pre_ranked = self.service.pre_ranker.rank(cached.intent, cached.candidates)
        verifications = None
        model_tokens = 0
        fallback_reasons: tuple[str, ...] = ()
        if apply_model_selector:
            if self.service.model_selector is None:
                raise ValueError("B3_MODEL requires selector configuration")
            outcome = await self.service.model_selector.select(
                cached.intent,
                [item.candidate for item in pre_ranked[:20]],
            )
            verifications = outcome.results
            model_tokens = outcome.trace.total_tokens
            fallback_reasons = outcome.trace.fallback_reasons
        candidates = [
            candidate
            for candidate in self.service.reranker.rank(
                cached.intent,
                pre_ranked,
                verifications,
            )
            if candidate.relevance_band is not RelevanceBand.EXCLUDED
        ][:TOP_K]
        rerank_ms = int((time.monotonic() - started) * 1000)
        return StageSearchOutput(
            paper_ids=tuple(
                _paper_id_for_case(
                    candidate,
                    {
                        paper.paper_id.casefold()
                        for paper in case.relevant_papers
                    },
                )
                for candidate in candidates
            ),
            paper_titles=tuple(candidate.title for candidate in candidates),
            crawler_paper_titles=tuple(
                item.candidate.title for item in pre_ranked
            ),
            crawler_provider_statuses=tuple(
                _provider_call_status(call)
                for search_round in cached.execution.rounds
                for call in search_round.calls
            ),
            api_calls=cached.api_calls,
            elapsed_ms=cached.elapsed_ms + rerank_ms,
            model_tokens=model_tokens,
            model_fallback_reasons=fallback_reasons,
            failed=cached.failed,
        )


async def run_live_comparison(
    cases: Sequence[BenchmarkCase],
    *,
    system_version: str,
    include_model_stage: bool = False,
    include_crawler_stage: bool = False,
) -> ComparisonReport:
    with tempfile.TemporaryDirectory(prefix="paper-search-comparison-") as data_dir:
        service = build_default_service(Settings(data_dir=Path(data_dir)))
        return await evaluate_comparison(
            cases,
            LiveComparisonBackend(service),
            system_version=system_version,
            stages=(
                *DEFAULT_STAGES,
                *((ComparisonStage.B3_MODEL,) if include_model_stage else ()),
                *((ComparisonStage.B4,) if include_crawler_stage else ()),
            ),
        )


async def run_live_stage(
    cases: Sequence[BenchmarkCase],
    stage: ComparisonStage,
) -> StageReport:
    with tempfile.TemporaryDirectory(prefix="paper-search-comparison-") as data_dir:
        service = build_default_service(Settings(data_dir=Path(data_dir)))
        return await evaluate_stage(cases, LiveComparisonBackend(service), stage)


def write_report(path: Path, report: ComparisonReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as temporary:
        temporary.write(content)
        temporary_path = Path(temporary.name)
    try:
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the staged development comparison")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--system-version", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--only-stage", choices=[stage.value for stage in ComparisonStage])
    parser.add_argument("--base-report", type=Path)
    parser.add_argument("--include-model-stage", action="store_true")
    parser.add_argument("--include-crawler-stage", action="store_true")
    parser.add_argument("--live", action="store_true")
    arguments = parser.parse_args(argv)
    if not arguments.live:
        parser.error("Development comparison requires explicit --live")
    if not re.fullmatch(r"[0-9a-f]{40}", arguments.system_version):
        parser.error("--system-version must be a 40-character lowercase Git revision")
    cases = load_benchmark_cases(arguments.cases)
    if arguments.limit is not None:
        if not 1 <= arguments.limit <= len(cases):
            parser.error("--limit must select at least one available case")
        cases = cases[: arguments.limit]
    if arguments.only_stage:
        if arguments.base_report is None:
            parser.error("--only-stage requires --base-report")
        base_report = ComparisonReport.model_validate_json(arguments.base_report.read_text())
        if base_report.system_version != arguments.system_version:
            parser.error("--base-report system version does not match --system-version")
        if base_report.case_count != len(cases):
            parser.error("--base-report case count does not match selected cases")
        replacement = asyncio.run(
            run_live_stage(cases, ComparisonStage(arguments.only_stage))
        )
        report = replace_stage(base_report, replacement)
    else:
        if arguments.base_report is not None:
            parser.error("--base-report requires --only-stage")
        report = asyncio.run(
            run_live_comparison(
                cases,
                system_version=arguments.system_version,
                include_model_stage=arguments.include_model_stage,
                include_crawler_stage=arguments.include_crawler_stage,
            )
        )
    write_report(arguments.output, report)


if __name__ == "__main__":
    main()
