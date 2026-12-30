"""Runtime adapter for the frozen P15R Flash Ranker output policy."""

import hashlib
import json
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Protocol

from paper_search.evaluation.p14_dedup import (
    DeduplicatedCandidatePool,
    deduplicate_ranked_candidates,
)
from paper_search.evaluation.p15_compact import (
    P15CompactClient,
    P15CompactError,
    P15Configuration,
    P15RankerRecord,
    validate_ranker_record,
)
from paper_search.literature.candidate_pool import normalize_doi
from paper_search.models import PaperCandidate
from paper_search.planning.models import ParsedSearchIntent

P15_FORMAL_RESULT_LIMIT = 5
P15_RANKER_INPUT_LIMIT = 20
P15_E3_POOL_LIMIT = 100
P23_FORMAL_RESULT_LIMIT = 20


class P15RankerClient(Protocol):
    async def rank(self, pool: DeduplicatedCandidatePool) -> P15RankerRecord: ...


@dataclass(frozen=True)
class P15FinalRankerOutcome:
    formal_candidates: list[PaperCandidate]
    additional_candidates: list[PaperCandidate]
    trace: dict[str, object]
    model_tokens: int
    runtime_pool: tuple[PaperCandidate, ...] = ()


class P15FinalRanker:
    """Apply P15R or an explicit deterministic E3-derived Top-5 fallback."""

    def __init__(
        self,
        client: P15RankerClient | None = None,
        *,
        configuration: P15Configuration | None = None,
    ) -> None:
        self.configuration = configuration or P15Configuration()
        self.client = client

    async def rank(
        self,
        intent: ParsedSearchIntent,
        candidates: list[PaperCandidate],
        *,
        case_id: str,
    ) -> P15FinalRankerOutcome:
        pool = self._pool(intent, candidates, case_id=case_id)
        ranked_pool = list(pool.candidates)
        if len(ranked_pool) < P15_RANKER_INPUT_LIMIT:
            return self._fallback(
                ranked_pool,
                pool=pool,
                failure_code="P15_RANKER_TOP20_UNAVAILABLE",
            )
        if self.client is None:
            return self._fallback(
                ranked_pool,
                pool=pool,
                failure_code="P15_RANKER_NOT_CONFIGURED",
            )
        try:
            record = await self.client.rank(pool)
            return materialize_p15r_record(
                pool, record, self.configuration,
                base_url=self.client.base_url if isinstance(self.client, P15CompactClient) else "",
            )
        except (P15CompactError, ValueError) as error:
            return self._fallback(
                ranked_pool,
                pool=pool,
                failure_code=(
                    error.code
                    if isinstance(error, P15CompactError)
                    else "P15_RANKER_RECORD_INVALID"
                ),
                error=error if isinstance(error, P15CompactError) else None,
            )
        except Exception:
            return self._fallback(
                ranked_pool,
                pool=pool,
                failure_code="P15_RANKER_UNEXPECTED_FAILURE",
            )

    def _pool(
        self,
        intent: ParsedSearchIntent,
        candidates: list[PaperCandidate],
        *,
        case_id: str,
    ) -> DeduplicatedCandidatePool:
        e3_candidates = tuple(candidates[:P15_E3_POOL_LIMIT])
        fused, removed = deduplicate_ranked_candidates(intent, e3_candidates)
        return DeduplicatedCandidatePool(
            source_snapshot_sha256=_source_sha256(e3_candidates),
            source_retrieval_mode="router-evolver-references-one-hop",
            case_id=case_id,
            query=intent.original_query,
            query_date=None,
            intent=intent,
            source_candidate_count=len(e3_candidates),
            candidates=fused,
            removed_duplicates=removed,
            recorded_at=datetime.now(UTC),
        )

    def _fallback(
        self,
        ranked_pool,
        *,
        pool: DeduplicatedCandidatePool,
        failure_code: str,
        error: P15CompactError | None = None,
    ) -> P15FinalRankerOutcome:
        candidates = [item.candidate.model_copy(deep=True) for item in ranked_pool[:20]]
        return P15FinalRankerOutcome(
            formal_candidates=candidates[:P15_FORMAL_RESULT_LIMIT],
            additional_candidates=candidates[P15_FORMAL_RESULT_LIMIT:],
            trace={
                "schema_version": 1,
                "policy": "p15r_flash_ranker_top5",
                "status": "deterministic_fallback",
                "failure_code": failure_code,
                "configuration_fingerprint": self.configuration.fingerprint,
                "source_snapshot_sha256": pool.source_snapshot_sha256,
                "source_candidate_count": pool.source_candidate_count,
                "deduplicated_candidate_count": len(ranked_pool),
                "removed_duplicate_count": len(pool.removed_duplicates),
                "ranker_input_candidate_ids": [
                    str(item.candidate.id) for item in ranked_pool[:20]
                ],
                "formal_candidate_ids": [
                    str(candidate.id) for candidate in candidates[:P15_FORMAL_RESULT_LIMIT]
                ],
                "additional_candidate_ids": [
                    str(candidate.id) for candidate in candidates[P15_FORMAL_RESULT_LIMIT:]
                ],
                "model_trace": (
                    {
                        "model": self.configuration.model,
                        "actual_model": error.actual_model,
                        "prompt_tokens": error.prompt_tokens,
                        "completion_tokens": error.completion_tokens,
                        "elapsed_ms": error.elapsed_ms,
                        "finish_reason": error.finish_reason,
                        "usage_known": error.usage_known,
                    }
                    if error is not None
                    else None
                ),
            },
            runtime_pool=tuple(item.candidate for item in pool.candidates),
            model_tokens=(
                error.prompt_tokens + error.completion_tokens
                if error is not None
                else 0
            ),
        )


def apply_p23_runtime_output_strategy(
    outcome: P15FinalRankerOutcome,
) -> P15FinalRankerOutcome:
    """Expose twenty priority results and the remaining existing pool at runtime.

    The frozen record and its model order stay unchanged. Supplementary pool
    candidates and deterministic fallback results carry no model ranking score.
    """
    completed = outcome.trace.get("status") == "completed"
    ordered = [*outcome.formal_candidates, *outcome.additional_candidates]
    if completed and any(candidate.ranking_score is None for candidate in ordered[:5]):
        return outcome
    seen_ids = {candidate.id for candidate in ordered}
    seen_dois = {normalize_doi(candidate.doi) for candidate in ordered if candidate.doi}
    for candidate in outcome.runtime_pool:
        doi = normalize_doi(candidate.doi)
        if candidate.id in seen_ids or (doi and doi in seen_dois):
            continue
        ordered.append(candidate.model_copy(update={"ranking_score": None}))
        seen_ids.add(candidate.id)
        if doi:
            seen_dois.add(doi)
    ordered = ordered[:P15_E3_POOL_LIMIT]
    if not completed:
        ordered = [candidate.model_copy(update={"ranking_score": None}) for candidate in ordered]
    output_k = min(P23_FORMAL_RESULT_LIMIT, len(ordered))
    return replace(
        outcome,
        formal_candidates=ordered[:output_k],
        additional_candidates=ordered[output_k:],
        trace={
            **outcome.trace,
            "policy": "p23_fixed_top20",
            "formal_candidate_ids": [str(candidate.id) for candidate in ordered[:output_k]],
            "additional_candidate_ids": [str(candidate.id) for candidate in ordered[output_k:]],
            "runtime_output_strategy": "fixed_top20",
            "runtime_output_k": output_k,
        },
    )


def materialize_p15r_record(
    pool: DeduplicatedCandidatePool,
    record: P15RankerRecord,
    configuration: P15Configuration,
    *, base_url: str = "",
) -> P15FinalRankerOutcome:
    """Turn one validated frozen record into the runtime's formal/additional split."""
    validate_ranker_record(record, pool, configuration, base_url=base_url)
    ranked_pool = list(pool.candidates)
    by_id = {item.candidate.id: item.candidate for item in ranked_pool[:20]}
    ranked_candidates = [
        by_id[candidate_id].model_copy(
            update={"ranking_score": record.scores[candidate_id] / 100}
        )
        for candidate_id in record.ranked_candidate_ids
    ]
    return P15FinalRankerOutcome(
        formal_candidates=ranked_candidates[:P15_FORMAL_RESULT_LIMIT],
        additional_candidates=ranked_candidates[P15_FORMAL_RESULT_LIMIT:],
        trace={
            "schema_version": 1,
            "policy": "p15r_flash_ranker_top5",
            "status": "completed",
            "failure_code": None,
            "configuration_fingerprint": configuration.fingerprint,
            "source_snapshot_sha256": pool.source_snapshot_sha256,
            "source_candidate_count": pool.source_candidate_count,
            "deduplicated_candidate_count": len(ranked_pool),
            "removed_duplicate_count": len(pool.removed_duplicates),
            "ranker_input_candidate_ids": [
                str(item.candidate.id) for item in ranked_pool[:20]
            ],
            "formal_candidate_ids": [
                str(candidate.id) for candidate in ranked_candidates[:P15_FORMAL_RESULT_LIMIT]
            ],
            "additional_candidate_ids": [
                str(candidate.id) for candidate in ranked_candidates[P15_FORMAL_RESULT_LIMIT:]
            ],
            "model_trace": record.trace.model_dump(mode="json"),
        },
        model_tokens=record.trace.total_tokens,
        runtime_pool=tuple(item.candidate for item in pool.candidates),
    )


def build_p15_final_ranker(
    *,
    base_url: str | None,
    api_key: str | None,
) -> P15FinalRanker:
    configuration = P15Configuration()
    client = (
        P15CompactClient(
            base_url=base_url,
            api_key=api_key,
            configuration=configuration,
        )
        if base_url and api_key
        else None
    )
    return P15FinalRanker(client, configuration=configuration)


def _source_sha256(candidates: tuple[PaperCandidate, ...]) -> str:
    payload = [candidate.model_dump(mode="json") for candidate in candidates]
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
