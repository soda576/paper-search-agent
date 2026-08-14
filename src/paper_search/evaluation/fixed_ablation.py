import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from paper_search.evaluation.adapters.astabench_official import (
    AstaBroadScorerCriteria,
    AstaPaperFinderCase,
    AstaSpecificScorerCriteria,
)
from paper_search.models import PaperCandidate


@dataclass(frozen=True)
class CorpusIdResolutionCounts:
    candidate_count: int
    before_corpus_id_count: int
    resolution_requested_count: int
    resolved_count: int
    resolution_failed_count: int
    no_stable_identifier_count: int
    after_corpus_id_count: int


class FixedAblationManifest(BaseModel):
    schema_version: int = 1
    dataset_id: str
    upstream_version: str
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    strata: dict[str, tuple[str, ...]]

    @property
    def case_ids(self) -> tuple[str, ...]:
        return tuple(
            case_id
            for case_ids in self.strata.values()
            for case_id in case_ids
        )


def percentile(values: list[int], fraction: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(len(ordered) * fraction) - 1)
    return ordered[index]


def load_fixed_manifest(path: Path) -> FixedAblationManifest:
    return FixedAblationManifest.model_validate_json(path.read_text())


def select_fixed_cases(
    cases: tuple[AstaPaperFinderCase, ...],
    manifest: FixedAblationManifest,
    *,
    source_path: Path,
) -> tuple[AstaPaperFinderCase, ...]:
    digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if digest != manifest.source_sha256:
        raise ValueError("Asta validation source SHA-256 does not match manifest")
    by_id = {case.query_id: case for case in cases}
    missing = [case_id for case_id in manifest.case_ids if case_id not in by_id]
    if missing:
        raise ValueError(f"fixed ablation cases are missing: {missing}")
    if len(set(manifest.case_ids)) != len(manifest.case_ids):
        raise ValueError("fixed ablation case IDs must be unique")
    return tuple(by_id[case_id] for case_id in manifest.case_ids)


def relevant_corpus_ids(case: AstaPaperFinderCase) -> frozenset[str]:
    criteria = case.scorer_criteria
    if isinstance(criteria, AstaBroadScorerCriteria):
        return frozenset(criteria.known_to_be_good)
    if isinstance(criteria, AstaSpecificScorerCriteria):
        return frozenset(criteria.corpus_ids)
    raise TypeError("unsupported Asta scorer criteria")


def candidate_corpus_ids(
    candidates: tuple[PaperCandidate, ...],
) -> tuple[str, ...]:
    values = []
    for candidate in candidates:
        corpus_id = next(
            (
                item.provider_work_id.partition(":")[2]
                for item in candidate.provenance
                if item.provider_work_id.casefold().startswith("corpusid:")
                and item.provider_work_id.partition(":")[2].isdigit()
            ),
            None,
        )
        if corpus_id is not None:
            values.append(corpus_id)
    return tuple(dict.fromkeys(values))


def corpus_id_resolution_counts(
    before: tuple[PaperCandidate, ...],
    after: tuple[PaperCandidate, ...],
) -> CorpusIdResolutionCounts:
    if len(before) != len(after):
        raise ValueError("before and after candidate counts must match")
    before_has_id = tuple(_candidate_has_corpus_id(item) for item in before)
    after_has_id = tuple(_candidate_has_corpus_id(item) for item in after)
    requested = tuple(
        not has_id and bool(item.doi or item.arxiv_id or item.pmid)
        for item, has_id in zip(before, before_has_id, strict=True)
    )
    resolved = tuple(
        was_requested and now_has_id
        for was_requested, now_has_id in zip(
            requested,
            after_has_id,
            strict=True,
        )
    )
    return CorpusIdResolutionCounts(
        candidate_count=len(before),
        before_corpus_id_count=sum(before_has_id),
        resolution_requested_count=sum(requested),
        resolved_count=sum(resolved),
        resolution_failed_count=sum(requested) - sum(resolved),
        no_stable_identifier_count=sum(
            not has_id and not was_requested
            for has_id, was_requested in zip(
                before_has_id,
                requested,
                strict=True,
            )
        ),
        after_corpus_id_count=sum(after_has_id),
    )


def _candidate_has_corpus_id(candidate: PaperCandidate) -> bool:
    return any(
        item.provider_work_id.casefold().startswith("corpusid:")
        and item.provider_work_id.partition(":")[2].isdigit()
        for item in candidate.provenance
    )


def recall_at(
    predicted_ids: tuple[str, ...],
    relevant_ids: frozenset[str],
    limit: int,
) -> float | None:
    if not relevant_ids:
        return None
    return len(set(predicted_ids[:limit]).intersection(relevant_ids)) / len(
        relevant_ids
    )


def manifest_json(manifest: FixedAblationManifest) -> str:
    return json.dumps(
        manifest.model_dump(mode="json"),
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )
