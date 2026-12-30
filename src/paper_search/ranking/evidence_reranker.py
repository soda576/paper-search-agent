from collections.abc import Mapping, Sequence
from uuid import UUID

from paper_search.models import PaperCandidate
from paper_search.planning.models import ParsedSearchIntent
from paper_search.ranking.pre_ranker import ScoredCandidate
from paper_search.verification.models import RelevanceBand, VerificationResult
from paper_search.verification.verifier import DeterministicVerifier

_BAND_ORDER = {
    RelevanceBand.HIGH: 0,
    RelevanceBand.PARTIAL: 1,
    RelevanceBand.PENDING_VERIFICATION: 2,
    RelevanceBand.EXCLUDED: 3,
}


class EvidenceReranker:
    def __init__(self, verifier: DeterministicVerifier) -> None:
        self.verifier = verifier

    def rank(
        self,
        intent: ParsedSearchIntent,
        candidates: Sequence[ScoredCandidate],
        verifications: Mapping[UUID, VerificationResult] | None = None,
    ) -> list[PaperCandidate]:
        ranked: list[PaperCandidate] = []
        for scored in candidates:
            verification = (verifications or {}).get(scored.candidate.id)
            if verification is None:
                verification = self.verifier.verify(intent, scored.candidate)
            ranking_score = 0.65 * scored.score + 0.35 * verification.score
            ranked.append(
                scored.candidate.model_copy(
                    update={
                        "ranking_score": ranking_score,
                        "ranking_components": {"retrieval": scored.score, "verification": verification.score},
                        "relevance_band": verification.band,
                        "criterion_judgements": list(verification.judgements),
                        "match_reasons": verification.reasons,
                    },
                    deep=True,
                )
            )
        return sorted(
            ranked,
            key=lambda candidate: (
                _BAND_ORDER[candidate.relevance_band],
                -(candidate.ranking_score or 0.0),
                str(candidate.id),
            ),
        )
