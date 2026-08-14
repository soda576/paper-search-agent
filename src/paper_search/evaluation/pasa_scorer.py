from collections.abc import Iterable
from dataclasses import dataclass

from paper_search.evaluation.metrics import RetrievalMetrics

SCORER_VERSION = "pasa-title-letters-v1"


def normalize_pasa_title(title: str) -> str:
    """Reproduce PaSa's published keep_letters title normalization."""
    return "".join(character for character in title if character.isalpha()).casefold()


@dataclass(frozen=True)
class PasaScore:
    metrics: RetrievalMetrics
    normalized_predictions: frozenset[str]
    normalized_relevant: frozenset[str]


def score_pasa_titles(
    *,
    predicted_titles: Iterable[str],
    relevant_titles: Iterable[str],
) -> PasaScore:
    predicted = frozenset(
        normalized
        for title in predicted_titles
        if (normalized := normalize_pasa_title(title))
    )
    relevant = frozenset(
        normalized
        for title in relevant_titles
        if (normalized := normalize_pasa_title(title))
    )
    true_positives = len(predicted & relevant)
    precision = true_positives / len(predicted) if predicted else 0.0
    recall = true_positives / len(relevant) if relevant else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return PasaScore(
        metrics=RetrievalMetrics(
            precision=precision,
            recall=recall,
            f1=f1,
            true_positives=true_positives,
            predicted_count=len(predicted),
            relevant_count=len(relevant),
        ),
        normalized_predictions=predicted,
        normalized_relevant=relevant,
    )
