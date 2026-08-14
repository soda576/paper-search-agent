from pydantic import BaseModel


class RetrievalMetrics(BaseModel):
    precision: float
    recall: float
    f1: float
    true_positives: int
    predicted_count: int
    relevant_count: int


def precision_recall_f1(*, predicted: list[str], relevant: set[str]) -> RetrievalMetrics:
    unique_predictions = set(predicted)
    true_positives = len(unique_predictions & relevant)
    precision = true_positives / len(unique_predictions) if unique_predictions else 0.0
    recall = true_positives / len(relevant) if relevant else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return RetrievalMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        true_positives=true_positives,
        predicted_count=len(unique_predictions),
        relevant_count=len(relevant),
    )
