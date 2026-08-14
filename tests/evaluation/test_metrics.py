from paper_search.evaluation.metrics import precision_recall_f1


def test_precision_recall_f1_uses_unique_paper_ids() -> None:
    result = precision_recall_f1(
        predicted=["W1", "W1", "W2"],
        relevant={"W1", "W3"},
    )

    assert result.precision == 0.5
    assert result.recall == 0.5
    assert result.f1 == 0.5


def test_empty_prediction_has_zero_scores() -> None:
    result = precision_recall_f1(predicted=[], relevant={"W1"})

    assert result.precision == 0
    assert result.recall == 0
    assert result.f1 == 0
