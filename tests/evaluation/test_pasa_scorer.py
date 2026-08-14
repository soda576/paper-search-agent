from paper_search.evaluation.pasa_scorer import (
    SCORER_VERSION,
    normalize_pasa_title,
    score_pasa_titles,
)


def test_pasa_title_normalization_matches_published_keep_letters() -> None:
    assert SCORER_VERSION == "pasa-title-letters-v1"
    assert normalize_pasa_title("BERT: Pre-training 2.0!") == "bertpretraining"


def test_pasa_scorer_deduplicates_normalized_titles() -> None:
    score = score_pasa_titles(
        predicted_titles=[
            "Attention Is All You Need",
            "Attention-is-all-you-need!",
            "Unrelated",
        ],
        relevant_titles=["Attention Is All You Need", "Another Paper"],
    )

    assert score.metrics.true_positives == 1
    assert score.metrics.predicted_count == 2
    assert score.metrics.relevant_count == 2
    assert score.metrics.precision == 0.5
    assert score.metrics.recall == 0.5
    assert score.metrics.f1 == 0.5
