from inspect_ai.scorer import Scorer, grouped, mean, scorer, stderr

from paper_search.evaluation.astabench_scorer import configure_astabench_scorer


@scorer(
    metrics=[
        grouped(
            mean(),
            group_key="score_type",
            all="samples",
            all_label="adjusted_f1_micro_avg",
        ),
        stderr(),
    ]
)
def paper_search_modified_score_paper_finder() -> Scorer:
    from astabench.evals.paper_finder.task import score_paper_finder

    configure_astabench_scorer()
    return score_paper_finder()
