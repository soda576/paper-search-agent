from pathlib import Path

import pytest

from paper_search.evaluation.cases import BenchmarkSplit, EvaluationRole
from paper_search.evaluation.comparison_runner import (
    ComparisonStage,
    StageSearchOutput,
    load_benchmark_cases,
)
from paper_search.evaluation.external_runner import (
    _validate_experiment_agents,
    evaluate_external_validation,
    load_external_validation_dataset,
    select_deterministic_dev_subset,
    select_deterministic_nested_dev_subset,
)


class FixedBackend:
    async def search(self, stage, case):
        return StageSearchOutput(
            paper_ids=(case.relevant_papers[0].paper_id,),
            api_calls=1,
            elapsed_ms=1,
        )


class ConfiguredAgentService:
    planner = type("Planner", (), {"augmenter": object()})()
    controller = type(
        "Controller",
        (),
        {"query_evolver": object()},
    )()
    model_selector = object()


def test_e1_rejects_missing_query_router() -> None:
    service = type(
        "Service",
        (),
        {
            "planner": type("Planner", (), {"augmenter": None})(),
            "controller": type(
                "Controller",
                (),
                {"query_evolver": object()},
            )(),
            "model_selector": object(),
        },
    )()

    with pytest.raises(ValueError, match="E1 requires"):
        _validate_experiment_agents(ComparisonStage.E1, service)


def test_e2_rejects_missing_query_evolver() -> None:
    service = type(
        "Service",
        (),
        {
            "planner": type("Planner", (), {"augmenter": object()})(),
            "controller": type(
                "Controller",
                (),
                {"query_evolver": None},
            )(),
            "model_selector": object(),
        },
    )()

    with pytest.raises(ValueError, match="E2 requires"):
        _validate_experiment_agents(ComparisonStage.E2, service)


def test_e4_rejects_missing_evidence_judge() -> None:
    service = type(
        "Service",
        (),
        {
            "planner": type("Planner", (), {"augmenter": object()})(),
            "controller": type(
                "Controller",
                (),
                {"query_evolver": object()},
            )(),
            "model_selector": None,
        },
    )()

    with pytest.raises(ValueError, match="E4 requires"):
        _validate_experiment_agents(ComparisonStage.E4, service)


def test_external_runner_loads_pasa_auto_dev_as_validation(tmp_path: Path) -> None:
    source = tmp_path / "dev.jsonl"
    source.write_text(
        '{"qid":"AutoScholarQuery_0","question":"paper retrieval",'
        '"answer":["Paper Retrieval"],'
        '"answer_arxiv_id":["2309.04564"],'
        '"source_meta":{"published_time":"20241001"}}\n'
    )

    adapted, dataset_id = load_external_validation_dataset(
        "pasa-auto-dev",
        source,
        upstream_version="pinned-revision",
    )

    assert dataset_id == "pasa-auto-scholar-query-dev"
    assert adapted.issues == ()
    assert adapted.cases[0].split is BenchmarkSplit.EXTERNAL_VALIDATION


@pytest.mark.asyncio
async def test_external_runner_rejects_non_validation_split() -> None:
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0]

    with pytest.raises(ValueError, match="rejects test and development"):
        await evaluate_external_validation(
            [case],
            dataset_id="example",
            upstream_version="v1",
            system_version="test",
        )


@pytest.mark.asyncio
async def test_external_runner_reports_b2_and_b3(monkeypatch) -> None:
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0].model_copy(
        update={"split": BenchmarkSplit.EXTERNAL_VALIDATION}
    )
    monkeypatch.setattr(
        "paper_search.evaluation.external_runner.LiveComparisonBackend",
        lambda _service, **_options: FixedBackend(),
    )
    monkeypatch.setattr(
        "paper_search.evaluation.external_runner.build_default_service",
        lambda _settings: type(
            "Service",
            (),
            {
                "planner": type(
                    "Planner",
                    (),
                    {"augmenter": object()},
                )(),
                "controller": type(
                    "Controller",
                    (),
                    {"query_evolver": object()},
                )(),
                "model_selector": object(),
            },
        )(),
    )

    report = await evaluate_external_validation(
        [case],
        dataset_id="example",
        upstream_version="v1",
        system_version="test",
    )

    assert report.split is BenchmarkSplit.EXTERNAL_VALIDATION
    assert report.evaluation_role is EvaluationRole.DEVELOPMENT
    assert report.upstream_split == "validation"
    assert report.test_guided is False
    assert [stage.stage for stage in report.stages] == [
        ComparisonStage.B2,
        ComparisonStage.B3,
    ]
    assert all(stage.macro_recall == 1 for stage in report.stages)


def test_dev100_selection_depends_only_on_case_id() -> None:
    cases = [
        load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0],
        load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[1],
    ]
    changed_gold = [
        case.model_copy(
            update={
                "relevant_papers": tuple(
                    paper.model_copy(update={"paper_id": f"changed-{index}"})
                    for paper in case.relevant_papers
                )
            }
        )
        for index, case in enumerate(cases)
    ]

    selected = select_deterministic_dev_subset(cases, size=1)
    selected_after_gold_change = select_deterministic_dev_subset(
        changed_gold,
        size=1,
    )

    assert [case.case_id for case in selected] == [
        case.case_id for case in selected_after_gold_change
    ]


def test_dev20_is_a_deterministic_nested_subset_of_dev100() -> None:
    cases = [
        load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[
            index % 40
        ].model_copy(update={"case_id": f"case-{index}"})
        for index in range(120)
    ]

    dev100 = select_deterministic_dev_subset(cases, size=100)
    dev20 = select_deterministic_nested_dev_subset(
        cases,
        parent_size=100,
        size=20,
    )

    assert dev20 == select_deterministic_dev_subset(dev100, size=20)
    assert {case.case_id for case in dev20} <= {
        case.case_id for case in dev100
    }


@pytest.mark.asyncio
async def test_external_runner_can_run_single_p13_experiment_stage(
    monkeypatch,
) -> None:
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[
        0
    ].model_copy(update={"split": BenchmarkSplit.EXTERNAL_VALIDATION})
    monkeypatch.setattr(
        "paper_search.evaluation.external_runner.LiveComparisonBackend",
        lambda _service, **_options: FixedBackend(),
    )
    monkeypatch.setattr(
        "paper_search.evaluation.external_runner.build_default_service",
        lambda _settings: ConfiguredAgentService(),
    )

    report = await evaluate_external_validation(
        [case],
        dataset_id="example",
        upstream_version="v1",
        system_version="test",
        experiment_stage=ComparisonStage.E1,
    )

    assert [stage.stage for stage in report.stages] == [
        ComparisonStage.E1
    ]


@pytest.mark.asyncio
async def test_external_runner_can_append_supervised_agent_stage(monkeypatch) -> None:
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0].model_copy(
        update={"split": BenchmarkSplit.EXTERNAL_VALIDATION}
    )
    monkeypatch.setattr(
        "paper_search.evaluation.external_runner.LiveComparisonBackend",
        lambda _service, **_options: FixedBackend(),
    )
    monkeypatch.setattr(
        "paper_search.evaluation.external_runner.build_default_service",
        lambda _settings: object(),
    )

    report = await evaluate_external_validation(
        [case],
        dataset_id="example",
        upstream_version="v1",
        system_version="test",
        include_agent_stage=True,
    )

    assert [stage.stage for stage in report.stages] == [
        ComparisonStage.B2,
        ComparisonStage.B3,
        ComparisonStage.B5_AGENT,
    ]


@pytest.mark.asyncio
async def test_external_runner_can_compare_fixed_pool_rerankers(monkeypatch) -> None:
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0].model_copy(
        update={"split": BenchmarkSplit.EXTERNAL_VALIDATION}
    )
    monkeypatch.setattr(
        "paper_search.evaluation.external_runner.LiveComparisonBackend",
        lambda _service, **_options: FixedBackend(),
    )
    monkeypatch.setattr(
        "paper_search.evaluation.external_runner.build_default_service",
        lambda _settings: object(),
    )

    report = await evaluate_external_validation(
        [case],
        dataset_id="example",
        upstream_version="v1",
        system_version="test",
        include_rrf_stage=True,
        include_semantic_reranker_stage=True,
    )

    assert [stage.stage for stage in report.stages] == [
        ComparisonStage.B2,
        ComparisonStage.B2_RRF,
        ComparisonStage.B2_SEMANTIC,
        ComparisonStage.B3,
    ]


@pytest.mark.asyncio
async def test_external_runner_can_run_only_supervised_agent_stage(monkeypatch) -> None:
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0].model_copy(
        update={"split": BenchmarkSplit.EXTERNAL_VALIDATION}
    )
    monkeypatch.setattr(
        "paper_search.evaluation.external_runner.LiveComparisonBackend",
        lambda _service, **_options: FixedBackend(),
    )
    monkeypatch.setattr(
        "paper_search.evaluation.external_runner.build_default_service",
        lambda _settings: object(),
    )

    report = await evaluate_external_validation(
        [case],
        dataset_id="example",
        upstream_version="v1",
        system_version="test",
        only_agent_stage=True,
    )

    assert [stage.stage for stage in report.stages] == [
        ComparisonStage.B5_AGENT,
    ]


@pytest.mark.asyncio
async def test_external_runner_enables_strict_agent_execution(monkeypatch) -> None:
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0].model_copy(
        update={"split": BenchmarkSplit.EXTERNAL_VALIDATION}
    )
    options = {}

    def build_backend(_service, **received_options):
        options.update(received_options)
        return FixedBackend()

    monkeypatch.setattr(
        "paper_search.evaluation.external_runner.LiveComparisonBackend",
        build_backend,
    )
    monkeypatch.setattr(
        "paper_search.evaluation.external_runner.build_default_service",
        lambda _settings: object(),
    )

    await evaluate_external_validation(
        [case],
        dataset_id="example",
        upstream_version="v1",
        system_version="test",
        only_agent_stage=True,
    )

    assert options["strict_agent_execution"] is True


@pytest.mark.asyncio
async def test_external_runner_passes_source_snapshot_configuration(
    monkeypatch,
    tmp_path: Path,
) -> None:
    case = load_benchmark_cases(Path("evaluation/benchmark_cases.jsonl"))[0].model_copy(
        update={"split": BenchmarkSplit.EXTERNAL_VALIDATION}
    )
    received_settings = []

    def build_service(settings):
        received_settings.append(settings)
        return object()

    monkeypatch.setattr(
        "paper_search.evaluation.external_runner.LiveComparisonBackend",
        lambda _service, **_options: FixedBackend(),
    )
    monkeypatch.setattr(
        "paper_search.evaluation.external_runner.build_default_service",
        build_service,
    )

    await evaluate_external_validation(
        [case],
        dataset_id="example",
        upstream_version="v1",
        system_version="test",
        source_snapshot_dir=tmp_path,
        source_snapshot_mode="replay",
    )

    assert received_settings[0].source_snapshot_dir == tmp_path
    assert received_settings[0].source_snapshot_mode == "replay"
