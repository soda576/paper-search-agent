import json
from pathlib import Path

import pytest

from paper_search.config import Settings
from paper_search.evaluation import c2_smoke_runner
from paper_search.models import SearchStatus


def observation(
    *,
    case_id: str = "zh-transformer",
    elapsed_ms: int = 1_200,
    api_calls: int = 3,
    rounds: int = 1,
) -> c2_smoke_runner.LiveObservation:
    return c2_smoke_runner.LiveObservation(
        case_id=case_id,
        status=SearchStatus.COMPLETED,
        elapsed_ms=elapsed_ms,
        api_calls=api_calls,
        rounds=rounds,
        provider_statuses={"openalex": "completed", "semantic_scholar": "failed"},
    )


def test_latency_summary_uses_nearest_rank_percentiles() -> None:
    summary = c2_smoke_runner.summarize_latency([1_000, 2_000, 3_000, 4_000, 5_000, 6_000])

    assert summary.p50_ms == 3_000
    assert summary.p95_ms == 6_000
    assert summary.max_ms == 6_000


def test_latency_summary_rejects_empty_observations() -> None:
    with pytest.raises(ValueError, match="at least one"):
        c2_smoke_runner.summarize_latency([])


def test_live_report_never_serializes_search_or_provider_payloads() -> None:
    report = c2_smoke_runner.build_live_report(
        system_version="a" * 40,
        observations=[observation()],
    )
    payload = json.dumps(report.model_dump(mode="json"), ensure_ascii=False)

    assert report.formal is False
    assert report.case_count == 1
    for forbidden in ("query", "title", "abstract", "candidate", "payload"):
        assert forbidden not in payload


def test_live_report_counts_each_hard_limit_violation_once() -> None:
    report = c2_smoke_runner.build_live_report(
        system_version="a" * 40,
        observations=[
            observation(case_id="slow", elapsed_ms=15_001),
            observation(case_id="expensive", api_calls=13),
            observation(case_id="many-rounds", rounds=3),
        ],
    )

    assert report.hard_limit_violations == 3
    assert report.total_api_calls == 19


def test_provider_statuses_keep_only_status_strings() -> None:
    statuses = c2_smoke_runner.provider_statuses_from_summary(
        {
            "openalex": {"status": "completed", "count": 4},
            "arxiv": {"status": "failed", "detail": "Provider call failed"},
            "malformed": {"count": 2},
        }
    )

    assert statuses == {"openalex": "completed", "arxiv": "failed"}


def test_smoke_service_writes_only_to_the_configured_temporary_data_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "smoke-data"

    service = c2_smoke_runner.build_default_service(Settings(data_dir=data_dir))

    assert (data_dir / "searches.sqlite3").is_file()
    assert not (tmp_path / "data" / "searches.sqlite3").exists()
    assert {source.name for source in service.sources} == {
        "crossref",
        "openalex",
        "semantic_scholar",
        "arxiv",
        "pubmed",
    }
    assert set(service.controller.providers) == {source.name for source in service.sources}


def test_live_cli_rejects_missing_live_before_building_default_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built_service = False
    ran_smoke = False

    def unexpected_build_default_service(*args: object, **kwargs: object) -> object:
        nonlocal built_service
        built_service = True
        raise AssertionError("service must not be built without --live")

    async def unexpected_run_live_smoke(*args: object, **kwargs: object) -> object:
        nonlocal ran_smoke
        ran_smoke = True
        raise AssertionError("live smoke must not run without --live")

    monkeypatch.setattr(c2_smoke_runner, "build_default_service", unexpected_build_default_service)
    monkeypatch.setattr(c2_smoke_runner, "run_live_smoke", unexpected_run_live_smoke)

    with pytest.raises(SystemExit):
        c2_smoke_runner.main(
            [
                "--cases",
                str(tmp_path / "cases.jsonl"),
                "--output",
                str(tmp_path / "report.json"),
                "--system-version",
                "a" * 40,
            ]
        )

    assert built_service is False
    assert ran_smoke is False


def test_live_cli_writes_aggregate_only_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases_path = tmp_path / "cases.jsonl"
    output_path = tmp_path / "report.json"
    cases_path.write_text('{"case_id":"one","query":"a public source-backed query"}\n')

    async def fake_run_live_smoke(
        cases: list[c2_smoke_runner.LiveSmokeCase],
        *,
        system_version: str,
    ) -> c2_smoke_runner.LiveSmokeReport:
        assert [case.case_id for case in cases] == ["one"]
        return c2_smoke_runner.build_live_report(
            system_version=system_version,
            observations=[observation(case_id="one")],
        )

    monkeypatch.setattr(c2_smoke_runner, "run_live_smoke", fake_run_live_smoke)

    c2_smoke_runner.main(
        [
            "--cases",
            str(cases_path),
            "--output",
            str(output_path),
            "--system-version",
            "a" * 40,
            "--live",
        ]
    )

    report = json.loads(output_path.read_text())
    assert report["observations"][0] == {
        "case_id": "one",
        "status": SearchStatus.COMPLETED.value,
        "elapsed_ms": 1_200,
        "api_calls": 3,
        "rounds": 1,
        "provider_statuses": {"openalex": "completed", "semantic_scholar": "failed"},
    }


def test_live_smoke_case_file_has_exactly_six_unique_schema_valid_cases() -> None:
    cases_path = Path("evaluation/c2_live_smoke_cases.jsonl")
    cases = c2_smoke_runner.load_live_cases(cases_path)

    assert [case.case_id for case in cases] == [
        "zh-transformer",
        "zh-bert",
        "en-graph-attention",
        "en-resnet",
        "mixed-gan",
        "mixed-adam",
    ]
    assert len({case.case_id for case in cases}) == 6
    assert all(case.query for case in cases)
