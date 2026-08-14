import argparse
import asyncio
import json
import math
import os
import re
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from paper_search.bootstrap import build_default_service
from paper_search.config import Settings
from paper_search.models import CreateSearch, SearchRead, SearchStatus

MAX_API_CALLS = 12
MAX_ROUNDS = 2
MAX_ELAPSED_MS = 15_000


class LiveSmokeCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    query: str = Field(min_length=1)


class LiveObservation(BaseModel):
    case_id: str
    status: SearchStatus
    elapsed_ms: int = Field(ge=0)
    api_calls: int = Field(ge=0)
    rounds: int = Field(ge=0)
    provider_statuses: dict[str, str]


class LatencySummary(BaseModel):
    p50_ms: int
    p95_ms: int
    max_ms: int


class LiveSmokeReport(BaseModel):
    formal: Literal[False] = False
    system_version: str = Field(pattern=r"^[0-9a-f]{40}$")
    case_count: int
    p50_ms: int
    p95_ms: int
    max_ms: int
    total_api_calls: int
    hard_limit_violations: int
    observations: tuple[LiveObservation, ...]


def summarize_latency(elapsed_ms: Sequence[int]) -> LatencySummary:
    if not elapsed_ms:
        raise ValueError("at least one observation is required")
    values = sorted(elapsed_ms)
    return LatencySummary(
        p50_ms=_nearest_rank(values, 0.50),
        p95_ms=_nearest_rank(values, 0.95),
        max_ms=values[-1],
    )


def _nearest_rank(values: Sequence[int], percentile: float) -> int:
    return values[max(0, math.ceil(percentile * len(values)) - 1)]


def provider_statuses_from_summary(summary: Mapping[str, object]) -> dict[str, str]:
    statuses: dict[str, str] = {}
    for provider, details in summary.items():
        if isinstance(details, Mapping) and isinstance(status := details.get("status"), str):
            statuses[provider] = status
    return statuses


def build_live_report(
    *, system_version: str, observations: Sequence[LiveObservation]
) -> LiveSmokeReport:
    if not observations:
        raise ValueError("at least one observation is required")
    latency = summarize_latency([observation.elapsed_ms for observation in observations])
    return LiveSmokeReport(
        system_version=system_version,
        case_count=len(observations),
        p50_ms=latency.p50_ms,
        p95_ms=latency.p95_ms,
        max_ms=latency.max_ms,
        total_api_calls=sum(observation.api_calls for observation in observations),
        hard_limit_violations=sum(
            observation.api_calls > MAX_API_CALLS
            or observation.rounds > MAX_ROUNDS
            or observation.elapsed_ms > MAX_ELAPSED_MS
            for observation in observations
        ),
        observations=tuple(observations),
    )


def load_live_cases(path: Path) -> list[LiveSmokeCase]:
    cases = [LiveSmokeCase.model_validate_json(line) for line in path.read_text().splitlines() if line]
    case_ids = [case.case_id for case in cases]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("live smoke case IDs must be unique")
    return cases


async def run_live_smoke(
    cases: list[LiveSmokeCase], *, system_version: str
) -> LiveSmokeReport:
    if not cases:
        raise ValueError("at least one observation is required")
    observations: list[LiveObservation] = []
    with tempfile.TemporaryDirectory(prefix="paper-search-c2-smoke-") as data_dir:
        service = build_default_service(Settings(data_dir=Path(data_dir)))
        for case in cases:
            started = time.monotonic()
            search: SearchRead = await service.search(CreateSearch(query=case.query))
            elapsed_ms = int((time.monotonic() - started) * 1000)
            trace = search.execution_trace or {}
            observations.append(
                LiveObservation(
                    case_id=case.case_id,
                    status=search.status,
                    elapsed_ms=elapsed_ms,
                    api_calls=trace.get("api_calls", 0),
                    rounds=len(trace.get("rounds", [])),
                    provider_statuses=provider_statuses_from_summary(search.provider_summary),
                )
            )
    return build_live_report(system_version=system_version, observations=observations)


def write_report(path: Path, report: LiveSmokeReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as temporary:
        temporary.write(content)
        temporary_path = Path(temporary.name)
    try:
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run a non-formal C2 live latency smoke")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--system-version", required=True)
    parser.add_argument("--live", action="store_true")
    arguments = parser.parse_args(argv)
    if not arguments.live:
        parser.error("C2 live smoke requires explicit --live")
    if not re.fullmatch(r"[0-9a-f]{40}", arguments.system_version):
        parser.error("--system-version must be a 40-character lowercase Git revision")
    report = asyncio.run(
        run_live_smoke(load_live_cases(arguments.cases), system_version=arguments.system_version)
    )
    write_report(arguments.output, report)


if __name__ == "__main__":
    main()
