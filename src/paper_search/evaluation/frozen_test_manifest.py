"""Non-secret identity checks for the frozen P23 PaSa test harness."""

import hashlib
import importlib.util
import json
import platform
import subprocess
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from paper_search.config import Settings
from paper_search.evaluation.cases import EvaluationRole
from paper_search.evaluation.p15_compact import (
    P15_JUDGE_SCHEMA_VERSION,
    P15_RANKER_SCHEMA_VERSION,
    P15Configuration,
    judge_system_prompt,
    prompt_sha256,
    ranker_system_prompt,
)
from paper_search.evaluation.pasa_scorer import SCORER_VERSION

FROZEN_STRATEGY = "largest_gap_g10"
FROZEN_MODEL = "deepseek-v4-flash"
FROZEN_SCHEMA_VERSION = "pasa-p23-frozen-test-v1"
FROZEN_PLANNING_SHA = "1cbe838884c7c1390c9d484818d92539aab9d6c2"

P23_SOURCE_FILES = (
    "src/paper_search/literature/search_service.py",
    "src/paper_search/ranking/p15_final_ranker.py",
    "src/paper_search/planning/planner.py",
    "src/paper_search/agents/crawler.py",
    "src/paper_search/orchestration/search_controller.py",
    "src/paper_search/evaluation/pasa_scorer.py",
)

RUNTIME_PROTOCOL_FILES = (
    "src/paper_search/planning/provider.py",
    "src/paper_search/agents/crawler.py",
    "src/paper_search/agents/supervisor.py",
    "src/paper_search/citations/expander.py",
    "src/paper_search/evaluation/p15_compact.py",
    "src/paper_search/evaluation/frozen_pasa_test_runner.py",
)


class FrozenRuntimeIdentity(BaseModel):
    strategy: str = FROZEN_STRATEGY
    competition_mode: bool = True
    models: dict[str, str]
    thinking: Literal["disabled"] = "disabled"
    providers: tuple[str, ...]
    provider_urls: dict[str, str]
    selector_base_url: str | None = None
    source_snapshot_mode: Literal["off", "record", "replay"] = "off"
    local_bm25_enabled: bool = False
    full_text_index_enabled: bool = False
    case_concurrency: int = Field(default=1, ge=1, le=1)
    provider_fan_out: str = "serial_per_round"
    python_version: str = platform.python_version()
    pyproject_sha256: str = Field(default="0" * 64, pattern=r"^[0-9a-f]{64}$")
    uv_lock_sha256: str = Field(default="0" * 64, pattern=r"^[0-9a-f]{64}$")
    source_candidate_limit: int = Field(ge=1)
    serper_max_pages: int = Field(ge=1)
    timeout_seconds: dict[str, float]
    budget: dict[str, int]
    retry_policy: str
    p15r_configuration_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    prompt_schema_fingerprints: dict[str, str]
    source_sha256: dict[str, str]
    scorer_version: str


class FrozenDatasetIdentity(BaseModel):
    dataset_id: str = Field(min_length=1)
    role: EvaluationRole
    upstream_version: str = Field(min_length=1)
    local_path: str = Field(min_length=1)
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    available: bool
    expected_case_count: int = Field(default=0, ge=0)

    @field_validator("sha256")
    @classmethod
    def unavailable_sha_is_explicit(cls, value: str | None) -> str | None:
        return value


class FrozenPasaTestManifest(BaseModel):
    schema_version: Literal[FROZEN_SCHEMA_VERSION] = FROZEN_SCHEMA_VERSION
    planning_sha: str = Field(default=FROZEN_PLANNING_SHA, pattern=r"^[0-9a-f]{40}$")
    frozen_system_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    runtime: FrozenRuntimeIdentity
    auto: FrozenDatasetIdentity
    real: FrozenDatasetIdentity
    test_guided: bool = False
    runtime_code_git_sha: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    execution_git_sha: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    manifest_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


def collect_runtime_identity(
    settings: Settings,
    *,
    root: Path,
) -> FrozenRuntimeIdentity:
    p15_configuration = P15Configuration()
    models = {
        "selector": settings.selector_model or FROZEN_MODEL,
        "supervisor": settings.supervisor_model or FROZEN_MODEL,
        "crawler": settings.crawler_model or FROZEN_MODEL,
        "selector_review": settings.selector_review_model or FROZEN_MODEL,
        "ranker": p15_configuration.model,
    }
    source_sha256 = {
        relative: _sha256_file(root / relative)
        for relative in P23_SOURCE_FILES
    }
    source_sha256.update(
        {
            relative: _sha256_optional_file(root / relative)
            for relative in RUNTIME_PROTOCOL_FILES
        }
    )
    enabled_providers = ["crossref", "openalex", "semantic_scholar", "arxiv", "pubmed"]
    if settings.serper_api_key:
        enabled_providers.append("serper")
    return FrozenRuntimeIdentity(
        models=models,
        providers=tuple(enabled_providers),
        provider_urls={
            "crossref": settings.crossref_url,
            "openalex": settings.openalex_url,
            "semantic_scholar": settings.semantic_scholar_url,
            "arxiv": settings.arxiv_url,
            "pubmed_esearch": settings.pubmed_esearch_url,
            "pubmed_esummary": settings.pubmed_esummary_url,
            "serper": settings.serper_url,
        },
        selector_base_url=settings.selector_base_url,
        source_snapshot_mode=settings.source_snapshot_mode,
        local_bm25_enabled=settings.local_corpus_path is not None,
        full_text_index_enabled=False,
        case_concurrency=1,
        provider_fan_out="serial_per_round",
        python_version=platform.python_version(),
        pyproject_sha256=_sha256_optional_file(root / "pyproject.toml"),
        uv_lock_sha256=_sha256_optional_file(root / "uv.lock"),
        source_candidate_limit=settings.source_candidate_limit,
        serper_max_pages=settings.serper_max_pages,
        timeout_seconds={
            "connect": settings.connect_timeout_seconds,
            "read": settings.read_timeout_seconds,
            "selector": settings.selector_timeout_seconds,
            "strong_model": settings.strong_model_timeout_seconds,
            "p15r_request": p15_configuration.request_timeout_seconds,
            "p15r_case": p15_configuration.case_timeout_seconds,
        },
        budget={
            "competition_api_calls": 500,
            "competition_model_tokens": 40_000,
            "competition_elapsed_ms": 3_600_000,
            "p15r_ranker_input": p15_configuration.ranker_candidate_limit,
            "p15r_max_output_tokens": p15_configuration.ranker_max_output_tokens,
        },
        retry_policy="infrastructure-only-single-recovery",
        p15r_configuration_fingerprint=p15_configuration.fingerprint,
        prompt_schema_fingerprints={
            "p15r_ranker_prompt": prompt_sha256(ranker_system_prompt()),
            "p15r_judge_prompt": prompt_sha256(judge_system_prompt()),
            "p15r_ranker_schema": _sha256_text(P15_RANKER_SCHEMA_VERSION),
            "p15r_judge_schema": _sha256_text(P15_JUDGE_SCHEMA_VERSION),
            "query_augmenter_protocol": source_sha256[RUNTIME_PROTOCOL_FILES[0]],
            "evolver_protocol": source_sha256[RUNTIME_PROTOCOL_FILES[1]],
            "citation_protocol": source_sha256[RUNTIME_PROTOCOL_FILES[3]],
        },
        source_sha256=source_sha256,
        scorer_version=SCORER_VERSION,
    )


def validate_freeze_manifest(
    manifest: FrozenPasaTestManifest,
    settings: Settings,
    *,
    root: Path,
    dataset: FrozenDatasetIdentity | None = None,
) -> None:
    if manifest.runtime.strategy != FROZEN_STRATEGY:
        raise ValueError(f"freeze manifest strategy must be {FROZEN_STRATEGY}")
    if not manifest.runtime.competition_mode:
        raise ValueError("freeze manifest must enable competition_mode")
    if manifest.test_guided:
        raise ValueError("freeze manifest must keep test_guided=false")
    if manifest.runtime.local_bm25_enabled:
        raise ValueError("frozen runtime forbids local_bm25")
    if manifest.runtime.full_text_index_enabled:
        raise ValueError("frozen runtime forbids full-text indexes")
    if manifest.runtime.case_concurrency != 1:
        raise ValueError("frozen runtime requires case_concurrency=1")

    if manifest.manifest_sha256 is not None:
        actual_manifest_sha = manifest_sha256(manifest)
        if actual_manifest_sha != manifest.manifest_sha256:
            raise ValueError("freeze manifest self-hash mismatch")
    if manifest.auto.role is not EvaluationRole.FROZEN_PUBLIC_TEST:
        raise ValueError("AutoScholarQuery test role must be frozen_public_test")
    if manifest.real.role is not EvaluationRole.HISTORICALLY_EXPOSED_TEST:
        raise ValueError("RealScholarQuery test role must be historically_exposed_test")

    actual = collect_runtime_identity(settings, root=root)
    if actual != manifest.runtime:
        raise ValueError("freeze manifest runtime identity mismatch")
    repository_root = _repository_root()
    if repository_root is not None and root.resolve() == repository_root:
        validate_runtime_import_paths(root)
        validate_runtime_files_clean(root)

    if dataset is None:
        return
    if dataset.dataset_id == manifest.auto.dataset_id and not manifest.auto.available:
        raise ValueError("AutoScholarQuery test SHA is unavailable")
    expected = _manifest_dataset(manifest, dataset.dataset_id)
    if dataset.model_dump(mode="json") != expected.model_dump(mode="json"):
        raise ValueError("dataset identity does not match freeze manifest")
    if dataset.sha256 is None:
        raise ValueError(f"dataset SHA-256 is unavailable: {dataset.dataset_id}")
    path = root / dataset.local_path
    if not path.is_file():
        raise FileNotFoundError(path)
    actual_sha = _sha256_file(path)
    if actual_sha != dataset.sha256:
        raise ValueError(
            f"dataset SHA-256 mismatch for {dataset.dataset_id}: {actual_sha}"
        )


def identity_fingerprint(identity: FrozenRuntimeIdentity) -> str:
    return _sha256_json(identity.model_dump(mode="json"))


def manifest_sha256(manifest: FrozenPasaTestManifest) -> str:
    """Hash the manifest without its own hash field, avoiding self-reference."""

    payload = manifest.model_dump(mode="json")
    payload.pop("manifest_sha256", None)
    return _sha256_json(payload)


def validate_runtime_import_paths(root: Path) -> None:
    for module_name, relative in {
        "paper_search.literature.search_service": "src/paper_search/literature/search_service.py",
        "paper_search.ranking.p15_final_ranker": "src/paper_search/ranking/p15_final_ranker.py",
        "paper_search.evaluation.pasa_scorer": "src/paper_search/evaluation/pasa_scorer.py",
    }.items():
        spec = importlib.util.find_spec(module_name)
        if spec is None or spec.origin is None:
            raise ValueError(f"runtime module is not importable: {module_name}")
        if Path(spec.origin).resolve() != (root / relative).resolve():
            raise ValueError(f"runtime import path mismatch: {module_name}")


def validate_runtime_files_clean(root: Path) -> None:
    tracked = [
        *P23_SOURCE_FILES,
        *RUNTIME_PROTOCOL_FILES,
        "pyproject.toml",
        "uv.lock",
    ]
    for extra in ("src/paper_search/evaluation/frozen_test_manifest.py",):
        if (root / extra).is_file():
            tracked.append(extra)
    for diff_args in (("diff", "--quiet"), ("diff", "--cached", "--quiet")):
        result = subprocess.run(
            ["git", *diff_args, "--", *tracked],
            cwd=root,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if result.returncode != 0:
            raise ValueError("runtime files have uncommitted modifications")


def current_git_sha(root: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def validate_git_identity(
    manifest: FrozenPasaTestManifest,
    *,
    root: Path,
    execution_git_sha: str,
) -> None:
    actual = current_git_sha(root)
    expected_execution = manifest.execution_git_sha or manifest.frozen_system_sha
    if execution_git_sha != expected_execution:
        raise ValueError("execution git SHA does not match the frozen manifest")
    if not _git_is_ancestor(expected_execution, actual):
        raise ValueError("current Git HEAD is not a descendant of execution git SHA")
    if (
        manifest.runtime_code_git_sha is not None
        and not _git_is_ancestor(manifest.runtime_code_git_sha, actual)
    ):
        raise ValueError("runtime code git SHA is not an ancestor of current Git HEAD")


def _manifest_dataset(
    manifest: FrozenPasaTestManifest,
    dataset_id: str,
) -> FrozenDatasetIdentity:
    if dataset_id == manifest.auto.dataset_id:
        return manifest.auto
    if dataset_id == manifest.real.dataset_id:
        return manifest.real
    raise ValueError(f"dataset is not present in freeze manifest: {dataset_id}")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_optional_file(path: Path) -> str:
    return _sha256_file(path) if path.is_file() else _sha256_text(f"missing:{path.name}")


def _repository_root() -> Path | None:
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return None
    return Path(result.stdout.strip()).resolve()


def _git_is_ancestor(ancestor: str, descendant: str) -> bool:
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_json(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
