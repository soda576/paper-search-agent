import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from paper_search.config import Settings
from paper_search.evaluation.cases import EvaluationRole
from paper_search.evaluation.frozen_test_manifest import (
    FrozenDatasetIdentity,
    FrozenPasaTestManifest,
    collect_runtime_identity,
    validate_freeze_manifest,
    validate_git_identity,
)

SOURCE_FILES = (
    "src/paper_search/literature/search_service.py",
    "src/paper_search/ranking/p15_final_ranker.py",
    "src/paper_search/planning/planner.py",
    "src/paper_search/agents/crawler.py",
    "src/paper_search/orchestration/search_controller.py",
    "src/paper_search/evaluation/pasa_scorer.py",
)


def _source_root(tmp_path: Path) -> Path:
    for relative in SOURCE_FILES:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative, encoding="utf-8")
    return tmp_path


def _settings(model: str = "deepseek-v4-flash") -> Settings:
    return Settings(
        selector_model=model,
        supervisor_model=model,
        crawler_model=model,
        selector_review_model=model,
    )


def _manifest(tmp_path: Path, *, model: str = "deepseek-v4-flash") -> FrozenPasaTestManifest:
    identity = collect_runtime_identity(_settings(model), root=_source_root(tmp_path))
    return FrozenPasaTestManifest(
        frozen_system_sha="1cbe838884c7c1390c9d484818d92539aab9d6c2",
        runtime=identity,
        auto=FrozenDatasetIdentity(
            dataset_id="pasa-auto-scholar-query-test",
            role=EvaluationRole.FROZEN_PUBLIC_TEST,
            upstream_version="pinned-revision",
            local_path="data/evaluation-external/pasa/AutoScholarQuery/test.jsonl",
            sha256=None,
            available=False,
        ),
        real=FrozenDatasetIdentity(
            dataset_id="pasa-real-scholar-query-test",
            role=EvaluationRole.HISTORICALLY_EXPOSED_TEST,
            upstream_version="pinned-revision",
            local_path="data/evaluation-external/pasa/RealScholarQuery/test.jsonl",
            sha256="b3b570411ce2399ce4ea145ba9b2d3d0048b248030edeeb44ba95a7e9dc575c2",
            available=True,
        ),
    )


def test_manifest_contains_no_secret_fields(tmp_path: Path) -> None:
    payload = _manifest(tmp_path).model_dump(mode="json")
    encoded = json.dumps(payload, sort_keys=True)

    assert "api_key" not in encoded.lower()
    assert payload["runtime"]["selector_base_url"] is None


def test_runtime_identity_changes_when_model_changes(tmp_path: Path) -> None:
    first = collect_runtime_identity(_settings(), root=_source_root(tmp_path))
    second = collect_runtime_identity(
        _settings("different-frozen-model"),
        root=_source_root(tmp_path),
    )

    assert first != second
    assert first.models["selector"] != second.models["selector"]


def test_runtime_identity_hashes_p23_source_files(tmp_path: Path) -> None:
    root = _source_root(tmp_path)
    identity = collect_runtime_identity(_settings(), root=root)
    source = root / SOURCE_FILES[0]

    assert identity.source_sha256[SOURCE_FILES[0]] == hashlib.sha256(source.read_bytes()).hexdigest()


def test_manifest_rejects_strategy_other_than_largest_gap_g10(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    invalid = manifest.model_copy(
        update={"runtime": manifest.runtime.model_copy(update={"strategy": "other"})}
    )

    with pytest.raises(ValueError, match="largest_gap_g10"):
        validate_freeze_manifest(invalid, _settings(), root=_source_root(tmp_path))


def test_manifest_rejects_test_guided_true(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path).model_copy(update={"test_guided": True})

    with pytest.raises(ValueError, match="test_guided"):
        validate_freeze_manifest(manifest, _settings(), root=_source_root(tmp_path))


def test_auto_dataset_cannot_run_while_sha_is_unavailable(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    dataset = manifest.auto.model_copy(update={"available": True})

    with pytest.raises(ValueError, match="AutoScholarQuery test SHA"):
        validate_freeze_manifest(
            manifest,
            _settings(),
            root=_source_root(tmp_path),
            dataset=dataset,
        )


def test_dataset_sha_mismatch_fails_before_executor(tmp_path: Path) -> None:
    root = _source_root(tmp_path)
    dataset_path = root / "dataset.jsonl"
    dataset_path.write_text("fixture", encoding="utf-8")
    manifest = _manifest(root)
    dataset = manifest.real.model_copy(
        update={
            "local_path": "dataset.jsonl",
            "sha256": "0" * 64,
        }
    )

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_freeze_manifest(
            manifest.model_copy(update={"real": dataset}),
            _settings(),
            root=root,
            dataset=dataset,
        )


def test_repository_root_is_optional_outside_git(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import paper_search.evaluation.frozen_test_manifest as manifest_module

    monkeypatch.setattr(
        manifest_module.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args,
            returncode=128,
            stdout="",
            stderr="not a git repository",
        ),
    )

    assert manifest_module._repository_root() is None


def test_git_identity_allows_manifest_commit_descendant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import paper_search.evaluation.frozen_test_manifest as manifest_module

    runtime_sha = "a" * 40
    current_sha = "b" * 40
    monkeypatch.setattr(manifest_module, "current_git_sha", lambda root: current_sha)
    monkeypatch.setattr(
        manifest_module,
        "_git_is_ancestor",
        lambda ancestor, descendant: ancestor == runtime_sha and descendant == current_sha,
    )
    manifest = _manifest(tmp_path).model_copy(
        update={
            "frozen_system_sha": runtime_sha,
            "runtime_code_git_sha": runtime_sha,
            "execution_git_sha": runtime_sha,
        }
    )

    validate_git_identity(
        manifest,
        root=tmp_path,
        execution_git_sha=runtime_sha,
    )
