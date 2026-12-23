# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mutation and local-Git integration tests for the offline MUSA evidence gate."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "check_musa_gpu_evidence", Path(__file__).parents[1] / "check_musa_gpu_evidence.py"
)
assert _SPEC and _SPEC.loader
_CHECKER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_CHECKER)
EvidenceError = _CHECKER.EvidenceError
GitEvidence = _CHECKER.GitEvidence
check_manifest = _CHECKER.check_manifest


ROOT = Path(__file__).parents[2]
CANONICAL = ROOT / "docs/evidence/musa-gpu-compute-health"
FIXTURE = Path(__file__).parent / "fixtures/musa_gpu_evidence_refresh/manifest.json"
CHECKER = ROOT / "scripts/check_musa_gpu_evidence.py"
Mutation = Callable[[dict[str, Any]], None]


def _git(repo: Path, *args: str, input_text: str | None = None) -> str:
    """Run a successful local Git command in a temporary repository."""
    result = subprocess.run(
        ("git", *args),
        cwd=repo,
        input=input_text,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    """Write deterministic fixture JSON."""
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _repository_fixture(tmp_path: Path) -> tuple[Path, str, str]:
    """Initialize real baseline and descendant commits containing the evidence bundle."""
    repo = tmp_path / "git-evidence"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "refresh")
    _git(repo, "config", "user.name", "MUSA evidence test")
    _git(repo, "config", "user.email", "musa-evidence@example.invalid")

    canonical_manifest = json.loads((CANONICAL / "manifest.json").read_text(encoding="utf-8"))
    for relative in (
        canonical_manifest["source"]["workload"]["path"],
        canonical_manifest["source"]["launcher"]["path"],
        *(item["path"] for item in canonical_manifest["source"]["dependencies"]),
    ):
        destination = repo / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination)
    destination_bundle = repo / "docs/evidence/musa-gpu-compute-health"
    destination_bundle.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(CANONICAL / "raw", destination_bundle / "raw")
    shutil.copyfile(CANONICAL / "manifest.json", destination_bundle / "manifest.json")
    refresh_destination = repo / "scripts/tests/fixtures/musa_gpu_evidence_refresh/manifest.json"
    refresh_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FIXTURE, refresh_destination)
    checker_destination = repo / "scripts/check_musa_gpu_evidence.py"
    checker_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(CHECKER, checker_destination)
    (repo / "maintenance-note.txt").write_text("baseline\n", encoding="utf-8")

    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "accepted evidence baseline")
    baseline = _git(repo, "rev-parse", "HEAD")

    refresh_manifest_path = repo / "scripts/tests/fixtures/musa_gpu_evidence_refresh/manifest.json"
    refresh_manifest = json.loads(refresh_manifest_path.read_text(encoding="utf-8"))
    refresh_manifest["lineage"]["parent_base"] = baseline
    _write_json(refresh_manifest_path, refresh_manifest)
    _git(repo, "add", str(refresh_manifest_path.relative_to(repo)))
    _git(repo, "commit", "-q", "-m", "refresh evidence handoff")
    current_tip = _git(repo, "rev-parse", "refs/heads/refresh")
    return repo, baseline, current_tip


def _refresh_manifest(repo: Path) -> Path:
    """Return the refresh overlay path in a temporary repository."""
    return repo / "scripts/tests/fixtures/musa_gpu_evidence_refresh/manifest.json"


def _canonical_manifest(repo: Path) -> Path:
    """Return the canonical manifest path in a temporary repository."""
    return repo / "docs/evidence/musa-gpu-compute-health/manifest.json"


def _amend_tip(repo: Path) -> None:
    """Commit a mutation while retaining the baseline as the direct parent."""
    _git(repo, "add", "--all")
    _git(repo, "commit", "--amend", "--no-edit", "-q")


def _check(repo: Path, baseline: str, current_tip_ref: str = "refs/heads/refresh") -> GitEvidence:
    """Run the checker against the real temporary-repository lineage."""
    return check_manifest(
        _refresh_manifest(repo),
        repo,
        baseline_ref=baseline,
        current_tip_ref=current_tip_ref,
    )


def _mutate_canonical(repo: Path, mutation: Mutation) -> None:
    """Apply a semantic mutation to the inherited canonical manifest."""
    path = _canonical_manifest(repo)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    mutation(manifest)
    _write_json(path, manifest)


def _mutate_artifact_hash(repo: Path, artifact_id: str) -> None:
    """Refresh one manifest hash after intentionally changing its raw artifact."""
    manifest_path = _canonical_manifest(repo)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    item = next(item for item in manifest["artifacts"] if item["id"] == artifact_id)
    artifact = repo / item["path"]
    item["sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    _write_json(manifest_path, manifest)


def test_canonical_evidence_passes_in_a_real_git_repository(tmp_path: Path) -> None:
    """The canonical evidence remains valid when authenticated by Git."""
    repo, baseline, _ = _repository_fixture(tmp_path)
    evidence = check_manifest(
        _canonical_manifest(repo),
        repo,
        baseline_ref=baseline,
        current_tip_ref="refs/heads/refresh",
    )
    assert evidence.baseline == baseline
    assert evidence.current_tip == _git(repo, "rev-parse", "HEAD")


def test_distinct_local_descendant_refresh_fixture_passes(tmp_path: Path) -> None:
    """A real baseline plus one committed descendant passes the positive gate."""
    repo, baseline, current_tip = _repository_fixture(tmp_path)
    evidence = _check(repo, baseline)
    assert current_tip != baseline
    assert _git(repo, "rev-parse", "HEAD^") == baseline
    assert current_tip == evidence.current_tip
    assert evidence.merge_base == baseline
    assert evidence.files["scripts/check_musa_gpu_evidence.py"].blob
    assert all(
        path.startswith("docs/evidence/musa-gpu-compute-health/raw/")
        for path in evidence.files
        if "/raw/" in path
    )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda m: m.update(lineage={**m["lineage"], "accepted_core_base": "0" * 40}), "accepted core base drifted"),
        (lambda m: m["source"]["workload"].update(sha256="0" * 64), "source.workload.sha256 drifted"),
        (lambda m: m["runtime"]["mcc"].update(sha256="0" * 64), "MCC identity drifted"),
        (lambda m: m["routes"].pop(), "route set/order drifted"),
        (
            lambda m: m["launcher_matrix"]["cases"].__setitem__(
                0, {**m["launcher_matrix"]["cases"][0], "observed": "FAIL_CLOSED"}
            ),
            "matrix case is not accepted",
        ),
        (lambda m: m.update(checks={**m["checks"], "elements": 1023}), "oracle denominator drifted"),
        (
            lambda m: m["checks"]["input"].update(returned_allocation=False),
            "input identity/immutability evidence drifted",
        ),
        (lambda m: m["checks"]["guards"].pop(), "four guard regions are not declared"),
        (lambda m: m["checks"]["controls"].update(noop="PASS"), "negative controls drifted"),
        (
            lambda m: m["commands"].__setitem__(0, "MTHREADS_VISIBLE_DEVICES=0 bash gpu_node_test.sh"),
            "physical selector in reusable command",
        ),
    ],
)
def test_manifest_mutations_fail_closed(tmp_path: Path, mutation: Mutation, message: str) -> None:
    """Committed semantic mutations fail with a focused diagnostic."""
    repo, baseline, _ = _repository_fixture(tmp_path)
    _mutate_canonical(repo, mutation)
    _amend_tip(repo)
    with pytest.raises(EvidenceError, match=message):
        _check(repo, baseline)


def test_fabricated_refresh_commit_identity_fails_closed(tmp_path: Path) -> None:
    """The old fabricated textual refresh identity is rejected even in a clean commit."""
    repo, baseline, _ = _repository_fixture(tmp_path)
    path = _refresh_manifest(repo)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["lineage"]["evidence_commit"] = "a" * 40
    _write_json(path, manifest)
    _amend_tip(repo)
    with pytest.raises(EvidenceError, match="accepted evidence commit drifted"):
        _check(repo, baseline)


def test_incomplete_raw_output_fails_closed(tmp_path: Path) -> None:
    """An apparently refreshed hash cannot hide a missing safety marker."""
    repo, baseline, _ = _repository_fixture(tmp_path)
    artifact = repo / "docs/evidence/musa-gpu-compute-health/raw/clean-run.txt"
    artifact_text = artifact.read_text(encoding="utf-8")
    artifact.write_text(
        artifact_text.replace("GPU_GUARD label=output_back elements=16 value=202.50000000 status=ok\n", ""),
        encoding="utf-8",
    )
    _mutate_artifact_hash(repo, "clean-run")
    _amend_tip(repo)
    with pytest.raises(EvidenceError, match="clean raw output is incomplete"):
        _check(repo, baseline)


def test_stale_raw_hash_fails_closed(tmp_path: Path) -> None:
    """A committed raw mutation with its old manifest hash is rejected."""
    repo, baseline, _ = _repository_fixture(tmp_path)
    artifact = repo / "docs/evidence/musa-gpu-compute-health/raw/clean-run.txt"
    artifact.write_text(artifact.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    _amend_tip(repo)
    with pytest.raises(EvidenceError, match="hash mismatch"):
        _check(repo, baseline)


def test_unstaged_artifact_delta_fails_closed(tmp_path: Path) -> None:
    """An unstaged raw evidence edit has a dedicated cleanliness diagnostic."""
    repo, baseline, _ = _repository_fixture(tmp_path)
    artifact = repo / "docs/evidence/musa-gpu-compute-health/raw/clean-run.txt"
    artifact.write_text(artifact.read_text(encoding="utf-8") + "unstaged\n", encoding="utf-8")
    with pytest.raises(EvidenceError, match="unstaged evidence delta"):
        _check(repo, baseline)


def test_staged_artifact_delta_fails_closed(tmp_path: Path) -> None:
    """A staged-only raw evidence edit has a dedicated cleanliness diagnostic."""
    repo, baseline, _ = _repository_fixture(tmp_path)
    artifact = repo / "docs/evidence/musa-gpu-compute-health/raw/clean-run.txt"
    artifact.write_text(artifact.read_text(encoding="utf-8") + "staged\n", encoding="utf-8")
    _git(repo, "add", str(artifact.relative_to(repo)))
    with pytest.raises(EvidenceError, match="staged evidence delta"):
        _check(repo, baseline)


def test_staged_only_new_artifact_fails_closed(tmp_path: Path) -> None:
    """A manifest that names an index-only artifact cannot pass as current-tip evidence."""
    repo, baseline, _ = _repository_fixture(tmp_path)
    artifact_relative = "docs/evidence/musa-gpu-compute-health/raw/staged-only.txt"

    def redirect_artifact(manifest: dict[str, Any]) -> None:
        """Redirect one declared artifact to a staged-only path."""
        item = next(item for item in manifest["artifacts"] if item["id"] == "clean-run")
        item["path"] = artifact_relative

    _mutate_canonical(repo, redirect_artifact)
    _amend_tip(repo)
    staged = repo / artifact_relative
    staged.write_text("staged-only\n", encoding="utf-8")
    _git(repo, "add", artifact_relative)
    with pytest.raises(EvidenceError, match="not tracked in current tip"):
        _check(repo, baseline)


def test_dirty_unrelated_tree_fails_closed(tmp_path: Path) -> None:
    """A dirty unrelated file still invalidates the sealed handoff."""
    repo, baseline, _ = _repository_fixture(tmp_path)
    (repo / "maintenance-note.txt").write_text("dirty\n", encoding="utf-8")
    with pytest.raises(EvidenceError, match="working tree is not clean"):
        _check(repo, baseline)


def test_fake_or_missing_refs_fail_closed(tmp_path: Path) -> None:
    """Fake object IDs and missing refs are never accepted as Git lineage."""
    repo, baseline, _ = _repository_fixture(tmp_path)
    with pytest.raises(EvidenceError, match="frozen baseline ref does not resolve"):
        _check(repo, "f" * 40)
    with pytest.raises(EvidenceError, match="current-tip ref does not resolve"):
        _check(repo, baseline, current_tip_ref="refs/heads/no-such-refresh")


def test_unrelated_lineage_fails_closed(tmp_path: Path) -> None:
    """An unrelated commit object cannot masquerade as the frozen baseline."""
    repo, _, _ = _repository_fixture(tmp_path)
    tree = _git(repo, "write-tree")
    unrelated = _git(repo, "commit-tree", tree, "-m", "unrelated baseline")
    with pytest.raises(EvidenceError, match="unrelated"):
        _check(repo, unrelated)


def test_tip_behind_baseline_fails_closed(tmp_path: Path) -> None:
    """A baseline descendant proves that the supplied current tip is behind."""
    repo, _, current_tip = _repository_fixture(tmp_path)
    tree = _git(repo, "rev-parse", "HEAD^{tree}")
    future = _git(repo, "commit-tree", tree, "-p", current_tip, "-m", "future baseline")
    with pytest.raises(EvidenceError, match="behind frozen baseline"):
        _check(repo, future)


def test_wrong_parent_fails_closed(tmp_path: Path) -> None:
    """A grandchild result is rejected even when it remains clean and related."""
    repo, baseline, _ = _repository_fixture(tmp_path)
    (repo / "maintenance-note.txt").write_text("grandchild\n", encoding="utf-8")
    _git(repo, "add", "maintenance-note.txt")
    _git(repo, "commit", "-q", "-m", "wrong parent")
    with pytest.raises(EvidenceError, match="wrong parent"):
        _check(repo, baseline)
