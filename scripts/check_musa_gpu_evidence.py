#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fail-closed offline checker for the bounded MUSA GPU-health evidence.

The checker intentionally uses only the standard library.  It checks the
recorded evidence and the source files named by the manifest; it never invokes
MCC, Slurm, a GPU runtime, or a network service.  A refresh therefore cannot
silently turn an observation into a broader support claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

EXPECTED_ACCEPTED_CORE_BASE = "558003f1fd7db2ce5810b26c0a4c670786379b80"
CHECKER_PATH = "scripts/check_musa_gpu_evidence.py"
EXPECTED_ROUTES = ("storage-only", "cuda-unset-mapping", "musa-dynamic")
EXPECTED_MATRIX = (
    "storage-only-no-mapping",
    "storage-only-inherited-token",
    "cuda-unset-nvcc",
    "musa-inherited-mcc",
    "musa-inherited-mcc-nvcc-present",
    "musa-missing-mapping",
    "musa-all-mapping",
    "musa-multiple-mapping",
    "compute-no-compiler",
)
EXPECTED_MATRIX_FIELDS = (
    ("storage-only", "false", "unset", "none", "PASS", 0),
    ("storage-only", "false", "inherited opaque token (ignored)", "none", "PASS", 0),
    ("cuda-unset-mapping", "true", "unset", "nvcc", "PASS", 0),
    ("musa-dynamic", "true", "one inherited opaque value", "mcc", "PASS", 0),
    ("musa-dynamic", "true", "one inherited opaque value", "mcc (NVCC also present)", "PASS", 0),
    ("musa-dynamic", "true", "unset", "mcc", "FAIL_CLOSED", 1),
    ("musa-dynamic", "true", "all", "mcc", "FAIL_CLOSED", 1),
    ("musa-dynamic", "true", "opaque-token-1,opaque-token-2", "mcc", "FAIL_CLOSED", 1),
    ("none", "true", "unset", "none", "FAIL_CLOSED", 1),
)
EXPECTED_SOURCE = {
    "workload": (
        "isvtest/src/isvtest/workloads/manifests/slurm/gpu_compute_test.cu",
        "a1a53ebacf8b98380e4af6d48a90df5a3a55b3822b74030afdd16f1da825d6c5",
    ),
    "launcher": (
        "isvtest/src/isvtest/workloads/manifests/slurm/gpu_node_test.sh",
        "0b5b0f8d59b0ef95826dc22f703739cab4ccb3dcaf5bcf42b5dec6908ef086f8",
    ),
}
EXPECTED_DEPENDENCIES = {
    "uv.lock": "1278733ee842665b2efab5ec5b0be5d02818ae02fd64b5cdd361a10ce9e28dce",
    "pyproject.toml": "98214df14489d96261713927c1e691179e0ac379a09f8e89432097633ddf2973",
    "isvtest/pyproject.toml": "999d463dcdb4cc5e6884ca46e0cbbb944975690e1a6f8fd78315feeed4446576",
}
EXPECTED_ARTIFACT_PATHS = {
    "resource-identity": "docs/evidence/musa-gpu-compute-health/raw/resource-identity.txt",
    "tool-identity": "docs/evidence/musa-gpu-compute-health/raw/tool-identity.txt",
    "build-command": "docs/evidence/musa-gpu-compute-health/raw/build-command.txt",
    "clean-run": "docs/evidence/musa-gpu-compute-health/raw/clean-run.txt",
    "launcher-musa-run": "docs/evidence/musa-gpu-compute-health/raw/launcher-musa-run.txt",
    "storage-only-run": "docs/evidence/musa-gpu-compute-health/raw/storage-only-run.txt",
    "mismatch-run": "docs/evidence/musa-gpu-compute-health/raw/mismatch-run.txt",
    "noop-run": "docs/evidence/musa-gpu-compute-health/raw/noop-run.txt",
    "unset-run": "docs/evidence/musa-gpu-compute-health/raw/unset-run.txt",
    "all-run": "docs/evidence/musa-gpu-compute-health/raw/all-run.txt",
    "multiple-run": "docs/evidence/musa-gpu-compute-health/raw/multiple-run.txt",
    "launcher-matrix": "docs/evidence/musa-gpu-compute-health/raw/launcher-matrix.jsonl",
}
HEX40 = re.compile(r"^[0-9a-f]{40}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
PHYSICAL_SELECTOR = re.compile(
    r"(?:^|\s)(?:export\s+)?(?:MTHREADS_VISIBLE_DEVICES|CUDA_VISIBLE_DEVICES|"
    r"HIP_VISIBLE_DEVICES)\s*=|/dev/mtgpu(?:[./]|\b)|(?:^|\s)--(?:device|gpu(?:-id)?)[= ]",
    re.IGNORECASE,
)
SKIP_OR_FALLBACK = re.compile(r"\b(?:skip|skipped|fallback|cpu fallback)\b", re.IGNORECASE)


class EvidenceError(ValueError):
    """A required evidence invariant was not established."""


class FileIdentity:
    """Recomputed identity of one sealed file in the current-tip tree."""

    def __init__(self, blob: str, sha256: str) -> None:
        """Store the Git blob and content SHA-256 identities."""
        self.blob = blob
        self.sha256 = sha256


class GitEvidence:
    """Resolved Git lineage and final-tree identities for a passing handoff."""

    def __init__(self, baseline: str, current_tip: str, merge_base: str, files: dict[str, FileIdentity]) -> None:
        """Store resolved lineage and all sealed file identities."""
        self.baseline = baseline
        self.current_tip = current_tip
        self.merge_base = merge_base
        self.files = files


def _fail(message: str) -> None:
    raise EvidenceError(message)


def _require(condition: bool, message: str) -> None:
    if not condition:
        _fail(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        _fail(f"cannot read JSON {path}: {exc}")
    _require(isinstance(value, dict), f"manifest {path} must contain an object")
    return value


def _load_manifest(path: Path, manifest_paths: list[Path] | None = None) -> dict[str, Any]:
    """Load a manifest, allowing a fixture to inherit the canonical record."""
    path = path.resolve()
    if manifest_paths is not None:
        _require(path not in manifest_paths, f"manifest inheritance cycle: {path}")
        manifest_paths.append(path)
    value = _load_json(path)
    extends = value.pop("extends", None)
    if extends is None:
        return value
    _require(isinstance(extends, str), "manifest extends must be a relative path")
    parent = _load_manifest(path.parent / extends, manifest_paths)
    parent_lineage = parent.get("lineage")
    child_lineage = value.get("lineage")
    parent.update(value)
    if isinstance(parent_lineage, dict) and isinstance(child_lineage, dict):
        lineage = dict(parent_lineage)
        lineage.update(child_lineage)
        parent["lineage"] = lineage
    return parent


def _repository_root(manifest_path: Path) -> Path:
    """Find the workspace root without relying on a fixed fixture depth."""
    for candidate in (manifest_path.parent, *manifest_path.parents):
        if (candidate / "isvtest/src/isvtest/workloads/manifests/slurm/gpu_compute_test.cu").is_file():
            return candidate
    # Canonical layout fallback; a missing source will produce a useful error.
    return manifest_path.parents[3]


def _git(
    root: Path,
    *args: str,
    input_bytes: bytes | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Run one local Git command without consulting the network."""
    try:
        return subprocess.run(
            ("git", *args),
            cwd=root,
            input=input_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except FileNotFoundError:
        _fail("git executable is required for evidence authentication")


def _git_text(result: subprocess.CompletedProcess[bytes]) -> str:
    """Decode stripped Git output for an identity or diagnostic."""
    return result.stdout.decode("utf-8", errors="replace").strip()


def _resolve_commit(root: Path, ref: str, label: str) -> str:
    """Resolve an explicitly supplied ref to an existing commit object."""
    _require(isinstance(ref, str) and ref, f"{label} ref is required")
    result = _git(root, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")
    _require(result.returncode == 0, f"{label} ref does not resolve to a commit: {ref}")
    commit = _git_text(result)
    _require(bool(HEX40.fullmatch(commit)), f"{label} resolved to an invalid commit identity: {commit}")
    return commit


def _is_ancestor(root: Path, ancestor: str, descendant: str) -> bool:
    """Return whether Git proves that one commit is an ancestor of another."""
    result = _git(root, "merge-base", "--is-ancestor", ancestor, descendant)
    _require(result.returncode in (0, 1), "git could not prove commit ancestry")
    return result.returncode == 0


def _check_git_lineage(
    root: Path,
    lineage: dict[str, Any],
    *,
    baseline_ref: str,
    current_tip_ref: str,
) -> tuple[str, str, str]:
    """Prove the frozen baseline and clean documentation result lineage."""
    worktree = _git(root, "rev-parse", "--is-inside-work-tree")
    _require(worktree.returncode == 0 and _git_text(worktree) == "true", f"not a Git worktree: {root}")

    baseline = _resolve_commit(root, baseline_ref, "frozen baseline")
    current_tip = _resolve_commit(root, current_tip_ref, "current-tip")
    head = _resolve_commit(root, "HEAD", "checked-out HEAD")
    _require(
        current_tip == head,
        f"current-tip drift: {current_tip_ref} resolves to {current_tip}, checked-out HEAD is {head}",
    )

    merge = _git(root, "merge-base", baseline, current_tip)
    if merge.returncode != 0:
        if _is_ancestor(root, current_tip, baseline):
            _fail(f"current tip is behind frozen baseline: {current_tip} < {baseline}")
        _fail(f"frozen baseline and current tip are unrelated: {baseline} !~ {current_tip}")
    merge_base = _git_text(merge)
    if merge_base != baseline:
        if _is_ancestor(root, current_tip, baseline):
            _fail(f"current tip is behind frozen baseline: {current_tip} < {baseline}")
        _fail(f"merge-base drift: expected {baseline}, resolved {merge_base}")
    _require(
        _is_ancestor(root, baseline, current_tip),
        f"frozen baseline is not an ancestor of current tip: {baseline} !< {current_tip}",
    )

    parents = _git(root, "rev-list", "--parents", "-n", "1", current_tip)
    _require(parents.returncode == 0, f"cannot resolve current-tip parents: {current_tip}")
    parent_fields = _git_text(parents).split()
    _require(
        len(parent_fields) == 2 and parent_fields[1] == baseline,
        f"wrong parent: current tip must be one non-merge direct child of {baseline}",
    )

    if lineage.get("kind") == "local-descendant-refresh":
        frozen_parent = lineage.get("parent_base")
        _require(
            isinstance(frozen_parent, str) and HEX40.fullmatch(frozen_parent),
            "refresh manifest must freeze a full parent commit",
        )
        _require(
            frozen_parent == baseline,
            f"refresh parent drift: manifest freezes {frozen_parent}, Git resolved {baseline}",
        )
    return baseline, current_tip, merge_base


def _relative_path(root: Path, path: Path) -> str:
    """Return a repository-relative POSIX path or fail on an escape."""
    try:
        relative = path.resolve().relative_to(root)
    except ValueError:
        _fail(f"sealed evidence path escapes repository: {path}")
    _require(relative.parts and ".git" not in relative.parts, f"invalid sealed evidence path: {path}")
    return relative.as_posix()


def _path_delta(root: Path, current_tip: str, relative: str) -> None:
    """Reject staged or unstaged changes to one sealed evidence path."""
    unstaged = _git(root, "diff", "--quiet", "--", relative)
    _require(unstaged.returncode in (0, 1), f"cannot inspect unstaged evidence delta: {relative}")
    _require(unstaged.returncode == 0, f"unstaged evidence delta: {relative}")
    staged = _git(root, "diff", "--cached", "--quiet", current_tip, "--", relative)
    _require(staged.returncode in (0, 1), f"cannot inspect staged evidence delta: {relative}")
    _require(staged.returncode == 0, f"staged evidence delta: {relative}")


def _authenticate_git_files(root: Path, current_tip: str, paths: list[Path]) -> dict[str, FileIdentity]:
    """Authenticate sealed files against blobs committed in the current tip."""
    identities: dict[str, FileIdentity] = {}
    for path in paths:
        relative = _relative_path(root, path)
        if relative in identities:
            continue
        _require(path.is_file(), f"sealed evidence file is missing: {relative}")
        blob_result = _git(root, "rev-parse", "--verify", "--end-of-options", f"{current_tip}:{relative}")
        _require(
            blob_result.returncode == 0,
            f"sealed evidence file is not tracked in current tip: {relative}",
        )
        blob = _git_text(blob_result)
        object_type = _git(root, "cat-file", "-t", blob)
        _require(
            object_type.returncode == 0 and _git_text(object_type) == "blob",
            f"current-tip evidence object is not a blob: {relative}",
        )
        _path_delta(root, current_tip, relative)

        committed = _git(root, "cat-file", "blob", blob)
        _require(committed.returncode == 0, f"cannot read current-tip evidence blob: {relative}")
        recomputed = _git(root, "hash-object", "--stdin", input_bytes=committed.stdout)
        _require(
            recomputed.returncode == 0 and _git_text(recomputed) == blob,
            f"current-tip blob identity mismatch: {relative}",
        )
        _require(path.read_bytes() == committed.stdout, f"working-tree bytes differ from current-tip blob: {relative}")
        identities[relative] = FileIdentity(blob=blob, sha256=hashlib.sha256(committed.stdout).hexdigest())

    status = _git(root, "status", "--porcelain=v1", "--untracked-files=all")
    _require(status.returncode == 0, "cannot inspect repository cleanliness")
    if status.stdout:
        first = status.stdout.decode("utf-8", errors="replace").splitlines()[0]
        _fail(f"working tree is not clean: {first}")
    return identities


def _sealed_paths(root: Path, manifest: dict[str, Any], manifest_paths: list[Path]) -> list[Path]:
    """Collect all manifest-referenced files and checker code sealed by Git."""
    paths = list(manifest_paths)
    source = manifest.get("source")
    if isinstance(source, dict):
        for item in (source.get("workload"), source.get("launcher")):
            if isinstance(item, dict) and isinstance(item.get("path"), str):
                paths.append(root / item["path"])
        dependencies = source.get("dependencies")
        if isinstance(dependencies, list):
            for item in dependencies:
                if isinstance(item, dict) and isinstance(item.get("path"), str):
                    paths.append(root / item["path"])
    for item in manifest.get("artifacts", []):
        if isinstance(item, dict) and isinstance(item.get("path"), str):
            paths.append(root / item["path"])
    paths.append(root / CHECKER_PATH)
    return paths


def _artifact(root: Path, manifest: dict[str, Any], name: str) -> tuple[Path, str]:
    for item in manifest.get("artifacts", []):
        if isinstance(item, dict) and item.get("id") == name:
            relative = item.get("path")
            expected = item.get("sha256")
            _require(relative == EXPECTED_ARTIFACT_PATHS.get(name), f"artifact {name} path drifted")
            _require(isinstance(relative, str), f"artifact {name} has no path")
            _require(isinstance(expected, str) and SHA256.fullmatch(expected), f"artifact {name} has invalid hash")
            path = root / relative
            _require(path.is_file(), f"artifact {name} is missing: {relative}")
            actual = _sha256(path)
            _require(actual == expected, f"artifact {name} hash mismatch: {actual} != {expected}")
            return path, path.read_text(encoding="utf-8")
    _fail(f"artifact {name} is not declared")


def _check_source(root: Path, manifest: dict[str, Any]) -> None:
    source = manifest.get("source")
    _require(isinstance(source, dict), "source section is required")
    contents: dict[str, str] = {}
    for key in ("workload", "launcher"):
        item = source.get(key)
        _require(isinstance(item, dict), f"source.{key} is required")
        relative, expected = item.get("path"), item.get("sha256")
        expected_path, expected_source_hash = EXPECTED_SOURCE[key]
        _require(relative == expected_path, f"source.{key}.path drifted")
        _require(isinstance(expected, str) and SHA256.fullmatch(expected), f"source.{key}.sha256 is invalid")
        _require(expected == expected_source_hash, f"source.{key}.sha256 drifted")
        path = root / relative
        _require(path.is_file(), f"source.{key} is missing: {relative}")
        actual = _sha256(path)
        _require(actual == expected, f"source.{key} hash mismatch: {actual} != {expected}")
        contents[key] = path.read_text(encoding="utf-8")

    dependencies = source.get("dependencies")
    _require(isinstance(dependencies, list) and len(dependencies) == 3, "dependency identity set is incomplete")
    for item in dependencies:
        _require(isinstance(item, dict), "source dependency entry is invalid")
        relative, expected = item.get("path"), item.get("sha256")
        _require(
            isinstance(relative, str) and isinstance(expected, str) and SHA256.fullmatch(expected),
            "source dependency identity is invalid",
        )
        _require(EXPECTED_DEPENDENCIES.get(relative) == expected, f"source dependency identity drifted: {relative}")
        path = root / relative
        _require(path.is_file(), f"source dependency is missing: {relative}")
        _require(_sha256(path) == expected, f"source dependency hash mismatch: {relative}")

    workload = contents["workload"]
    required = (
        "kCount = 1024",
        "kGuardElements = 16",
        "kInputFrontCanary",
        "kInputBackCanary",
        "kOutputFrontCanary",
        "kOutputBackCanary",
        "kOutputPayloadPoison",
        "ISVTEST_INJECT_NOOP",
        "ISVTEST_INJECT_MISMATCH",
        "gpu_pointer_get_attributes",
        "attributes.device != 0",
        "GPU_INPUT_UNCHANGED",
        "std::memcmp(host_input_storage, host_input_after, size)",
        "gpu_memcpy(host_input_after, device_input_storage, size",
        "gpu_get_last_error",
        "gpu_device_synchronize()",
    )
    for token in required:
        _require(token in workload, f"workload assertion is missing: {token}")
    launch = workload.index("transform_kernel<<<")
    sync = workload.index("gpu_device_synchronize()", launch)
    copy_back = workload.index("gpu_memcpy(host_output_storage, device_output_storage, size", sync)
    _require(launch < sync < copy_back, "synchronization is not ordered before output copy")
    _require(
        "gpu_memcpy(host_input_after, device_input_storage, size" in workload,
        "complete input allocation is not returned",
    )

    # The launcher may consume Slurm's opaque token, but may not assign one.
    for line in contents["launcher"].splitlines():
        _require(not PHYSICAL_SELECTOR.search(line), f"physical selector in launcher: {line.strip()}")
    _require("MTHREADS_VISIBLE_DEVICES" in contents["launcher"], "launcher does not consume the inherited mapping")
    _require('TEST_COMPUTE="false"' not in contents["launcher"], "launcher source unexpectedly hard-codes storage mode")


def _check_routes(manifest: dict[str, Any]) -> None:
    routes = manifest.get("routes")
    _require(
        isinstance(routes, list) and len(routes) == len(EXPECTED_ROUTES) and all(isinstance(r, dict) for r in routes),
        "route set/order drifted",
    )
    _require(tuple(r["id"] for r in routes) == EXPECTED_ROUTES, "route set/order drifted")
    route_by_id = {item["id"]: item for item in routes}
    storage = route_by_id["storage-only"]
    _require(storage.get("test_compute") == "false", "storage-only route must disable compute")
    _require(storage.get("expected_rc") == 0 and storage.get("mapping") == "ignored", "storage-only semantics drifted")
    cuda = route_by_id["cuda-unset-mapping"]
    _require(
        cuda.get("test_compute") == "true" and cuda.get("mapping") == "unset", "CUDA route must use an unset mapping"
    )
    _require(
        cuda.get("compiler") == "nvcc" and cuda.get("runtime") == "CUDA" and cuda.get("expected_rc") == 0,
        "CUDA route semantics drifted",
    )
    musa = route_by_id["musa-dynamic"]
    _require(musa.get("mapping") == "one inherited opaque value", "MUSA route must inherit one opaque value")
    _require(
        musa.get("compiler") == "mcc" and musa.get("arch") == "mp_31" and musa.get("runtime") == "MUSA",
        "MUSA route semantics drifted",
    )
    _require(musa.get("expected_rc") == 0 and musa.get("physical_selector") is False, "MUSA route is not bounded")


def _check_runtime(manifest: dict[str, Any]) -> None:
    runtime = manifest.get("runtime")
    _require(isinstance(runtime, dict), "runtime identity is required")
    _require(
        runtime.get("image") == "MUSA 5.3.0 container"
        and runtime.get("base_image")
        == "<MUSA_5.3.0_BASE_IMAGE>"
        and runtime.get("host_container") == "f46923000f11"
        and runtime.get("target_arch") == "mp_31"
        and runtime.get("omp_num_threads") == 2,
        "runtime/image identity drifted",
    )
    mcc = runtime.get("mcc")
    _require(
        isinstance(mcc, dict)
        and mcc.get("path") == "/usr/local/musa/musa_toolkits_5.3.0/bin/mcc"
        and mcc.get("version") == "5.3.0"
        and mcc.get("clang_commit") == "e828e4b456ccca9b539e5bd0b74c25528e239236"
        and mcc.get("sha256") == "c9cc8d1c88ad7eb0dc1e203d266b1fe115bbacf1f9706812661eda4bc96621a2",
        "MCC identity drifted",
    )
    musa = runtime.get("musa_runtime")
    _require(
        isinstance(musa, dict)
        and musa.get("version") == "5.2.0"
        and musa.get("branch") == "release_musa_5.3.0"
        and musa.get("commit") == "e239201bac269f414d6a46ead0ce1f6968084960"
        and musa.get("commit_date") == "2026-08-26 14:31:13 +0800",
        "MUSA runtime identity drifted",
    )
    device = runtime.get("device")
    _require(
        isinstance(device, dict)
        and device.get("name") == "MTT S5000"
        and device.get("driver") == "5.3"
        and device.get("runtime") == "5.2"
        and device.get("compute_capability") == "3.1",
        "S5000 device identity drifted",
    )
    result = runtime.get("result")
    _require(
        isinstance(result, dict)
        and result.get("clean_binary_sha256") == "486b5335adfb7911d7a4ff9f89f486b956bdb5c6ae1416a88cba34578dede14e"
        and result.get("clean_build_rc") == 0
        and result.get("clean_run_rc") == 0,
        "result identity drifted",
    )


def _check_matrix(root: Path, manifest: dict[str, Any]) -> None:
    matrix = manifest.get("launcher_matrix")
    _require(isinstance(matrix, dict), "launcher_matrix is required")
    cases = matrix.get("cases")
    _require(
        matrix.get("denominator") == 9 and matrix.get("accepted") == "9/9", "matrix denominator/acceptance drifted"
    )
    _require(isinstance(cases, list) and len(cases) == 9, "launcher matrix must contain nine cases")
    _require(all(isinstance(item, dict) for item in cases), "launcher matrix case shape drifted")
    _require(tuple(item["id"] for item in cases) == EXPECTED_MATRIX, "launcher matrix case set/order drifted")
    for item, (route, test_compute, mapping, compiler, expected, rc) in zip(cases, EXPECTED_MATRIX_FIELDS, strict=True):
        _require(
            (
                item.get("route"),
                item.get("test_compute"),
                item.get("mapping"),
                item.get("compiler"),
                item.get("expected"),
                item.get("rc"),
            )
            == (route, test_compute, mapping, compiler, expected, rc),
            f"launcher matrix semantics drifted: {item.get('id')}",
        )
        _require(item.get("observed") == item.get("expected"), f"matrix case is not accepted: {item.get('id')}")
        _require(item.get("expected") in ("PASS", "FAIL_CLOSED"), f"invalid matrix result: {item.get('id')}")
        _require(item.get("physical_selector") is False, f"physical selector recorded for {item.get('id')}")
    path, raw = _artifact(root, manifest, "launcher-matrix")
    try:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    except json.JSONDecodeError as exc:
        _fail(f"launcher matrix raw artifact is not JSONL: {exc}")
    _require(rows == cases, f"launcher matrix raw artifact differs from manifest: {path}")


def _check_outputs(root: Path, manifest: dict[str, Any]) -> None:
    checks = manifest.get("checks")
    _require(isinstance(checks, dict), "checks section is required")
    _require(
        checks.get("elements") == 1024 and checks.get("oracle_denominator") == "1024/1024", "oracle denominator drifted"
    )
    _require(
        checks.get("no_cpu_fallback") is True and checks.get("no_skip") is True,
        "fallback/skip control is not fail-closed",
    )
    input_check = checks.get("input", {})
    _require(isinstance(input_check, dict), "input immutability evidence is malformed")
    _require(
        input_check.get("bytes") == 4224
        and input_check.get("hash") == 8193064256565049464
        and input_check.get("returned_allocation") is True
        and input_check.get("memcmp") is True,
        "input identity/immutability evidence drifted",
    )
    guards = checks.get("guards")
    _require(
        isinstance(guards, list)
        and {g.get("label") for g in guards} == {"input_front", "input_back", "output_front", "output_back"},
        "four guard regions are not declared",
    )
    expected_guards = {
        "input_front": 101.125,
        "input_back": 102.25,
        "output_front": 201.375,
        "output_back": 202.5,
    }
    _require(
        all(
            g.get("elements") == 16 and g.get("status") == "ok" and g.get("value") == expected_guards[g.get("label")]
            for g in guards
        ),
        "guard evidence is incomplete",
    )
    pointers = checks.get("pointers")
    _require(
        isinstance(pointers, list)
        and all(isinstance(pointer, dict) for pointer in pointers)
        and {p.get("label") for p in pointers} == {"input_base", "output_base", "input", "output"},
        "pointer residency evidence is incomplete",
    )
    _require(
        all(p.get("type") == "device" and p.get("device") == 0 for p in pointers),
        "pointer residency is not logical device 0",
    )
    synchronization = checks.get("synchronization", {})
    _require(
        synchronization.get("required") is True
        and synchronization.get("operation") == "gpuDeviceSynchronize"
        and synchronization.get("checked_before_copy") is True,
        "synchronization requirement is missing",
    )
    controls = checks.get("controls", {})
    _require(isinstance(controls, dict), "negative controls are malformed")
    _require(
        controls.get("poison") == "PASS"
        and controls.get("noop") == "FAIL_CLOSED"
        and controls.get("mismatch") == "FAIL_CLOSED"
        and controls.get("fallback") == "FAIL_CLOSED"
        and controls.get("skip") == "FAIL_CLOSED",
        "negative controls drifted",
    )

    _, resource = _artifact(root, manifest, "resource-identity")
    for marker in (
        "MTHREADS_VISIBLE_DEVICES=0",
        "OMP_NUM_THREADS=2",
        "Name:                            MTT S5000",
        "compute capability:              3.1",
    ):
        _require(marker in resource, f"resource identity artifact is incomplete: {marker}")
    _, tools = _artifact(root, manifest, "tool-identity")
    for marker in (
        "mcc version 5.3.0",
        "e828e4b456ccca9b539e5bd0b74c25528e239236",
        "e239201bac269f414d6a46ead0ce1f6968084960",
    ):
        _require(marker in tools, f"tool identity artifact is incomplete: {marker}")
    _, build = _artifact(root, manifest, "build-command")
    for marker in (
        "--offload-arch=mp_31",
        "build_rc=0",
        "binary_sha256=486b5335adfb7911d7a4ff9f89f486b956bdb5c6ae1416a88cba34578dede14e",
    ):
        _require(marker in build, f"build identity artifact is incomplete: {marker}")

    _, clean = _artifact(root, manifest, "clean-run")
    required_clean = (
        "GPU_DEVICE runtime=MUSA count=1 name=MTT S5000",
        "GPU_POINTER label=input_base type=device device=0",
        "GPU_POINTER label=output_base type=device device=0",
        "GPU_POINTER label=input type=device device=0",
        "GPU_POINTER label=output type=device device=0",
        "GPU_INPUT_UNCHANGED bytes=4224 hash=8193064256565049464 status=ok",
        "GPU_GUARD label=input_front elements=16 value=101.12500000 status=ok",
        "GPU_GUARD label=input_back elements=16 value=102.25000000 status=ok",
        "GPU_GUARD label=output_front elements=16 value=201.37500000 status=ok",
        "GPU_GUARD label=output_back elements=16 value=202.50000000 status=ok",
        "GPU_ORACLE elements=1024 mismatches=0 status=ok",
        "GPU_COMPUTE_OK runtime=MUSA elements=1024",
    )
    for marker in required_clean:
        _require(marker in clean, f"clean raw output is incomplete: {marker}")
    _require(not SKIP_OR_FALLBACK.search(clean), "clean output contains skip/fallback")

    _, launcher = _artifact(root, manifest, "launcher-musa-run")
    for marker in ("STORAGE_OK", "COMPUTE_START", "COMPUTE_END", *required_clean):
        _require(marker in launcher, f"launcher raw output is incomplete: {marker}")
    _require(not SKIP_OR_FALLBACK.search(launcher), "launcher output contains skip/fallback")
    _, storage = _artifact(root, manifest, "storage-only-run")
    _require(
        "STORAGE_OK" in storage and "COMPUTE_START" not in storage and "GPU_COMPUTE" not in storage,
        "storage-only route regressed",
    )
    _, mismatch = _artifact(root, manifest, "mismatch-run")
    _require(
        "result mismatch at 0" in mismatch and "GPU_COMPUTE_OK" not in mismatch, "mismatch control did not fail closed"
    )
    _, noop = _artifact(root, manifest, "noop-run")
    for marker in (
        "-7777.75000000",
        "GPU_INPUT_UNCHANGED bytes=4224 hash=8193064256565049464 status=ok",
        "GPU_ORACLE elements=1024 mismatches=1024 status=failed",
    ):
        _require(marker in noop, f"no-op control output is incomplete: {marker}")
    for name, marker in (("unset-run", "not empty/all"), ("all-run", "not empty/all"), ("multiple-run", "exactly one")):
        _, negative = _artifact(root, manifest, name)
        _require(marker in negative, f"{name} did not fail closed")


def _check_commands(manifest: dict[str, Any]) -> None:
    commands = manifest.get("commands")
    _require(isinstance(commands, list) and commands, "reusable commands are required")
    for command in commands:
        _require(isinstance(command, str), "command must be a string")
        _require(not PHYSICAL_SELECTOR.search(command), f"physical selector in reusable command: {command}")
        _require(
            "inherit" in command.lower() or "MTHREADS_VISIBLE_DEVICES" in command or "scheduler" in command.lower(),
            "command does not state inherited mapping",
        )
        _require(
            "opaque" in command.lower() and "unchanged" in command.lower(),
            "command does not preserve the opaque mapping",
        )
        _require(not SKIP_OR_FALLBACK.search(command), f"skip/fallback in reusable command: {command}")


def check_manifest(
    manifest_path: Path,
    root: Path | None = None,
    *,
    baseline_ref: str,
    current_tip_ref: str,
) -> GitEvidence:
    """Validate and authenticate one evidence manifest against local Git."""
    manifest_path = manifest_path.resolve()
    # ``docs/evidence/<bundle>/manifest.json`` is three parents below root.
    root = (root or _repository_root(manifest_path)).resolve()
    manifest_paths: list[Path] = []
    manifest = _load_manifest(manifest_path, manifest_paths)
    _require(manifest.get("schema") == "musa-gpu-health-evidence/v1", "unsupported evidence schema")
    lineage = manifest.get("lineage")
    _require(isinstance(lineage, dict), "lineage is required")
    _require(lineage.get("accepted_core_base") == EXPECTED_ACCEPTED_CORE_BASE, "accepted core base drifted")
    result_commit = lineage.get("evidence_commit")
    _require(isinstance(result_commit, str) and HEX40.fullmatch(result_commit), "evidence commit identity is invalid")
    _require(result_commit == EXPECTED_ACCEPTED_CORE_BASE, "accepted evidence commit drifted")
    kind = lineage.get("kind")
    if kind == "accepted-base":
        _require(
            result_commit == EXPECTED_ACCEPTED_CORE_BASE,
            "accepted-base evidence must identify the accepted result",
        )
    elif kind == "local-descendant-refresh":
        pass
    else:
        _fail("unknown lineage kind")

    baseline, current_tip, merge_base = _check_git_lineage(
        root,
        lineage,
        baseline_ref=baseline_ref,
        current_tip_ref=current_tip_ref,
    )
    identities = _authenticate_git_files(root, current_tip, _sealed_paths(root, manifest, manifest_paths))
    _check_source(root, manifest)
    _check_runtime(manifest)
    _check_routes(manifest)
    artifact_ids = [item.get("id") for item in manifest.get("artifacts", []) if isinstance(item, dict)]
    _require(
        len(artifact_ids) == 12
        and set(artifact_ids)
        == {
            "resource-identity",
            "tool-identity",
            "build-command",
            "clean-run",
            "launcher-musa-run",
            "storage-only-run",
            "mismatch-run",
            "noop-run",
            "unset-run",
            "all-run",
            "multiple-run",
            "launcher-matrix",
        },
        "raw artifact set is incomplete",
    )
    _check_matrix(root, manifest)
    _check_outputs(root, manifest)
    _check_commands(manifest)
    return GitEvidence(
        baseline=baseline,
        current_tip=current_tip,
        merge_base=merge_base,
        files=identities,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the offline evidence gate and print resolved Git identities."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("scripts/tests/fixtures/musa_gpu_evidence_refresh/manifest.json"),
    )
    parser.add_argument("--root", type=Path, help="repository root (defaults to the manifest's repository)")
    parser.add_argument(
        "--baseline-ref",
        "--frozen-upstream-baseline",
        "--baseline",
        dest="baseline_ref",
        required=True,
        help="frozen upstream baseline ref recorded by the manifest",
    )
    parser.add_argument(
        "--current-tip-ref",
        "--current-tip",
        dest="current_tip_ref",
        required=True,
        help="checked-out local documentation-result ref",
    )
    args = parser.parse_args(argv)
    try:
        evidence = check_manifest(
            args.manifest,
            args.root,
            baseline_ref=args.baseline_ref,
            current_tip_ref=args.current_tip_ref,
        )
    except (EvidenceError, OSError, TypeError, KeyError, AttributeError, IndexError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(
        f"PASS: {args.manifest} baseline={evidence.baseline} "
        f"current_tip={evidence.current_tip} merge_base={evidence.merge_base}"
    )
    for relative, identity in sorted(evidence.files.items()):
        print(f"HEAD {relative} blob={identity.blob} sha256={identity.sha256}")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised by gate commands
    raise SystemExit(main())
