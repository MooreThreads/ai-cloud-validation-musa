# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static and simulated branch tests for the Slurm GPU node manifest."""

import os
import re
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "src/isvtest/workloads/manifests/slurm/gpu_node_test.sh"
GPU_SOURCE = SCRIPT.with_name("gpu_compute_test.cu")
FIXTURES = Path(__file__).parent / "fixtures"


def _run_script(
    tmp_path: Path,
    *,
    mapping: str | None,
    compilers: tuple[str, ...],
    test_compute: str = "true",
) -> subprocess.CompletedProcess[str]:
    """Run the production shell script with hermetic compiler shims."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    trace = tmp_path / "compiler-trace.log"
    for compiler in compilers:
        (bin_dir / compiler).symlink_to(FIXTURES / "fake_gpu_compiler.sh")

    environment = os.environ.copy()
    environment.update(
        {
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "MUSA_HOME": str(tmp_path / "no-musa-toolkit"),
            "STORAGE_PATH": str(tmp_path / "storage"),
            "TMPDIR": str(tmp_path / "exec-tmp"),
            "TEST_COMPUTE": test_compute,
            "GPU_NODE_TEST_TRACE": str(trace),
            "GPU_NODE_TEST_RUNNER_DIR": str(FIXTURES),
        }
    )
    (tmp_path / "storage").mkdir()
    (tmp_path / "exec-tmp").mkdir()
    if mapping is None:
        environment.pop("MTHREADS_VISIBLE_DEVICES", None)
    else:
        environment["MTHREADS_VISIBLE_DEVICES"] = mapping

    return subprocess.run(
        ["bash", str(SCRIPT)],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )


def test_gpu_script_does_not_assign_or_normalize_scheduler_mapping() -> None:
    """The launcher may consume, but never create or rewrite, a physical mapping."""
    source = SCRIPT.read_text(encoding="utf-8")

    assert "export MTHREADS_VISIBLE_DEVICES" not in source
    assert re.search(r"(?m)^\s*MTHREADS_VISIBLE_DEVICES\s*=", source) is None
    assert "CUDA_VISIBLE_DEVICES" not in source
    assert source.index('if [ "$TEST_COMPUTE" = "true" ]') < source.index("MTHREADS_VISIBLE_DEVICES")
    assert source.index('if [ "$COMPUTE_RUNTIME" = "MUSA" ]') < source.index('VISIBLE_DEVICES="${MTHREADS_VISIBLE_DEVICES-}"')


def test_gpu_compute_source_proves_padded_payload_and_input_integrity() -> None:
    """The production kernel receives interiors and validates every boundary."""
    source = GPU_SOURCE.read_text(encoding="utf-8")

    assert "kGuardElements = 16" in source
    assert "kInputFrontCanary" in source
    assert "kInputBackCanary" in source
    assert "kOutputFrontCanary" in source
    assert "kOutputBackCanary" in source
    assert "kOutputPayloadPoison" in source
    assert "ISVTEST_INJECT_NOOP" in source
    assert "GPU_INPUT_UNCHANGED" in source
    assert source.count("check_guard_region(") >= 5  # declaration + four sides
    assert "transform_kernel<<<(kCount + 255) / 256, 256>>>(device_input_interior" in source
    assert "device_output_interior" in source


def test_storage_only_does_not_require_mapping_or_compiler(tmp_path: Path) -> None:
    """Storage-only mode retains its Slurm behavior without GPU prerequisites."""
    result = _run_script(tmp_path, mapping=None, compilers=(), test_compute="false")

    assert result.returncode == 0, result.stderr
    assert "STORAGE_OK" in result.stdout
    assert "COMPUTE_START" not in result.stdout
    assert not (tmp_path / "compiler-trace.log").exists()


def test_unset_mapping_with_mcc_and_nvcc_uses_cuda(tmp_path: Path) -> None:
    """An unset mapping keeps the CUDA path when both toolchains are present."""
    result = _run_script(tmp_path, mapping=None, compilers=("mcc", "nvcc"))

    assert result.returncode == 0, result.stderr
    assert "GPU_COMPUTE_OK runtime=CUDA elements=1024" in result.stdout
    trace = (tmp_path / "compiler-trace.log").read_text(encoding="utf-8")
    assert trace.startswith("nvcc mapping= args=-o ")
    assert "mcc " not in trace


def test_valid_inherited_mapping_uses_musa(tmp_path: Path) -> None:
    """A nonempty opaque inherited mapping selects MCC and is passed unchanged."""
    result = _run_script(tmp_path, mapping="scheduler-token", compilers=("mcc", "nvcc"))

    assert result.returncode == 0, result.stderr
    assert "GPU_COMPUTE_OK runtime=MUSA elements=1024" in result.stdout
    trace = (tmp_path / "compiler-trace.log").read_text(encoding="utf-8")
    assert "mcc mapping=scheduler-token" in trace
    assert "--offload-arch=mp_31" in trace
    assert "nvcc " not in trace


def test_missing_musa_mapping_fails_closed(tmp_path: Path) -> None:
    """MCC-only execution cannot proceed without scheduler-owned mapping."""
    result = _run_script(tmp_path, mapping=None, compilers=("mcc",))

    assert result.returncode != 0
    assert "scheduler must expose exactly one inherited device" in result.stderr
    assert not (tmp_path / "compiler-trace.log").exists()


@pytest.mark.parametrize("mapping", ["all", "scheduler-token-1,scheduler-token-2"])
def test_malformed_or_multiple_musa_mapping_fails_closed(tmp_path: Path, mapping: str) -> None:
    """Ambiguous scheduler mappings never fall through to CUDA."""
    result = _run_script(tmp_path, mapping=mapping, compilers=("mcc", "nvcc"))

    assert result.returncode != 0
    assert "scheduler must expose exactly one inherited device" in result.stderr
    assert not (tmp_path / "compiler-trace.log").exists()


def test_compiler_absence_fails_closed(tmp_path: Path) -> None:
    """Compute mode reports an actionable failure when neither compiler exists."""
    result = _run_script(tmp_path, mapping=None, compilers=())

    assert result.returncode != 0
    assert "neither mcc nor nvcc is available" in result.stdout
