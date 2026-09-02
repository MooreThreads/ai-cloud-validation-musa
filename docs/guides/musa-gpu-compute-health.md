# MUSA GPU compute health slice

This slice is a direct descendant of source commit
`1c60e389c362bef03f4159d79186fa328fd8b429`. It ports
`isvtest/src/isvtest/workloads/manifests/slurm/gpu_compute_test.cu` to the
MUSA runtime while retaining a CUDA-runtime alias path. The program requires a
visible GPU, launches a device kernel, and verifies `output[i] = input[i] * 3 + 1`
after a device-to-host copy; allocation, copies, launch, synchronization, and
frees are checked for runtime errors.

## Allocated-device evidence

The executor image and allocation exposed:

- Image: `GLUON_IMAGE_REF=gluon-codex-musa:0.2.2`
- Base image: `sh-harbor.mthreads.com/compute/mathlib-base_x64@sha256:128c8632d5809018132f9a7553e8154bb7f503a7c4592aaef9a4d13993dff759`
- Host/container: `f46923000f11`
- Requested allocation: `ph327` GPU index 5 (the executor presents it as the visible device below)
- Allocated device: `MTHREADS_VISIBLE_DEVICES=5`, `/dev/mtgpu.5`, reported as `MTT S5000`
- Target architecture: `mp_31`

The catalog target is MUSA runtime **5.2.0**. Detection in this executor is
reported without normalization: `musa_runtime_version` reports runtime 5.2.0,
while `mcc --version` reports compiler/toolkit 5.3.0.

Version commands and exit status:

```sh
mcc --version                 # mcc version 5.3.0; exit 0
musa_runtime_version         # musa_runtime version 5.2.0; exit 0
```

Exact toolchain/device smoke command (exit codes shown):

```sh
export PATH=/usr/local/musa/musa_toolkits_5.3.0/bin:/usr/local/musa/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/musa_toolkits_5.3.0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export MTHREADS_VISIBLE_DEVICES=5
export OMP_NUM_THREADS=2
mkdir -p /workspace/.musa-evidence                                      # MKDIR_EXIT:0
mcc -x musa --offload-arch=mp_31 -o /workspace/.musa-evidence/gpu_compute_musa \
  isvtest/src/isvtest/workloads/manifests/slurm/gpu_compute_test.cu
# BUILD_EXIT:0
/workspace/.musa-evidence/gpu_compute_musa
# GPU_DEVICE runtime=MUSA count=1 name=MTT S5000
# GPU_COMPUTE_OK runtime=MUSA elements=1024
# RUN_EXIT:0
```

The workload validation uses the same build/run command through
`isvtest/src/isvtest/workloads/manifests/slurm/gpu_node_test.sh`; its suite
entry is `SlurmNodeJobExecution-gpu` with `musa_arch: "mp_31"`. The minimal
Slurm invocation is:

```sh
uv run isvctl test run -f isvctl/configs/suites/slurm.yaml -- -k SlurmNodeJobExecution-gpu
```

That orchestration command was not executable in this container (`srun` is not
installed); the direct command above is the allocated GPU5 runtime evidence.

## Host-side checks

These checks ran in the same worktree:

```sh
bash -n isvtest/src/isvtest/workloads/manifests/slurm/gpu_node_test.sh  # BASH_N_EXIT:0
git diff --check                                                        # DIFF_CHECK_EXIT:0
/usr/bin/python3 - <<'PY'                                               # HOST_PARSER_EXIT:0
import importlib.util
spec = importlib.util.spec_from_file_location("nvidia_helpers", "isvtest/src/isvtest/core/nvidia.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
line = "GPU_DEVICE runtime=MUSA count=1 name=MTT S5000"
assert module.has_gpu_output(line)
assert module.extract_first_gpu_info(line) == line
PY
```
