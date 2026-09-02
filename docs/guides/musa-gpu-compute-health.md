# MUSA GPU compute health slice

The Slurm GPU node check runs the repository workload at
`isvtest/src/isvtest/workloads/manifests/slurm/gpu_compute_test.cu`.  The
workload consumes the device mapping inherited from Slurm; it never assigns a
physical card or device node and never exports `MTHREADS_VISIBLE_DEVICES`.
Inside a one-GPU allocation the runtime must expose exactly one device, which
is selected as logical device 0.  The MUSA path then requires that device to
identify as `MTT S5000`.  Both allocations are queried with pointer attributes
and must report device memory on logical device 0 before the 1024-element
device transform runs.  The synchronized result is checked against the host
oracle (`output[i] = input[i] * 3 + 1`); any runtime error or mismatch returns a
nonzero status.  The CUDA aliases remain in the same source for CUDA builds.

## Dynamic invocation

Request one GPU from Slurm and let its device plugin populate the inherited
visibility variable.  Do not add a physical index, `/dev/mtgpu.*` path, or an
`MTHREADS_VISIBLE_DEVICES` export to a command, script, or configuration.
The workload rejects an unset, `all`, multi-device, or otherwise ambiguous
mapping before allocating memory.

The suite wiring passes `musa_arch: "mp_31"` to
`gpu_node_test.sh`, which compiles the injected repository source with `mcc`
and executes it on the allocated node.  Build artifacts use `TMPDIR` when it
is set (otherwise `/tmp`), without changing the scheduler or storage paths.
The canonical orchestration command is:

```sh
uv run isvctl test run -f isvctl/configs/suites/slurm.yaml -- -k SlurmNodeJobExecution-gpu
```

## Dated observed evidence

The following is an observation from 2026-09-02 in the pinned executor image,
not an input to reuse.  The scheduler supplied one mapping whose observed
value was `MTHREADS_VISIBLE_DEVICES=7`; the corresponding observed node was
`/dev/mtgpu.7`, and the runtime identified logical device 0 as `MTT S5000`.
The physical value is retained here solely as dated evidence of that run.

- Image: `GLUON_IMAGE_REF=gluon-codex-musa:0.2.2`
- Base image: `sh-harbor.mthreads.com/compute/mathlib-base_x64@sha256:128c8632d5809018132f9a7553e8154bb7f503a7c4592aaef9a4d13993dff759`
- Host/container: `f46923000f11`
- Target architecture: `mp_31`
- `OMP_NUM_THREADS` observed as `2`

Version probes (both exited 0):

```text
mcc --version
clang version 14.0.0 (git@sh-code.mthreads.com:sw/mtcc.git e828e4b456ccca9b539e5bd0b74c25528e239236)
mcc version 5.3.0
Target: x86_64-unknown-linux-gnu
Thread model: posix
InstalledDir: /usr/local/musa/musa_toolkits_5.3.0/bin

musa_runtime_version
musa_runtime:
{
        "version":     "5.2.0",
        "git branch":  "release_musa_5.3.0",
        "git tag":     "No tag",
        "commit id":   "e239201bac269f414d6a46ead0ce1f6968084960",
        "commit date": "2026-08-26 14:31:13 +0800"
}
```

Exact production build and run command (the mapping above remained inherited;
it was not exported by this command):

```sh
export PATH=/usr/local/musa/musa_toolkits_5.3.0/bin:/usr/local/musa/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/musa_toolkits_5.3.0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMP_NUM_THREADS=2
mkdir -p /workspace/.musa-evidence-v2                         # exit 0
mcc -x musa --offload-arch=mp_31 -o /workspace/.musa-evidence-v2/gpu_compute_musa \
  isvtest/src/isvtest/workloads/manifests/slurm/gpu_compute_test.cu          # exit 0
/workspace/.musa-evidence-v2/gpu_compute_musa                                # exit 0
```

The workload output for that command was:

```text
GPU_DEVICE runtime=MUSA count=1 name=MTT S5000
GPU_POINTER label=input type=device device=0
GPU_POINTER label=output type=device device=0
GPU_COMPUTE_OK runtime=MUSA elements=1024
```

## Fail-closed gates

The production binary was also run with the inherited mapping removed and with
an unrestricted value.  Both stopped before allocation and returned exit 1:

```sh
env -u MTHREADS_VISIBLE_DEVICES /workspace/.musa-evidence-v2/gpu_compute_musa  # exit 1
env MTHREADS_VISIBLE_DEVICES=all /workspace/.musa-evidence-v2/gpu_compute_musa # exit 1
```

For the mismatch gate, the same source was rebuilt for `mp_31` with the
test-only `ISVTEST_INJECT_MISMATCH` definition.  The kernel then deliberately
uses a different offset while the host oracle remains unchanged:

```sh
mcc -x musa --offload-arch=mp_31 -DISVTEST_INJECT_MISMATCH \
  -o /workspace/.musa-evidence-v2/gpu_compute_mismatch \
  isvtest/src/isvtest/workloads/manifests/slurm/gpu_compute_test.cu  # exit 0
/workspace/.musa-evidence-v2/gpu_compute_mismatch                    # exit 1
```

Execution reported `result mismatch at 0`; a mismatch cannot print the
success marker.

The host-only checks for this change were:

```sh
bash -n isvtest/src/isvtest/workloads/manifests/slurm/gpu_node_test.sh  # exit 0
git diff --check                                                     # exit 0
```

The Slurm orchestration command above could not be submitted in this executor
because `srun` is not installed; direct `mcc` production and negative gates
were executed on the assigned MTT S5000 instead.

## Bounded acceptance evidence (2026-09-03)

This section freezes the core slice at the rejected-result base and records the
production checks performed on the newly assigned S5000.  It is not a
maintenance handoff; that handoff remains separately open.

### Scope, modes, and dependencies

- Exact parent/base: `e1127911371deeef9330b4d1100c9f2e81c4fb82` (detached,
  clean before changes; parent `603e61e04afc00139865bdef84023a6fe2d90676`).
- Workload source: `gpu_compute_test.cu`, SHA-256
  `507701efd34433c4cb74f1f4a191c14a1fd665c1d364b19f0350a8b3acbdc4b2`.
- Launcher source after the mode fix: `gpu_node_test.sh`, SHA-256
  `0b5b0f8d59b0ef95826dc22f703739cab4ccb3dcaf5bcf42b5dec6908ef086f8`.
- Dependency lock: `uv.lock`, SHA-256
  `1278733ee842665b2efab5ec5b0be5d02818ae02fd64b5cdd361a10ce9e28dce`;
  declarations are `pyproject.toml` SHA-256
  `98214df14489d96261713927c1e691179e0ac379a09f8e89432097633ddf2973` and
  `isvtest/pyproject.toml` SHA-256
  `999d463dcdb4cc5e6884ca46e0cbbb944975690e1a6f8fd78315feeed4446576`.
- Supported mode contract: storage-only (`TEST_COMPUTE=false`) needs neither
  compiler nor mapping; CUDA uses NVCC when mapping is unset; MUSA uses MCC
  with one nonempty inherited opaque mapping; missing, `all`, whitespace, or
  multiple MUSA mappings fail closed; no compiler fails closed.  No mode sets,
  defaults, normalizes, or maps a physical device index, and no CPU fallback
  exists.

Harness contract used:

```json
{
  "profile": "native-musa-production-validation-v2",
  "dynamic_gpu": true,
  "preserve_cuda": true,
  "no_cpu_fallback": true,
  "cpu_oracle_required": true,
  "preserve_storage_only": true
}
```

### Tool and resource identity

The inherited resource probes were:

```text
MTHREADS_VISIBLE_DEVICES=6
OMP_NUM_THREADS=2
/dev/mtgpu.6: character special file (mode 666)
Name:                            MTT S5000
Driver Version:                  5.3
Runtime Version:                 5.2
compute capability:              3.1
```

Exact tool probes (exit 0):

```text
clang version 14.0.0 (git@sh-code.mthreads.com:sw/mtcc.git e828e4b456ccca9b539e5bd0b74c25528e239236)
mcc version 5.3.0
Target: x86_64-unknown-linux-gnu
InstalledDir: /usr/local/musa/musa_toolkits_5.3.0/bin

musa_runtime:
{
        "version":     "5.2.0",
        "git branch":  "release_musa_5.3.0",
        "commit id":   "e239201bac269f414d6a46ead0ce1f6968084960",
        "commit date": "2026-08-26 14:31:13 +0800"
}
```

The selected MCC executable (`/usr/local/musa/musa_toolkits_5.3.0/bin/mcc`) has
SHA-256 `c9cc8d1c88ad7eb0dc1e203d266b1fe115bbacf1f9706812661eda4bc96621a2`.

### Raw production and negative logs

The exact final clean build command was:

```sh
env PATH="/usr/local/musa/musa_toolkits_5.3.0/bin:/usr/local/musa/bin:$PATH" \
  LD_LIBRARY_PATH="/usr/local/musa/lib:/usr/local/musa/musa_toolkits_5.3.0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  MUSA_HOME=/usr/local/musa OMP_NUM_THREADS=2 \
  mcc -x musa --offload-arch=mp_31 -I /usr/local/musa/include \
  -o /workspace/output/gpu_compute_musa_clean_20260903 \
  isvtest/src/isvtest/workloads/manifests/slurm/gpu_compute_test.cu
```

It exited 0 (binary SHA-256
`7ba4603be470e3948e7096d9a85236bdf4d71299891eb5854e995819cd44bde8`).  The
The inherited-mapping run command was:

```sh
env PATH="/usr/local/musa/musa_toolkits_5.3.0/bin:/usr/local/musa/bin:$PATH" \
  LD_LIBRARY_PATH="/usr/local/musa/lib:/usr/local/musa/musa_toolkits_5.3.0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  MUSA_HOME=/usr/local/musa OMP_NUM_THREADS=2 \
  /workspace/output/gpu_compute_musa_clean_20260903
```

It returned 0 and printed exactly:

```text
GPU_DEVICE runtime=MUSA count=1 name=MTT S5000
GPU_POINTER label=input type=device device=0
GPU_POINTER label=output type=device device=0
GPU_COMPUTE_OK runtime=MUSA elements=1024
```

The rendered repository launcher was also run with the same inherited mapping,
MCC `mp_31`, `TMPDIR=/workspace/output`, and a real storage path.  It returned
0 and printed:

```text
dbbcd401f651
STORAGE_OK
COMPUTE_START
GPU_DEVICE runtime=MUSA count=1 name=MTT S5000
GPU_POINTER label=input type=device device=0
GPU_POINTER label=output type=device device=0
GPU_COMPUTE_OK runtime=MUSA elements=1024
COMPUTE_END
```

With the mapping and compilers absent, `TEST_COMPUTE=false` returned 0 and
printed only the original storage-mode markers:

```text
dbbcd401f651
STORAGE_OK
```

Fail-closed runs of the same production binary returned `unset_rc=1`,
`all_rc=1`, and `multiple_rc=1`, with these diagnostics:

```text
MTHREADS_VISIBLE_DEVICES must be one inherited device, not empty/all
MTHREADS_VISIBLE_DEVICES must be one inherited device, not empty/all
MTHREADS_VISIBLE_DEVICES must identify exactly one inherited device
```

The independent-oracle fault gate rebuilt the unchanged source with
`-DISVTEST_INJECT_MISMATCH`; build exit was 0, run exit was 1, and the first
guarded mismatch was:

```text
result mismatch at 0: expected -5.00000000, got -4.00000000
```

The static/simulated mode matrix executed the real launcher with hermetic MCC
and NVCC shims: storage-only, unset+NVCC CUDA, valid inherited MUSA, missing
MUSA mapping, `all`, multiple mapping, and compiler absence all produced their
specified outcomes.  `bash -n` and `git diff --check` also returned 0.

### Verification contract result

All required gates were executed with no skipped or inconclusive result:

```json
{
  "mode-branch-regressions": "PASS",
  "scope-freeze": "PASS",
  "dependency-lock": "PASS",
  "clean-mcc-build": "PASS",
  "real-musa-residency": "PASS",
  "1024-oracle": "PASS",
  "clean-result-commit": "PASS (this commit)"
}
```

The result commit has this document, the mode tests, and the launcher change
as its complete diff and has the exact rejected-result base as its parent.
