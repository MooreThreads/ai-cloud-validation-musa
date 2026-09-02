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
and executes it on the allocated node.  The canonical orchestration command is:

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
GPU_DEVICE runtime=MUSA count=1 name=MTT S5000 logical=0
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
