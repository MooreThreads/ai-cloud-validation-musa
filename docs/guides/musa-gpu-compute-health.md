# MUSA GPU compute health slice

The Slurm GPU node check runs the repository workload at
`isvtest/src/isvtest/workloads/manifests/slurm/gpu_compute_test.cu`.  The
workload consumes the device mapping inherited from Slurm; it never assigns a
physical card or device node and never exports `MTHREADS_VISIBLE_DEVICES`.
Inside a one-GPU allocation the runtime must expose exactly one device, which
is selected as logical device 0.  The MUSA path then requires that device to
identify as `MTT S5000`.  Both allocations are queried with pointer attributes
and must report device memory on logical device 0 before the 1024-element
device transform runs.  Input and output use separate allocations with
distinct front/back padding canaries; the kernel receives only their interior
pointers.  After synchronization, all four guard regions are copied back and
checked independently.  Output payload starts as a non-answer poison value,
then every element is checked against the independent CPU oracle
(`output[i] = input[i] * 3 + 1`); the complete input allocation is hashed before
launch and compared bit-for-bit after launch.  Any runtime error, guard
corruption, input mutation, or oracle mismatch returns a nonzero status.  The
CUDA aliases remain in the same source for CUDA builds.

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

- Image: `GLUON_IMAGE_REF=MUSA 5.3.0 container`
- Base image: `<MUSA_5.3.0_BASE_IMAGE>`
- Host/container: `f46923000f11`
- Target architecture: `mp_31`
- `OMP_NUM_THREADS` observed as `2`

Version probes (both exited 0):

```text
mcc --version
clang version 14.0.0 (mtcc)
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

- Exact parent/base: `790bcc20db03f7a5da308969f4c1e28a731ff7da` (detached,
  clean before changes; parent `e1127911371deeef9330b4d1100c9f2e81c4fb82`).
- Workload source: `gpu_compute_test.cu`, SHA-256
  `a1a53ebacf8b98380e4af6d48a90df5a3a55b3822b74030afdd16f1da825d6c5`.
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
  "profile": "native-musa-production-correction-v4",
  "dynamic_gpu": true,
  "poison_outputs": true,
  "no_cpu_fallback": true,
  "four_side_canaries": true,
  "preserve_cuda_storage_modes": true
}
```

### Tool and resource identity

The inherited resource probes were:

```text
MTHREADS_VISIBLE_DEVICES=0
OMP_NUM_THREADS=2
/dev/mtgpu.0: character special file (mode 666)
Name:                            MTT S5000
Driver Version:                  5.3
Runtime Version:                 5.2
compute capability:              3.1
```

Exact tool probes (exit 0):

```text
clang version 14.0.0 (mtcc)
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
`486b5335adfb7911d7a4ff9f89f486b956bdb5c6ae1416a88cba34578dede14e`).  The
inherited-mapping run command was:

```sh
env PATH="/usr/local/musa/musa_toolkits_5.3.0/bin:/usr/local/musa/bin:$PATH" \
  LD_LIBRARY_PATH="/usr/local/musa/lib:/usr/local/musa/musa_toolkits_5.3.0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  MUSA_HOME=/usr/local/musa OMP_NUM_THREADS=2 \
  /workspace/output/gpu_compute_musa_clean_20260903
```

It returned 0 and printed exactly:

```text
GPU_DEVICE runtime=MUSA count=1 name=MTT S5000
GPU_POINTER label=input_base type=device device=0
GPU_POINTER label=output_base type=device device=0
GPU_POINTER label=input type=device device=0
GPU_POINTER label=output type=device device=0
GPU_INPUT_UNCHANGED bytes=4224 hash=8193064256565049464 status=ok
GPU_GUARD label=input_front elements=16 value=101.12500000 status=ok
GPU_GUARD label=input_back elements=16 value=102.25000000 status=ok
GPU_GUARD label=output_front elements=16 value=201.37500000 status=ok
GPU_GUARD label=output_back elements=16 value=202.50000000 status=ok
GPU_ORACLE elements=1024 mismatches=0 status=ok
GPU_COMPUTE_OK runtime=MUSA elements=1024
```

The rendered repository launcher was also run with the same inherited mapping,
MCC `mp_31`, `TMPDIR=/workspace/output`, and a real storage path.  It returned
0 and printed:

```text
f1e8b740595f
STORAGE_OK
COMPUTE_START
GPU_DEVICE runtime=MUSA count=1 name=MTT S5000
GPU_POINTER label=input_base type=device device=0
GPU_POINTER label=output_base type=device device=0
GPU_POINTER label=input type=device device=0
GPU_POINTER label=output type=device device=0
GPU_INPUT_UNCHANGED bytes=4224 hash=8193064256565049464 status=ok
GPU_GUARD label=input_front elements=16 value=101.12500000 status=ok
GPU_GUARD label=input_back elements=16 value=102.25000000 status=ok
GPU_GUARD label=output_front elements=16 value=201.37500000 status=ok
GPU_GUARD label=output_back elements=16 value=202.50000000 status=ok
GPU_ORACLE elements=1024 mismatches=0 status=ok
GPU_COMPUTE_OK runtime=MUSA elements=1024
COMPUTE_END
```

With the mapping and compilers absent, `TEST_COMPUTE=false` returned 0 and
printed only the original storage-mode markers:

```text
f1e8b740595f
STORAGE_OK
```

Fail-closed runs of the same production binary returned `unset_rc=1`,
`all_rc=1`, and `multiple_rc=1`, with these diagnostics:

```sh
env -u MTHREADS_VISIBLE_DEVICES /workspace/output/gpu_compute_musa_clean_20260903  # exit 1
env MTHREADS_VISIBLE_DEVICES=all /workspace/output/gpu_compute_musa_clean_20260903 # exit 1
env MTHREADS_VISIBLE_DEVICES=0,1 /workspace/output/gpu_compute_musa_clean_20260903 # exit 1
```

```text
MTHREADS_VISIBLE_DEVICES must be one inherited device, not empty/all
MTHREADS_VISIBLE_DEVICES must be one inherited device, not empty/all
MTHREADS_VISIBLE_DEVICES must identify exactly one inherited device
```

The independent-oracle fault gate rebuilt the unchanged source with
`-DISVTEST_INJECT_MISMATCH`; build exit was 0, run exit was 1, and the first
guarded mismatch was:

```sh
env PATH="/usr/local/musa/musa_toolkits_5.3.0/bin:/usr/local/musa/bin:$PATH" \
  LD_LIBRARY_PATH="/usr/local/musa/lib:/usr/local/musa/musa_toolkits_5.3.0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  MUSA_HOME=/usr/local/musa OMP_NUM_THREADS=2 \
  mcc -x musa --offload-arch=mp_31 -I /usr/local/musa/include \
  -DISVTEST_INJECT_MISMATCH -o /workspace/output/gpu_compute_musa_mismatch \
  isvtest/src/isvtest/workloads/manifests/slurm/gpu_compute_test.cu  # exit 0
/workspace/output/gpu_compute_musa_mismatch                         # exit 1
```

```text
result mismatch at 0: expected -5.00000000, got -4.00000000
```

The no-op negative control rebuilt the source with `-DISVTEST_INJECT_NOOP`.
Build exit was 0, run exit was 1, and all 1024 poison-filled output elements
failed the CPU oracle while the input hash and all four guards remained intact:

```sh
env PATH="/usr/local/musa/musa_toolkits_5.3.0/bin:/usr/local/musa/bin:$PATH" \
  LD_LIBRARY_PATH="/usr/local/musa/lib:/usr/local/musa/musa_toolkits_5.3.0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  MUSA_HOME=/usr/local/musa OMP_NUM_THREADS=2 \
  mcc -x musa --offload-arch=mp_31 -I /usr/local/musa/include \
  -DISVTEST_INJECT_NOOP -o /workspace/output/gpu_compute_musa_noop \
  isvtest/src/isvtest/workloads/manifests/slurm/gpu_compute_test.cu  # exit 0
/workspace/output/gpu_compute_musa_noop                              # exit 1
```

```text
result mismatch at 0: expected -5.00000000, got -7777.75000000
GPU_INPUT_UNCHANGED bytes=4224 hash=8193064256565049464 status=ok
GPU_ORACLE elements=1024 mismatches=1024 status=failed
```

The static/simulated mode matrix executed the real launcher with hermetic MCC
and NVCC shims: storage-only, unset+NVCC CUDA, valid inherited MUSA, missing
MUSA mapping, `all`, multiple mapping, and compiler absence all produced their
specified outcomes.  `bash -n` and `git diff --check` also returned 0.

### Verification contract result

All required gates were executed with no skipped or inconclusive result:

```json
{
  "required": [
    "storage-only-regression",
    "cuda-unset-mapping-regression",
    "dynamic-musa-single-s5000",
    "four-side-canaries",
    "non-answer-poison",
    "no-op-negative-control",
    "complete-1024-oracle",
    "pointer-residency",
    "clean-result-commit"
  ],
  "no_skipped_gate_pass": true,
  "mode-branch-regressions": "PASS",
  "scope-freeze": "PASS",
  "dependency-lock": "PASS",
  "clean-mcc-build": "PASS",
  "real-musa-residency": "PASS",
  "four-side-canaries": "PASS",
  "non-answer-poison": "PASS",
  "no-op-negative-control": "PASS",
  "complete-1024-oracle": "PASS",
  "pointer-residency": "PASS",
  "1024-oracle": "PASS",
  "clean-result-commit": "PASS (this commit)"
}
```

The result commit has this document, the production workload correction, and
its focused regression test as the complete diff; it has the exact required
base as its parent.

## Final bounded route and support matrix

The machine-checkable handoff is
[`manifest.json`](../evidence/musa-gpu-compute-health/manifest.json).  It is
anchored to accepted core base `558003f1fd7db2ce5810b26c0a4c670786379b80` and
records the workload (`a1a53ebacf8b98380e4af6d48a90df5a3a55b3822b74030afdd16f1da825d6c5`),
launcher (`0b5b0f8d59b0ef95826dc22f703739cab4ccb3dcaf5bcf42b5dec6908ef086f8`),
lock/declaration hashes, MCC `5.3.0` (`c9cc8d1c88ad7eb0dc1e203d266b1fe115bbacf1f9706812661eda4bc96621a2`),
MUSA runtime `5.2.0/e239201bac269f414d6a46ead0ce1f6968084960`, image/container,
`mp_31`, and clean result binary hash.  The raw files beside the manifest are
the source-of-record logs; every one is SHA-256 pinned in the manifest.

Only these three routes are accepted.  This is a routing contract, not a
claim that every GPU, image, or scheduler is supported.

| Route | Required inputs | Result and boundary |
| --- | --- | --- |
| `storage-only` | `TEST_COMPUTE=false`; no compiler or mapping required | Storage regression passes; no GPU work is attempted. |
| `cuda-unset-mapping` | `TEST_COMPUTE=true`, mapping unset, NVCC available | CUDA path passes; this does not certify MUSA. |
| `musa-dynamic` | `TEST_COMPUTE=true`, MCC with `--offload-arch=mp_31`, one non-empty scheduler-inherited opaque mapping | MUSA logical device 0 must be `MTT S5000`; missing, `all`, whitespace, or multiple mappings fail closed. |

The complete launcher matrix is **9/9 accepted**: two storage-only cases,
one CUDA case, two valid dynamic-MUSA cases (MCC with and without NVCC also
present), three malformed/ambiguous MUSA mappings, and one no-compiler case.
The first five are expected `PASS`; the latter four are expected
`FAIL_CLOSED` (exit 1).  The matrix is duplicated as JSONL in the raw bundle
and the checker compares every parsed row exactly, so a row cannot be silently
dropped.  The accepted MUSA run reports an independent CPU oracle of
**1024/1024** (`output[i] = input[i] * 3 + 1`) on the observed MTT S5000.

The checker also requires evidence, rather than prose, for all safety gates:
the complete 4224-byte returned input allocation and `memcmp`/hash equality;
four independent 16-element canaries; non-answer output poison; mismatch and
no-op negative controls; device pointer residency for both bases and both
interiors on logical device 0; a checked kernel-launch error followed by
`gpuDeviceSynchronize` before either copy-back; and explicit no-CPU-fallback
and no-skip controls.  Removing any marker, changing a raw hash, or changing a
source assertion fails closed.

Reusable commands must leave the scheduler mapping opaque and inherited.  They
may request one GPU from Slurm, but must not assign a card, export or normalize
`MTHREADS_VISIBLE_DEVICES`, set `CUDA_VISIBLE_DEVICES`, mention a `/dev/mtgpu.*`
node, or add a physical selector.  The offline checker scans every command and
the launcher source for those assignments.

## Periodic refresh procedure

Refresh this evidence at each toolkit/driver/image change and at least once per
quarter.  A refresh is a new documentation descendant; it is not permission to
modify the accepted workload or broaden its support statement.

1. Start from a clean descendant whose parent lineage still contains the
   accepted base.  Record the exact source, dependency, image/container,
   compiler, runtime, target architecture, resource (`OMP_NUM_THREADS=2`), and
   result identities.  Never replace an opaque scheduler value with a card
   number in a command or fixture.
2. Re-run the three routes and all nine matrix rows.  On the assigned S5000,
   retain the MCC `mp_31` build/run output, the 1024/1024 CPU oracle, pointer
   and synchronization lines, all four guards, full returned-input hash, and
   poison/no-op/mismatch and malformed-mapping diagnostics.  Store unchanged
   raw stdout/stderr under `docs/evidence/musa-gpu-compute-health/raw/` and
   update only their SHA-256 entries in the manifest.
3. Commit the refreshed manifest/evidence handoff as one clean descendant of
   the frozen parent recorded in its `lineage.parent_base`.  The refresh
   overlay in this repository freezes the rejected documentation base
   `57ef4f3bf9a558ca7852b772b027a2347638eb02`; future refreshes must replace
   that value with the exact parent commit they are intentionally refreshing.
   The checker resolves both refs locally, so a fabricated SHA, an unrelated
   commit, a tip behind the baseline, a merge, or a grandchild result is
   rejected.  Run the offline gates from the repository root after the commit
   (no network or GPU is needed for these checks):

   ```sh
   python3 scripts/check_musa_gpu_evidence.py \
     --manifest scripts/tests/fixtures/musa_gpu_evidence_refresh/manifest.json \
     --baseline-ref 57ef4f3bf9a558ca7852b772b027a2347638eb02 \
     --current-tip-ref HEAD
   python3 -m pytest scripts/tests/test_musa_gpu_evidence_checker.py -q
   bash -n isvtest/src/isvtest/workloads/manifests/slurm/gpu_node_test.sh
   git diff --check
   git diff --name-only -- ':!docs/guides/musa-gpu-compute-health.md' \
     ':!docs/evidence/musa-gpu-compute-health/**' \
     ':!scripts/check_musa_gpu_evidence.py' \
     ':!scripts/tests/test_musa_gpu_evidence_checker.py' \
     ':!scripts/tests/fixtures/musa_gpu_evidence_refresh/**'
   ```

   The mutation tests intentionally exercise real temporary-repository
   baseline/descendant commits, fake and missing refs, ancestry/merge-base and
   direct-parent drift, dirty/staged/unstaged evidence, untracked artifacts,
   source and runtime drift, route and matrix drift, incomplete output, stale
   raw hashes, guard/input immutability, fallback/skip output, and fixed-card
   commands.  All must fail closed.  The same descendant handoff is checked
   explicitly by the first command above; its output includes each final HEAD
   blob and SHA-256 identity.

4. Review the diff for documentation/tooling-only changes, run the repository
   syntax/static gates, and commit with a DCO sign-off.  If any required raw
   artifact, identity, route, matrix row, or safety marker is unavailable, stop
   with `INCONCLUSIVE`; do not convert missing evidence into a support claim.
