#!/bin/bash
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

# GPU node test script for SlurmNodeJobExecution
# Tests: GPU access, storage write/read, optional GPU compute
#
# Variables:
#   STORAGE_PATH - Path for storage test (default: /tmp)
#   TEST_COMPUTE - "true" to run GPU compute test (default: true)

STORAGE_PATH="${STORAGE_PATH:-/tmp}"
TEST_COMPUTE="${TEST_COMPUTE:-true}"

# Report hostname
hostname

# Storage test
TESTFILE="${STORAGE_PATH}/.isvtest_node_$$"
if echo isvtest > "$TESTFILE" && cat "$TESTFILE" >/dev/null && rm -f "$TESTFILE"; then
    echo "STORAGE_OK"
else
    echo "STORAGE_FAILED: write/read/remove test failed at ${STORAGE_PATH}"
fi

# GPU compute test (optional)
if [ "$TEST_COMPUTE" = "true" ]; then
    echo "COMPUTE_START"
    COMPUTE_STATUS=0

    # Prefer MUSA when available.  Some images keep mcc under the versioned
    # toolkit directory instead of adding it to PATH, so resolve that layout
    # explicitly before considering the CUDA-compatible path.
    MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
    MCC=""
    if command -v mcc >/dev/null 2>&1; then
        MCC="$(command -v mcc)"
    elif [ -x "$MUSA_HOME/bin/mcc" ]; then
        MCC="$MUSA_HOME/bin/mcc"
    else
        for candidate in "$MUSA_HOME"/musa_toolkits_*/bin/mcc; do
            if [ -x "$candidate" ]; then
                MCC="$candidate"
                break
            fi
        done
    fi

    NVCC=""
    if command -v nvcc >/dev/null 2>&1; then
        NVCC="$(command -v nvcc)"
    fi

    # A scheduler mapping identifies a MUSA allocation when MCC is available.
    # Without a mapping, retain the CUDA/NVIDIA path whenever NVCC is present;
    # this keeps CUDA hosts usable even when the MUSA toolkit is also installed.
    # MCC-only hosts still select MUSA and are checked for the mapping below.
    COMPUTE_RUNTIME=""
    if [ -n "$MCC" ] && [ -n "${MTHREADS_VISIBLE_DEVICES-}" ]; then
        COMPUTE_RUNTIME="MUSA"
    elif [ -n "$NVCC" ]; then
        COMPUTE_RUNTIME="CUDA"
    elif [ -n "$MCC" ]; then
        COMPUTE_RUNTIME="MUSA"
    fi

    if [ "$COMPUTE_RUNTIME" = "MUSA" ]; then
        # The scheduler/device plugin owns this opaque mapping.  Require it
        # only after selecting the MUSA branch; never set or normalize it.
        VISIBLE_DEVICES="${MTHREADS_VISIBLE_DEVICES-}"
        if [ -z "$VISIBLE_DEVICES" ] || [ "${VISIBLE_DEVICES,,}" = "all" ] ||
           [[ "$VISIBLE_DEVICES" =~ [[:space:],] ]]; then
            echo "GPU_COMPUTE_FAILED: scheduler must expose exactly one inherited device" >&2
            exit 1
        fi

        # Compile and run the MUSA test for the target architecture.  Do not
        # silently replace a failed device test with a host/diagnostic check.
        if [ -d "$MUSA_HOME/lib" ]; then
            export LD_LIBRARY_PATH="$MUSA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        fi
        GPU_TMPDIR="${TMPDIR:-/tmp}"
        GPU_SRC="${GPU_TMPDIR}/gpu_test_$$.cu"
        GPU_BIN="${GPU_TMPDIR}/gpu_test_$$"

        cat > "$GPU_SRC" << 'MUSA_EOF'
{{GPU_COMPUTE_SOURCE}}
MUSA_EOF

        MUSA_ARCH="${MUSA_ARCH:-mp_31}"
        MUSA_INCLUDE=()
        if [ -n "${MUSA_HOME:-}" ] && [ -d "$MUSA_HOME/include" ]; then
            MUSA_INCLUDE=(-I "$MUSA_HOME/include")
        fi
        if "$MCC" -x musa --offload-arch="$MUSA_ARCH" "${MUSA_INCLUDE[@]}" \
            -o "$GPU_BIN" "$GPU_SRC" \
            && "$GPU_BIN"; then
            :  # Success - GPU_COMPUTE_OK printed by program
        else
            echo "GPU_COMPUTE_FAILED"
            COMPUTE_STATUS=1
        fi
        rm -f "$GPU_SRC" "$GPU_BIN"

    elif [ "$COMPUTE_RUNTIME" = "CUDA" ]; then
        # Compile and run the CUDA-compatible path.
        CUDA_TMPDIR="${TMPDIR:-/tmp}"
        CUDA_SRC="${CUDA_TMPDIR}/gpu_test_$$.cu"
        CUDA_BIN="${CUDA_TMPDIR}/gpu_test_$$"

        cat > "$CUDA_SRC" << 'CUDA_EOF'
{{GPU_COMPUTE_SOURCE}}
CUDA_EOF

        if "$NVCC" -o "$CUDA_BIN" "$CUDA_SRC" -lcudart 2>/dev/null && "$CUDA_BIN"; then
            :  # Success - GPU_COMPUTE_OK printed by program
        else
            echo "GPU_COMPUTE_FAILED"
            COMPUTE_STATUS=1
        fi
        rm -f "$CUDA_SRC" "$CUDA_BIN"

    else
        echo "GPU_COMPUTE_FAILED: neither mcc nor nvcc is available"
        COMPUTE_STATUS=1
    fi

    echo "COMPUTE_END"
    exit "$COMPUTE_STATUS"
fi
