#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -eu

compiler_name=$(basename "$0")
printf '%s mapping=%s args=%s\n' "$compiler_name" "${MTHREADS_VISIBLE_DEVICES-}" "$*" >> "${GPU_NODE_TEST_TRACE:?}"

output=''
while [ "$#" -gt 0 ]; do
    if [ "$1" = "-o" ]; then
        output=$2
        shift 2
    else
        shift
    fi
done

case "$compiler_name" in
    mcc) runner="${GPU_NODE_TEST_RUNNER_DIR:?}/fake_gpu_runner_musa.sh" ;;
    nvcc) runner="${GPU_NODE_TEST_RUNNER_DIR:?}/fake_gpu_runner_cuda.sh" ;;
    *) exit 2 ;;
esac

ln -s "$runner" "$output"
