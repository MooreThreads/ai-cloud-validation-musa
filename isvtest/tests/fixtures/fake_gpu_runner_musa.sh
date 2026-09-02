#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

printf '%s\n' 'GPU_DEVICE runtime=MUSA count=1 name=MTT S5000'
printf '%s\n' 'GPU_COMPUTE_OK runtime=MUSA elements=1024'
