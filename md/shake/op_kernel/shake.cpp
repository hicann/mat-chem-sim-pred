/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * shake.cpp
 *
 * SHAKE iteration kernel — Ascend C entry point
 *
 * IMPORTANT: SHAKE_DEVICE must be defined before including shake_types.h
 * to ensure uint64_t layout is used on device side.
 */
#define SHAKE_DEVICE 1
#include "shake_types.h"

#include "kernel_operator.h"
#include "shake_kernel.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void shake_iteration(ShakeIterationArgs args) {
    int32_t bidx = block_idx;
    SHAKEIterationKernel kernel;
    kernel.Process(args, bidx);
}
