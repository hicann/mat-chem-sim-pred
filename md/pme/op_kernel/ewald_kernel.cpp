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
 * ewald_kernel.cpp
 *
 * Ascend C kernel entry point for Ewald reciprocal sum.
 *
 * Entry point: ewald_reciprocal(EwaldForceArgs args)
 * The args struct is passed by value (auto-gen host_stub handles encoding).
 */

#define EWALD_DEVICE 1
#include "kernel_operator.h"
#include "ewald_types.h"
#include "ewald_recip.h"

using namespace AscendC;

// ============================================================
// Kernel entry point — takes EwaldForceArgs by value
// ============================================================
extern "C" __global__ __aicore__ void ewald_reciprocal(EwaldForceArgs args) {
    EwaldRecipKernel kernel;
    kernel.Process(args.config, args.gm, args.tile_start, args.tile_end);
}
