/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include "kernel_operator.h"
#ifndef RADIAL_BASIS_BATCH_OPP
#include "radial_basis_batch_tiling.h"
#endif

#include "rbf_single_tile.h"
#include "rbf_pipe8.h"
#include "rbf_fallback.h"

namespace rbf_dispatch
{
template <typename Tiling>
__aicore__ inline void Run(GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, const Tiling& data)
{
    using namespace rbf_interleaved_v53e;
    if (data.kind == 1U)
    {
        K_SingleTileF16(d, idx, rbf, data.descOrSlice, data.rLo, data.rHi, data.yMul, data.qMul);
    }
    else if (data.kind == 2U)
    {
        K_SingleTileF32Narrow(d, idx, rbf, data.descOrSlice, data.rLo, data.rHi, data.yMul, data.qMul);
    }
    else if (data.kind == 3U)
    {
        K_SingleTileF32Wide(d, idx, rbf, data.descOrSlice, data.rLo, data.rHi, data.yMul, data.qMul);
    }
    else if (data.kind == 4U)
    {
        K_Pipelined8F32(d, idx, rbf, data.descOrSlice, data.rLo, data.rHi, data.yMul, data.qMul);
    }
    else
    {
        K_UniversalFallback(d, idx, rbf, data.totalN, data.descOrSlice, data.nb, data.order, data.isFp16,
                            data.rLo, data.rHi, data.yMul, data.qMul);
    }
}
}  // namespace rbf_dispatch

#ifndef RADIAL_BASIS_BATCH_OPP
extern "C" __global__ __aicore__ void radial_basis_batch_kernel(
    GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, RadialBasisBatchTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    rbf_dispatch::Run(d, idx, rbf, tiling);
}
#endif
