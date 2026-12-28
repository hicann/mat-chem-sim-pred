/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define SWG_OPP_BUILD
#include "sliding_window_gather_kernel.h"

extern "C" __global__ __aicore__ void sliding_window_gather(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    if (tilingData.p == 0U) {
        return;
    }
    const uint32_t blkIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
    __gm__ uint32_t* gmXPtr = reinterpret_cast<__gm__ uint32_t*>(x);
    __gm__ uint32_t* gmOutPtr = reinterpret_cast<__gm__ uint32_t*>(out);
    __gm__ int32_t* gmIdxPtr = reinterpret_cast<__gm__ int32_t*>(index);
    AscendC::SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    NsSlidingWindowGather::RunGatherFallback(
        gmXPtr,
        gmOutPtr,
        gmIdxPtr,
        tilingData.c,
        tilingData.p,
        tilingData.win,
        tilingData.stride,
        tilingData.dilation,
        blkIdx,
        tilingData.blockNum);
}
