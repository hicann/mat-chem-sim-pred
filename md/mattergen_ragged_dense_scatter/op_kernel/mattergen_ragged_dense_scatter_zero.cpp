/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "mattergen_ragged_dense_scatter_zero_impl.h"
#include "mattergen_ragged_dense_scatter_zero_tiling.h"

extern "C" __global__ __aicore__ void mattergen_ragged_dense_scatter_zero(GM_ADDR src, GM_ADDR idEdge, GM_ADDR idSlot,
                                                                          GM_ADDR out, GM_ADDR flat, GM_ADDR workspace,
                                                                          GM_ADDR tiling)
{
    (void)src;
    (void)workspace;
    const __gm__ MattergenRaggedDenseScatterZeroKernelTiling* tilingData =
        reinterpret_cast<const __gm__ MattergenRaggedDenseScatterZeroKernelTiling*>(tiling);
    mattergen_rds_detail::ZeroOp op;
    op.InitZero(out, tilingData->numWords, tilingData->wordsPerCore, tilingData->tailU16, tilingData->zeroBlocks);
    op.InitFlat(idEdge, idSlot, flat, tilingData->numRows, tilingData->kmax, tilingData->flatBlocks,
                tilingData->rowsPerCore);
    op.ProcessZero();
    op.ProcessFlat();
}
