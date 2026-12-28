/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Torch-only direct launch entries; formal OPP sees only op_kernel entries.
#include "../op_kernel/mattergen_gather_ragged_dense_impl.h"

extern "C" __global__ __vector__ void mattergen_grd_zero_kernel(GM_ADDR out, GM_ADDR idEdge, GM_ADDR idSlot,
                                                                GM_ADDR flat, uint32_t numWords,
                                                                uint32_t zeroWordsPerCore, uint32_t zeroBlockNum,
                                                                uint32_t numRows, uint32_t kmax, uint32_t rowsPerCore,
                                                                uint32_t copyBlockNum)
{
    if (numWords == 0U)
    {
        return;
    }
    AscendC::TPipe pipe;
    mattergen_grd_detail::ZeroOp op(&pipe);
    op.InitZero(out, numWords, zeroWordsPerCore, zeroBlockNum);
    op.InitFlat(idEdge, idSlot, flat, numRows, kmax, copyBlockNum, rowsPerCore);
    op.ProcessZero();
    op.ProcessFlat();
}

extern "C" __global__ __vector__ void mattergen_grd_copy_kernel(GM_ADDR src, GM_ADDR idSrc, GM_ADDR flat, GM_ADDR out,
                                                                uint32_t numRows, uint32_t numEdges, uint32_t kmax,
                                                                uint32_t numCols, uint32_t rowsPerCore,
                                                                uint32_t blockNum)
{
    if (numRows == 0U || numEdges == 0U || kmax == 0U)
    {
        return;
    }
    AscendC::TPipe pipe;
    mattergen_grd_detail::GatherCopyOp op(&pipe);
    op.Init(src, idSrc, flat, out, numRows, numEdges, kmax, numCols, rowsPerCore, blockNum);
    op.Process();
}
