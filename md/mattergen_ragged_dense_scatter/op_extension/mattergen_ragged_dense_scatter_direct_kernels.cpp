/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../op_kernel/mattergen_ragged_dense_scatter_copy_impl.h"
#include "../op_kernel/mattergen_ragged_dense_scatter_zero_impl.h"

// Torch-only direct-launch entries. The formal OPP build does not compile this file.
extern "C" __global__ __vector__ void mattergen_ragged_dense_scatter_zero_direct(GM_ADDR out, uint64_t numWords,
                                                                                 uint64_t wordsPerCore,
                                                                                 uint32_t tailU16, uint32_t zeroBlocks)
{
    mattergen_rds_detail::ZeroOp op;
    op.InitZero(out, numWords, wordsPerCore, tailU16, zeroBlocks);
    op.ProcessZero();
}

extern "C" __global__ __vector__ void mattergen_ragged_dense_scatter_copy_direct(GM_ADDR src, GM_ADDR idEdge,
                                                                                 GM_ADDR idSlot, GM_ADDR out,
                                                                                 uint32_t numRows, uint64_t outputRows,
                                                                                 uint32_t kmax, uint32_t numCols,
                                                                                 uint32_t rowsPerCore, uint32_t dtype)
{
    mattergen_rds_detail::RunCopy(dtype, src, idEdge, idSlot, nullptr, out, numRows, outputRows, kmax, numCols,
                                  rowsPerCore, false);
}
