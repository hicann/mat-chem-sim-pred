/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../common/mace_pbc_radius_neighbor_list_impl.inc"

namespace
{
__aicore__ inline uint64_t PbcAlign32(uint64_t value) { return (value + 31U) / 32U * 32U; }
}  // namespace

extern "C" __global__ __aicore__ void mace_pbc_radius_neighbor_list(GM_ADDR positions, GM_ADDR ptr, GM_ADDR cell,
                                                                    GM_ADDR shifts, GM_ADDR edgeIndex,
                                                                    GM_ADDR unitShifts, GM_ADDR numEdgesPerGraph,
                                                                    GM_ADDR numEdgesTotal, GM_ADDR workspace,
                                                                    GM_ADDR tiling)
{
    const __gm__ MacePbcNlKernelTiling* td = reinterpret_cast<const __gm__ MacePbcNlKernelTiling*>(tiling);
    const uint64_t maskBytes = static_cast<uint64_t>(td->nTotal) * td->numShifts * (td->tileJ / 8U);
    GM_ADDR mask = workspace;
    GM_ADDR rowCounts = workspace + maskBytes;
    GM_ADDR rowGraph = rowCounts + PbcAlign32(static_cast<uint64_t>(td->nTotal) * sizeof(int32_t));
    GM_ADDR sidScratch = rowGraph + PbcAlign32(static_cast<uint64_t>(td->nTotal) * sizeof(int32_t));

    {
        mace_pbc_radius_neighbor_list_detail::MacePbcNlMaskOp op;
        op.Init(positions, ptr, cell, shifts, mask, rowCounts, rowGraph, td);
        op.Process();
    }
    AscendC::SyncAll();
    {
        mace_pbc_radius_neighbor_list_detail::MacePbcNlEmitOp op;
        op.Init(ptr, shifts, mask, rowCounts, rowGraph, edgeIndex, unitShifts, numEdgesPerGraph, numEdgesTotal, td,
                sidScratch);
        op.Process();
    }
    AscendC::SyncAll();
    mace_pbc_radius_neighbor_list_detail::ExpandEdges(unitShifts, numEdgesTotal, shifts, sidScratch, tiling);
}
