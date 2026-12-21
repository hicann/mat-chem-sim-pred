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

extern "C" __global__ __vector__ void mace_pbc_radius_nl_mask_kernel(GM_ADDR positions, GM_ADDR ptr, GM_ADDR cell,
                                                                     GM_ADDR shifts, GM_ADDR mask, GM_ADDR rowCounts,
                                                                     GM_ADDR rowGraph, GM_ADDR tiling)
{
    AscendC::TPipe pipe;
    mace_pbc_radius_neighbor_list_detail::MacePbcNlMaskOp op;
    op.Init(positions, ptr, cell, shifts, mask, rowCounts, rowGraph,
            reinterpret_cast<__gm__ MacePbcNlKernelTiling*>(tiling));
    op.Process();
}

extern "C" __global__ __vector__ void mace_pbc_radius_nl_emit_kernel(GM_ADDR ptr, GM_ADDR shifts, GM_ADDR mask,
                                                                     GM_ADDR rowCounts, GM_ADDR rowGraph,
                                                                     GM_ADDR edgeIndex, GM_ADDR unitShifts,
                                                                     GM_ADDR numEdgesPerGraph, GM_ADDR numEdgesTotal,
                                                                     GM_ADDR tiling, GM_ADDR sidScratch)
{
    AscendC::TPipe pipe;
    mace_pbc_radius_neighbor_list_detail::MacePbcNlEmitOp op;
    op.Init(ptr, shifts, mask, rowCounts, rowGraph, edgeIndex, unitShifts, numEdgesPerGraph, numEdgesTotal,
            reinterpret_cast<__gm__ MacePbcNlKernelTiling*>(tiling), sidScratch);
    op.Process();
}

extern "C" __global__ __vector__ void mace_pbc_radius_nl_expand_kernel(GM_ADDR unitShifts, GM_ADDR numEdgesTotal,
                                                                       GM_ADDR shifts, GM_ADDR sidScratch,
                                                                       GM_ADDR tiling)
{
    AscendC::TPipe pipe;
    mace_pbc_radius_neighbor_list_detail::ExpandEdges(unitShifts, numEdgesTotal, shifts, sidScratch, tiling);
}
