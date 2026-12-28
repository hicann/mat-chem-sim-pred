/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define QIJI_NL_OPP_ENTRY
#include "lib/matmul_intf.h"
#include "neighbor_list_pbc_fixed_k_kernel.h"

extern "C" __global__ __aicore__ void neighbor_list_pbc_fixed_k(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num,
    GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA(tilingData, tiling);
    qiji_nl_pbc::NlDispatchArgs args;
    args.pos = reinterpret_cast<__gm__ const float*>(pos);
    args.box = reinterpret_cast<__gm__ const float*>(box);
    args.idx = reinterpret_cast<__gm__ int32_t*>(idx);
    args.dist = reinterpret_cast<__gm__ float*>(dist);
    args.num = reinterpret_cast<__gm__ int32_t*>(num);
    args.workspace = reinterpret_cast<__gm__ uint32_t*>(workspace);
    args.num_batches = tilingData.numBatches;
    args.num_atoms = tilingData.numAtoms;
    args.top_k = tilingData.topK;
    args.r_cut = tilingData.rCut;
    args.grid_chunks = tilingData.gridChunks;
    args.regime = tilingData.regime;
    qiji_nl_pbc::ExecuteNlPbcDispatch(args);
}
