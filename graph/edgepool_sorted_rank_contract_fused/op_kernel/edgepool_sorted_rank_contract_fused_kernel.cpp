/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "edgepool_sorted_rank_contract_fused_impl.h"

extern "C" __global__ __aicore__ void edgepool_sorted_rank_contract_fused_kernel(
    GM_ADDR order, GM_ADDR edgeIndex, GM_ADDR score, GM_ADDR cluster, GM_ADDR selectedEdge, GM_ADDR clusterScore,
    GM_ADDR counts, GM_ADDR workspace, EdgepoolSortedRankContractTiling tiling)
{
    (void)workspace;
    EdgepoolSortedRankContractKernel kernel;
    kernel.Init(order, edgeIndex, score, cluster, selectedEdge, clusterScore, counts, tiling);
    kernel.Process();
}
