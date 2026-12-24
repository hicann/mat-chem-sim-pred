/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define GEOMETRY_OPP
#include "dimenet_triplet_enumerate_fused_kernel.h"

extern "C" __global__ __aicore__ void dime_net_triplet_enumerate_fused(
    GM_ADDR row_ptr, GM_ADDR source_index, GM_ADDR idx_i, GM_ADDR idx_j, GM_ADDR idx_k,
    GM_ADDR idx_kj, GM_ADDR idx_ji, GM_ADDR counts, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(data, tiling);
    DimeNetTripletEnumerateFusedKernel op;
    op.Init(row_ptr, source_index, idx_i, idx_j, idx_k, idx_kj, idx_ji, counts,
            data.nodes, data.edges, data.capacity);
    op.Process();
}
