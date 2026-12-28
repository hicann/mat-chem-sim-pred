/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "lib/matmul_intf.h"
#define ME_MP_OPP_ENTRY
#include "mesh_edge_message_passing_kernel.h"

extern "C" __global__ __aicore__ void mesh_edge_message_passing(
    GM_ADDR node, GM_ADDR edge_index, GM_ADDR edge_attr,
    GM_ADDR we, GM_ADDR be, GM_ADDR wn, GM_ADDR bn,
    GM_ADDR node_out, GM_ADDR edge_out, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA(tilingData, tiling);
    me_mp_dev::MeExecArgs args{};
    args.gmNode = node;
    args.gmEi = edge_index;
    args.gmEa = edge_attr;
    args.gmWe = we;
    args.gmBe = be;
    args.gmWn = wn;
    args.gmBn = bn;
    args.gmNout = node_out;
    args.gmEout = edge_out;
    args.numNodes = tilingData.numNodes;
    args.numEdges = tilingData.numEdges;
    args.dimN = tilingData.dimN;
    args.dimE = tilingData.dimE;
    args.actMode = tilingData.actMode;
    args.useRes = tilingData.useRes;
    args.blkId = static_cast<int32_t>(get_block_idx());
    args.numAic = static_cast<int32_t>(get_block_num());
    me_mp_dev::MeDispatchAll(args, tilingData.routePath, tilingData.subMode);
}
