/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mace_sma_bwd_edge_impl.inc"

extern "C" __global__ __aicore__ void mace_sma_bwd(GM_ADDR gradOut, GM_ADDR nodeFeats, GM_ADDR edgeAttrs,
                                                   GM_ADDR tpWeights, GM_ADDR offsets, GM_ADDR csrE, GM_ADDR csrSnd,
                                                   GM_ADDR sndOffsets, GM_ADDR sndE, GM_ADDR invPerm,
                                                   GM_ADDR gradNodeFeats, GM_ADDR gradW, GM_ADDR gradY,
                                                   GM_ADDR workspace, GM_ADDR tiling)
{
    (void)sndOffsets;
    (void)sndE;
    (void)gradNodeFeats;
    mace_sma_bwd_detail::MaceSmaBwdEdgeOp op;
    op.Init(gradOut, nodeFeats, edgeAttrs, tpWeights, gradW, workspace, gradY, offsets, csrE, csrSnd, tiling, invPerm);
    op.Run();
}
