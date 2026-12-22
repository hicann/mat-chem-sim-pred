/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Torch-only direct-launch entries. This file intentionally lives outside op_kernel so
// the formal OPC build sees only the single MaceSmaBwd entry.
#include "../../common/mace_sma_bwd_sender_impl.inc"
#include "../op_kernel/mace_sma_bwd_edge_impl.inc"

__global__ __vector__ void mace_sma_bwd_edge_kernel(GM_ADDR gradOut, GM_ADDR nodeFeats, GM_ADDR edgeAttrs,
                                                    GM_ADDR tpWeights, GM_ADDR gradW, GM_ADDR gxe, GM_ADDR gradY,
                                                    GM_ADDR offsets, GM_ADDR csrE, GM_ADDR csrSnd, GM_ADDR tiling,
                                                    GM_ADDR invPerm)
{
    mace_sma_bwd_detail::MaceSmaBwdEdgeOp op;
    op.Init(gradOut, nodeFeats, edgeAttrs, tpWeights, gradW, gxe, gradY, offsets, csrE, csrSnd, tiling, invPerm);
    op.Run();
}

__global__ __vector__ void mace_sma_bwd_sender_kernel(GM_ADDR gxe, GM_ADDR gradNodeFeats, GM_ADDR sndOffsets,
                                                      GM_ADDR sndE, GM_ADDR tiling)
{
    mace_sma_bwd_detail::MaceSmaBwdSenderOp op;
    op.Init(gxe, gradNodeFeats, sndOffsets, sndE, tiling);
    op.Run();
}
