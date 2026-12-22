/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../common/mace_sma_bwd_sender_impl.inc"

extern "C" __global__ __aicore__ void mace_sma_bwd_sender(GM_ADDR gxe, GM_ADDR sndOffsets, GM_ADDR sndE,
                                                          GM_ADDR gradNodeFeats, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    mace_sma_bwd_detail::MaceSmaBwdSenderOp op;
    op.Init(gxe, gradNodeFeats, sndOffsets, sndE, tiling);
    op.Run();
}
