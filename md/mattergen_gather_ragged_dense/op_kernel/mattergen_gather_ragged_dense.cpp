/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "kernel_operator.h"

// Resource-only formal entry. Public tiling rejects direct graph execution:
// complete semantics require ordered Zero/GatherCopy launches through ACLNN.
extern "C" __global__ __aicore__ void mattergen_gather_ragged_dense(GM_ADDR src, GM_ADDR idSrc, GM_ADDR idEdge,
                                                                    GM_ADDR idSlot, GM_ADDR out, GM_ADDR workspace,
                                                                    GM_ADDR tiling)
{
    (void)src;
    (void)idSrc;
    (void)idEdge;
    (void)idSlot;
    (void)out;
    (void)workspace;
    (void)tiling;
}
