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

// Resource-only formal entry. MaceScBwdTiling rejects direct graph execution because one
// formal kernel cannot express the ordered Prepare/A/B graph implemented by the ACLNN API.
extern "C" __global__ __aicore__ void mace_sc_bwd(GM_ADDR gradOut, GM_ADDR x, GM_ADDR z1, GM_ADDR z2, GM_ADDR z3,
                                                  GM_ADDR u1, GM_ADDR tabJ, GM_ADDR tabP, GM_ADDR tabV, GM_ADDR tab2K,
                                                  GM_ADDR tab2P, GM_ADDR tab2V, GM_ADDR gxt, GM_ADDR workspace,
                                                  GM_ADDR tiling)
{
    (void)gradOut;
    (void)x;
    (void)z1;
    (void)z2;
    (void)z3;
    (void)u1;
    (void)tabJ;
    (void)tabP;
    (void)tabV;
    (void)tab2K;
    (void)tab2P;
    (void)tab2V;
    (void)gxt;
    (void)workspace;
    (void)tiling;
}
