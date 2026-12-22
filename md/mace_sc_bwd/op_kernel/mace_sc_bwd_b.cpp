/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../common/mace_sc_b_impl.inc"
#include "../../common/mace_sc_bwd_tiling.h"
extern "C" __global__ __aicore__ void mace_sc_bwd_b(GM_ADDR xtm, GM_ADDR z1t, GM_ADDR z2t, GM_ADDR go, GM_ADDR z3,
                                                    GM_ADDR u1, GM_ADDR t2, GM_ADDR t3, GM_ADDR tabJ, GM_ADDR tabP,
                                                    GM_ADDR tabV, GM_ADDR tab2K, GM_ADDR tab2P, GM_ADDR tab2V,
                                                    GM_ADDR gxt, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    mace_sc_bwd_detail::MaceScBOp op;
    op.Init(xtm, z1t, z2t, go, z3, u1, t2, t3, gxt, tabJ, tabP, tabV, tab2K, tab2P, tab2V, tiling);
    op.Process();
}
