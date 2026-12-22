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

// Resource anchor for the public OpType. The public ACLNN entry points launch the
// three verified phase operators below; this translation unit is not a fused kernel.
extern "C" __global__ __aicore__ void mace_sc_sparse_cg(GM_ADDR x, GM_ADDR xt, GM_ADDR xtm, GM_ADDR z1, GM_ADDR z2,
                                                        GM_ADDR z3, GM_ADDR u1, GM_ADDR tabJ, GM_ADDR tabV,
                                                        GM_ADDR tabW, GM_ADDR tabVal, GM_ADDR out, GM_ADDR workspace,
                                                        GM_ADDR tiling)
{
    (void)x;
    (void)xt;
    (void)xtm;
    (void)z1;
    (void)z2;
    (void)z3;
    (void)u1;
    (void)tabJ;
    (void)tabV;
    (void)tabW;
    (void)tabVal;
    (void)out;
    (void)workspace;
    (void)tiling;
}
