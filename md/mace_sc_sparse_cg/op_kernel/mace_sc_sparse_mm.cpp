/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../common/mace_sc_sparse_mm_impl.inc"
extern "C" __global__ __aicore__ void mace_sc_sparse_mm(GM_ADDR aT, GM_ADDR xtm, GM_ADDR tabJ, GM_ADDR tabV,
                                                        GM_ADDR tabW, GM_ADDR tabVal, GM_ADDR out2, GM_ADDR workspace,
                                                        GM_ADDR tiling)
{
    (void)workspace;
    mace_sc_sparse_cg::MaceScSparseMmOp op;
    op.Init(aT, xtm, out2, tabJ, tabV, tabW, tabVal, tiling);
    op.Process();
}
