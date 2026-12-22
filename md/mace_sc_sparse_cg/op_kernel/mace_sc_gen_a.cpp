/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "mace_sc_gen_a_impl.inc"
extern "C" __global__ __aicore__ void mace_sc_gen_a(GM_ADDR xt, GM_ADDR z1, GM_ADDR z2, GM_ADDR aT, GM_ADDR workspace,
                                                    GM_ADDR tiling)
{
    (void)workspace;
    mace_symmetric_contraction::MaceScGenAOp op;
    op.Init(xt, z1, z2, aT, tiling);
    op.Process();
}
