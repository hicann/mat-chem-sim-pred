/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#define GRAPH_OPP
#include "csr_signed_cross_mean_pack_fused_kernel.h"

extern "C" __global__ __aicore__ void csr_signed_cross_mean_pack_fused(
    GM_ADDR positiveRowPtr, GM_ADDR positiveSourceIndex, GM_ADDR negativeRowPtr, GM_ADDR negativeSourceIndex,
    GM_ADDR features, GM_ADDR positiveInverseDegree, GM_ADDR negativeInverseDegree, GM_ADDR output,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    Kernel op;
    op.Init(positiveRowPtr, positiveSourceIndex, negativeRowPtr, negativeSourceIndex, features, positiveInverseDegree,
            negativeInverseDegree, output, reinterpret_cast<const __gm__ Tiling*>(tiling));
    op.Process();
}
