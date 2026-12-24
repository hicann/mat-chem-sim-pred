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
#include "csr_point_transformer_attention_aggregate_fused_kernel.h"

extern "C" __global__ __aicore__ void csr_point_transformer_attention_aggregate_fused(
    GM_ADDR rowPtr, GM_ADDR sourceIndex, GM_ADDR alphaSource, GM_ADDR alphaTarget,
    GM_ADDR value, GM_ADDR delta, GM_ADDR output, GM_ADDR workspace,
    GM_ADDR tiling)
{
    (void)workspace;
    CsrPointTransformerAttentionAggregateFusedKernel<DTYPE_ALPHA_SOURCE> op;
    op.Init(rowPtr, sourceIndex, alphaSource, alphaTarget, value, delta, output,
            reinterpret_cast<const __gm__ CsrPointTransformerAttentionAggregateFusedTiling*>(tiling));
    op.Process();
}
