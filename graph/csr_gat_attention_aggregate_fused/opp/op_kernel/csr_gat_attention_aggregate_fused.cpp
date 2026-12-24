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
#include "csr_gat_attention_aggregate_fused_kernel.h"

extern "C" __global__ __aicore__ void csr_gat_attention_aggregate_fused(
    GM_ADDR rowPtr, GM_ADDR sourceIndex, GM_ADDR projected, GM_ADDR attentionSource,
    GM_ADDR attentionTarget, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    CsrGatAttentionAggregateFusedKernel op;
    op.Init(rowPtr, sourceIndex, projected, attentionSource, attentionTarget, output,
            reinterpret_cast<const __gm__ AttentionFusedTiling*>(tiling));
    op.Process();
}
