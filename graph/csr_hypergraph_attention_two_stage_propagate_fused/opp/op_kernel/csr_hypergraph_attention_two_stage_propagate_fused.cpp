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
#include "csr_hypergraph_attention_two_stage_propagate_fused_kernel.h"

extern "C" __global__ __aicore__ void csr_hypergraph_attention_two_stage_propagate_fused(
    GM_ADDR edgeRowPtr, GM_ADDR nodeIndex, GM_ADDR edgeScale, GM_ADDR nodeRowPtr,
    GM_ADDR edgeIndex, GM_ADDR incidencePosition, GM_ADDR nodeScale, GM_ADDR features,
    GM_ADDR attentionLogits, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    const auto* t = reinterpret_cast<const __gm__ CsrHypergraphAttentionTwoStagePropagateFusedTiling*>(tiling);
    const uint64_t edgeBytes = static_cast<uint64_t>(t->hyperedges) * t->heads * t->channels * sizeof(float);
    GM_ADDR edgeFeatures = GetUserWorkspace(workspace);
    GM_ADDR normalized = edgeFeatures + ((edgeBytes + 31U) / 32U) * 32U;
    {
        HyperedgeAttentionAggregateKernel<DTYPE_FEATURES> edge;
        edge.Init(edgeRowPtr, nodeIndex, edgeScale, features, attentionLogits, normalized, edgeFeatures, t);
        edge.Process();
        pipe_barrier(PIPE_ALL);
    }
    NodeAttentionAggregateKernel<DTYPE_FEATURES> node;
    node.Init(nodeRowPtr, edgeIndex, incidencePosition, nodeScale, normalized, edgeFeatures, output, t);
    node.Process();
}
