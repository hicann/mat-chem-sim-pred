/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../graph_opp_host.h"

namespace optiling
{
BEGIN_TILING_DATA_DEF(CsrHypergraphAttentionTwoStagePropagateFusedTilingData)
TILING_DATA_FIELD_DEF(uint32_t, nodes);
TILING_DATA_FIELD_DEF(uint32_t, hyperedges);
TILING_DATA_FIELD_DEF(uint32_t, incidences);
TILING_DATA_FIELD_DEF(uint32_t, heads);
TILING_DATA_FIELD_DEF(uint32_t, channels);
TILING_DATA_FIELD_DEF(uint32_t, maxEdgeSize);
TILING_DATA_FIELD_DEF(uint32_t, maxNodeDegree);
TILING_DATA_FIELD_DEF(float, negativeSlope);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(CsrHypergraphAttentionTwoStagePropagateFused, CsrHypergraphAttentionTwoStagePropagateFusedTilingData)
}  // namespace optiling

namespace
{
struct Plan
{
    optiling::CsrHypergraphAttentionTwoStagePropagateFusedTilingData data;
    uint32_t blocks = 1;
    size_t workspace = 0;

    static bool MatchesInputs(const GraphOpp::Shapes& s, int64_t n, int64_t m, int64_t e, int64_t h, int64_t c)
    {
        return s.Matches(0, {m + 1}) && s.Matches(1, {e}) && s.Matches(2, {m}) &&
               s.Matches(3, {n + 1}) && s.Matches(4, {e}) && s.Matches(5, {e}) &&
               s.Matches(6, {n}) && s.Matches(7, {n, h, c}) && s.Matches(8, {e, h});
    }

    bool Prepare(const GraphOpp::Shapes& s, const gert::RuntimeAttrs* attrs, gert::Shape& out)
    {
        if (!attrs) return false;
        const auto* negativeSlope = attrs->GetAttrPointer<float>(0);
        if (!GraphOpp::ValidNegativeSlope(negativeSlope)) return false;
        const auto n = s.Dim(7, 0);
        const auto h = s.Dim(7, 1);
        const auto c = s.Dim(7, 2);
        const auto e = s.Dim(1, 0);
        const auto m = s.Dim(2, 0);
        const auto* edgeSize = attrs->GetAttrPointer<int64_t>(1);
        const auto* nodeDegree = attrs->GetAttrPointer<int64_t>(2);
        if (!edgeSize || !nodeDegree || !GraphOpp::ValidAttentionBound(*edgeSize, m, e) ||
            !GraphOpp::ValidAttentionBound(*nodeDegree, n, e)) return false;
        if (n >= INT32_MAX || m >= INT32_MAX || c <= 0 || c > 32 || h <= 0 || h > 4) return false;
        if (!MatchesInputs(s, n, m, e, h, c)) return false;
        GraphOpp::SetShape(out, {n, h, c});
        // One block executes all stages in order; no cross-core dependency remains.
        const size_t edgeBytes = static_cast<size_t>(m) * h * c * sizeof(float);
        workspace = ((edgeBytes + 31) / 32) * 32 + static_cast<size_t>(e) * h * sizeof(float);
        data.set_nodes(n);
        data.set_hyperedges(m);
        data.set_incidences(e);
        data.set_heads(h);
        data.set_channels(c);
        data.set_maxEdgeSize(static_cast<uint32_t>(*edgeSize));
        data.set_maxNodeDegree(static_cast<uint32_t>(*nodeDegree));
        data.set_negativeSlope(*negativeSlope);
        return true;
    }
};
using GraphAdapter = GraphOpp::Adapter<Plan, 9, 2>;
}  // namespace

#define GRAPH_OPP
#include "csr_hypergraph_attention_two_stage_propagate_fused_def.h"
