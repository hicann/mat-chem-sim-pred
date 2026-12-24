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
BEGIN_TILING_DATA_DEF(CsrTransformerDotAttentionAggregateFusedTilingData)
TILING_DATA_FIELD_DEF(uint32_t, nodes);
TILING_DATA_FIELD_DEF(uint32_t, edges);
TILING_DATA_FIELD_DEF(uint32_t, heads);
TILING_DATA_FIELD_DEF(uint32_t, channels);
TILING_DATA_FIELD_DEF(uint32_t, coreNum);
TILING_DATA_FIELD_DEF(uint32_t, maxSegmentSize);
TILING_DATA_FIELD_DEF(float, parameter);
TILING_DATA_FIELD_DEF(uint32_t, reserved);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(CsrTransformerDotAttentionAggregateFused, CsrTransformerDotAttentionAggregateFusedTilingData)
}  // namespace optiling

namespace
{
struct Plan
{
    optiling::CsrTransformerDotAttentionAggregateFusedTilingData data;
    uint32_t blocks = 1;
    size_t workspace = 0;

    bool Prepare(const GraphOpp::Shapes& s, const gert::RuntimeAttrs*, gert::Shape& out)
    {
        const auto n = s.Dim(2, 0);
        const auto h = s.Dim(2, 1);
        const auto c = s.Dim(2, 2);
        const auto e = s.Dim(1, 0);
        if (n <= 0 || n >= INT32_MAX || c <= 0 || c > 32 || e <= 0 || h <= 0 || h > 8) return false;
        if (!s.Matches(0, {n + 1}) ||
            !s.Matches(1, {e}) ||
            !s.Matches(2, {n, h, c}) ||
            !s.Matches(3, {n, h, c}) ||
            !s.Matches(4, {n, h, c})) return false;
        GraphOpp::SetShape(out, {n, h, c});
        blocks = std::min<int64_t>(40, n);
        data.set_nodes(n);
        data.set_edges(e);
        data.set_heads(h);
        data.set_channels(c);
        data.set_coreNum(blocks);
        data.set_maxSegmentSize(256);
        data.set_parameter(1.0F / std::sqrt(static_cast<float>(c)));
        data.set_reserved(0);
        return true;
    }
};
using GraphAdapter = GraphOpp::Adapter<Plan, 5, 2>;
}  // namespace

#define GRAPH_OPP
#include "csr_transformer_dot_attention_aggregate_fused_def.h"
