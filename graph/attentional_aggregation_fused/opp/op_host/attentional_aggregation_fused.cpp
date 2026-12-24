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
BEGIN_TILING_DATA_DEF(AttentionalAggregationFusedTilingData)
TILING_DATA_FIELD_DEF(uint32_t, nodes);
TILING_DATA_FIELD_DEF(uint32_t, graphs);
TILING_DATA_FIELD_DEF(uint32_t, channels);
TILING_DATA_FIELD_DEF(uint32_t, coreNum);
TILING_DATA_FIELD_DEF(uint32_t, reserved0);
TILING_DATA_FIELD_DEF(uint32_t, reserved1);
TILING_DATA_FIELD_DEF(uint32_t, reserved2);
TILING_DATA_FIELD_DEF(uint32_t, reserved3);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AttentionalAggregationFused, AttentionalAggregationFusedTilingData)
}  // namespace optiling

namespace
{
struct Plan
{
    optiling::AttentionalAggregationFusedTilingData data;
    uint32_t blocks = 1;
    size_t workspace = 0;

    bool Prepare(const GraphOpp::Shapes& s, const gert::RuntimeAttrs*, gert::Shape& out)
    {
        if (s.Dim(0, 0) < 2) return false;
        const auto n = s.Dim(1, 0), c = s.Dim(1, 1), g = s.Dim(0, 0) - 1;
        // Repeated offsets represent empty graphs, so the graph count may exceed the node count.
        if (n <= 0 || c <= 0 || c > 1024 || !s.Matches(0, {g + 1}) ||
            !s.Matches(1, {n, c}) || !s.Matches(2, {n})) return false;
        GraphOpp::SetShape(out, {g, c});
        blocks = std::min<int64_t>(40, g);
        data.set_nodes(n);
        data.set_graphs(g);
        data.set_channels(c);
        data.set_coreNum(blocks);
        data.set_reserved0(0);
        data.set_reserved1(0);
        data.set_reserved2(0);
        data.set_reserved3(0);
        return true;
    }
};
using GraphAdapter = GraphOpp::Adapter<Plan, 3, 1>;
}  // namespace

#define GRAPH_OPP
#include "attentional_aggregation_fused_def.h"
