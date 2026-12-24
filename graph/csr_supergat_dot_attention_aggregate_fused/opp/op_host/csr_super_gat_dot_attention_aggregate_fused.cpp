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
BEGIN_TILING_DATA_DEF(CsrSuperGatDotAttentionAggregateFusedTilingData)
TILING_DATA_FIELD_DEF(uint32_t, nodes);
TILING_DATA_FIELD_DEF(uint32_t, edges);
TILING_DATA_FIELD_DEF(uint32_t, heads);
TILING_DATA_FIELD_DEF(uint32_t, channels);
TILING_DATA_FIELD_DEF(uint32_t, maxSegmentSize);
TILING_DATA_FIELD_DEF(uint32_t, coreNum);
TILING_DATA_FIELD_DEF(float, inverseScale);
TILING_DATA_FIELD_DEF(float, negativeSlope);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(CsrSuperGatDotAttentionAggregateFused, CsrSuperGatDotAttentionAggregateFusedTilingData)
}  // namespace optiling

namespace
{
struct Plan
{
    optiling::CsrSuperGatDotAttentionAggregateFusedTilingData data;
    uint32_t blocks = 1;
    size_t workspace = 0;

    bool Prepare(const GraphOpp::Shapes& s, const gert::RuntimeAttrs* attrs, gert::Shape& out)
    {
        const auto* negativeSlope = attrs ? attrs->GetAttrPointer<float>(0) : nullptr;
        if (!GraphOpp::ValidNegativeSlope(negativeSlope)) return false;
        const GraphOpp::AttentionShape dims(s);
        if (!dims.Matches(s, 64)) return false;
        GraphOpp::SetShape(out, {dims.n, dims.h, dims.c});
        blocks = std::min<int64_t>(40, dims.n);
        data.set_nodes(dims.n);
        data.set_edges(dims.e);
        data.set_heads(dims.h);
        data.set_channels(dims.c);
        data.set_maxSegmentSize(512);
        data.set_coreNum(blocks);
        data.set_inverseScale(1.0F / std::sqrt(static_cast<float>(dims.c)));
        data.set_negativeSlope(*negativeSlope);
        return true;
    }
};
using GraphAdapter = GraphOpp::Adapter<Plan, 3, 2>;
}  // namespace

#define GRAPH_OPP
#include "csr_supergat_dot_attention_aggregate_fused_def.h"
