/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include "graph_opp_host.h"

namespace GraphOpp
{
enum class GatMode { Static, Dynamic };

template <typename Data, GatMode Mode>
struct GatPlan
{
    Data data;
    uint32_t blocks = 1;
    size_t workspace = 0;

    bool Prepare(const GraphOpp::Shapes& s, const gert::RuntimeAttrs* attrs, gert::Shape& out)
    {
        const auto* negativeSlope = attrs ? attrs->GetAttrPointer<float>(0) : nullptr;
        if (!GraphOpp::ValidNegativeSlope(negativeSlope)) return false;
        const AttentionShape dims(s);
        if (!dims.Matches(s, 32) || !s.Matches(4, {dims.h, dims.c})) return false;
        // GATv2 uses a second node projection instead of a per-head attention vector.
        const bool valid = Mode == GatMode::Dynamic ? s.Matches(3, {dims.n, dims.h, dims.c})
                                                    : s.Matches(3, {dims.h, dims.c});
        if (!valid) return false;
        GraphOpp::SetShape(out, {dims.n, dims.h, dims.c});
        blocks = std::min<int64_t>(40, dims.n);
        data.set_nodes(dims.n);
        data.set_edges(dims.e);
        data.set_heads(dims.h);
        data.set_channels(dims.c);
        data.set_coreNum(blocks);
        data.set_maxSegmentSize(256);
        data.set_parameter(*negativeSlope);
        data.set_reserved(0);
        return true;
    }
};
}  // namespace GraphOpp
