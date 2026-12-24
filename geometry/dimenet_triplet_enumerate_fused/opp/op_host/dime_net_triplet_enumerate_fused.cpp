/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../common/geometry_opp.h"

namespace optiling
{
BEGIN_TILING_DATA_DEF(DimeNetTripletEnumerateFusedTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, nodes);
    TILING_DATA_FIELD_DEF(uint32_t, edges);
    TILING_DATA_FIELD_DEF(uint32_t, capacity);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(DimeNetTripletEnumerateFused, DimeNetTripletEnumerateFusedTilingData)

namespace
{
template <typename Context>
bool Validate(Context* ctx, DimeNetTripletEnumerateFusedTilingData& data)
{
    if (ctx == nullptr || ctx->GetAttrs() == nullptr) return false;
    const auto* rows = geometry_opp::Input(ctx, 0);
    const auto* sources = geometry_opp::Input(ctx, 1);
    const auto* capacity = ctx->GetAttrs()->GetInt(0);
    if (rows == nullptr || rows->GetDimNum() != 1 || rows->GetDim(0) < 2 || sources == nullptr ||
        sources->GetDimNum() != 1 || capacity == nullptr) return false;
    const auto nodes = rows->GetDim(0) - 1;
    const auto edges = sources->GetDim(0);
    if (nodes > INT32_MAX || edges <= 0 || edges > INT32_MAX || *capacity <= 0 || *capacity > INT32_MAX) return false;
    for (size_t i = 0; i < 5; ++i)
    {
        if (!geometry_opp::Output(ctx, i, {*capacity})) return false;
    }
    if (!geometry_opp::Output(ctx, 5, {2})) return false;
    data.set_nodes(static_cast<uint32_t>(nodes));
    data.set_edges(static_cast<uint32_t>(edges));
    data.set_capacity(static_cast<uint32_t>(*capacity));
    return true;
}

ge::graphStatus Infer(gert::InferShapeContext* ctx)
{
    DimeNetTripletEnumerateFusedTilingData data;
    return Validate(ctx, data) ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

ge::graphStatus Tile(gert::TilingContext* ctx)
{
    DimeNetTripletEnumerateFusedTilingData data;
    if (!Validate(ctx, data)) return ge::GRAPH_FAILED;
    return geometry_opp::Save(ctx, data, 1U);
}
}  // namespace
}  // namespace optiling

#define GEOMETRY_OPP
#include "dimenet_triplet_enumerate_fused_def.h"
