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
BEGIN_TILING_DATA_DEF(DimeNetTripletAngleFusedTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, nodes);
    TILING_DATA_FIELD_DEF(uint32_t, triplets);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(DimeNetTripletAngleFused, DimeNetTripletAngleFusedTilingData)

namespace
{
template <typename Context>
bool Validate(Context* ctx, DimeNetTripletAngleFusedTilingData& data)
{
    if (ctx == nullptr) return false;
    const auto* positions = geometry_opp::Input(ctx, 0);
    const auto* first = geometry_opp::Input(ctx, 1);
    if (positions == nullptr || positions->GetDimNum() != 2 || positions->GetDim(1) != 3 || first == nullptr ||
        first->GetDimNum() != 1) return false;
    const auto nodes = positions->GetDim(0);
    const auto triplets = first->GetDim(0);
    if (nodes <= 0 || nodes > INT32_MAX || triplets <= 0 || triplets > INT32_MAX) return false;
    for (size_t i = 2; i < 4; ++i)
    {
        const auto* index = geometry_opp::Input(ctx, i);
        if (index == nullptr || index->GetDimNum() != 1 || index->GetDim(0) != triplets) return false;
    }
    if (!geometry_opp::Output(ctx, 0, {triplets})) return false;
    data.set_nodes(static_cast<uint32_t>(nodes));
    data.set_triplets(static_cast<uint32_t>(triplets));
    return true;
}

ge::graphStatus Infer(gert::InferShapeContext* ctx)
{
    DimeNetTripletAngleFusedTilingData data;
    return Validate(ctx, data) ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

ge::graphStatus Tile(gert::TilingContext* ctx)
{
    DimeNetTripletAngleFusedTilingData data;
    if (!Validate(ctx, data)) return ge::GRAPH_FAILED;
    return geometry_opp::Save(ctx, data, std::min<uint32_t>(data.get_triplets(), 40U));
}
}  // namespace
}  // namespace optiling

#define GEOMETRY_OPP
#include "dimenet_triplet_angle_fused_def.h"
