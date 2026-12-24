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
BEGIN_TILING_DATA_DEF(PpfPointPairFeaturesFusedTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, nodes);
    TILING_DATA_FIELD_DEF(uint32_t, edges);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(PpfPointPairFeaturesFused, PpfPointPairFeaturesFusedTilingData)

namespace
{
template <typename Context>
bool Validate(Context* ctx, PpfPointPairFeaturesFusedTilingData& data)
{
    if (ctx == nullptr) return false;
    const auto* positions = geometry_opp::Input(ctx, 0);
    const auto* normals = geometry_opp::Input(ctx, 1);
    const auto* sources = geometry_opp::Input(ctx, 2);
    const auto* targets = geometry_opp::Input(ctx, 3);
    if (positions == nullptr || positions->GetDimNum() != 2 || positions->GetDim(1) != 3 || normals == nullptr ||
        normals->GetDimNum() != 2 || normals->GetDim(1) != 3 || sources == nullptr || sources->GetDimNum() != 1 ||
        targets == nullptr || targets->GetDimNum() != 1) return false;
    const auto nodes = positions->GetDim(0);
    const auto edges = sources->GetDim(0);
    if (nodes <= 0 || nodes > INT32_MAX || edges <= 0 || edges > INT32_MAX || normals->GetDim(0) != nodes ||
        targets->GetDim(0) != edges || !geometry_opp::Output(ctx, 0, {edges, 4})) return false;
    data.set_nodes(static_cast<uint32_t>(nodes));
    data.set_edges(static_cast<uint32_t>(edges));
    return true;
}

ge::graphStatus Infer(gert::InferShapeContext* ctx)
{
    PpfPointPairFeaturesFusedTilingData data;
    return Validate(ctx, data) ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

ge::graphStatus Tile(gert::TilingContext* ctx)
{
    PpfPointPairFeaturesFusedTilingData data;
    if (!Validate(ctx, data)) return ge::GRAPH_FAILED;
    return geometry_opp::Save(ctx, data, std::min<uint32_t>(data.get_edges(), 40U));
}
}  // namespace
}  // namespace optiling

#define GEOMETRY_OPP
#include "ppf_point_pair_features_fused_def.h"
