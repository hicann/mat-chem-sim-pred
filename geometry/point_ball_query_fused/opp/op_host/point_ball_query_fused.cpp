/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include "../../common/geometry_opp.h"

namespace optiling
{
BEGIN_TILING_DATA_DEF(PointBallQueryFusedTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batch);
    TILING_DATA_FIELD_DEF(uint32_t, pointCount);
    TILING_DATA_FIELD_DEF(uint32_t, queryCount);
    TILING_DATA_FIELD_DEF(uint32_t, sampleCount);
    TILING_DATA_FIELD_DEF(uint32_t, totalQueries);
    TILING_DATA_FIELD_DEF(float, radiusSquared);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(PointBallQueryFused, PointBallQueryFusedTilingData)

namespace
{
bool IsPointCloudShape(const gert::Shape* shape)
{
    return shape != nullptr && shape->GetDimNum() == 3 && shape->GetDim(2) == 3;
}

bool IsValidRadius(const float* radius)
{
    return radius != nullptr && std::isfinite(*radius) && *radius > 0.0F;
}

template <typename Context>
bool Validate(Context* ctx, PointBallQueryFusedTilingData& data)
{
    if (ctx == nullptr || ctx->GetAttrs() == nullptr) return false;
    const auto* points = geometry_opp::Input(ctx, 0);
    const auto* queries = geometry_opp::Input(ctx, 1);
    const auto* samples = ctx->GetAttrs()->GetInt(0);
    const auto* radius = ctx->GetAttrs()->template GetAttrPointer<float>(1);
    if (!IsPointCloudShape(points) || !IsPointCloudShape(queries) || samples == nullptr || !IsValidRadius(radius))
        return false;
    const auto batch = points->GetDim(0);
    const auto count = points->GetDim(1);
    const auto q = queries->GetDim(1);
    if (batch <= 0 || batch != queries->GetDim(0) || count <= 0 || count > 8192 || q <= 0 || q > 1024 ||
        batch > UINT32_MAX / q || *samples <= 0 || *samples > 128 ||
        !geometry_opp::Output(ctx, 0, {batch, q, *samples}) || !geometry_opp::Output(ctx, 1, {batch, q})) return false;
    data.set_batch(static_cast<uint32_t>(batch));
    data.set_pointCount(static_cast<uint32_t>(count));
    data.set_queryCount(static_cast<uint32_t>(q));
    data.set_sampleCount(static_cast<uint32_t>(*samples));
    data.set_totalQueries(static_cast<uint32_t>(batch * q));
    data.set_radiusSquared(*radius * *radius);
    return true;
}

ge::graphStatus Infer(gert::InferShapeContext* ctx)
{
    PointBallQueryFusedTilingData data;
    return Validate(ctx, data) ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

ge::graphStatus Tile(gert::TilingContext* ctx)
{
    PointBallQueryFusedTilingData data;
    if (!Validate(ctx, data)) return ge::GRAPH_FAILED;
    return geometry_opp::Save(ctx, data, std::min<uint32_t>(data.get_totalQueries(), 40U));
}
}  // namespace
}  // namespace optiling

#define GEOMETRY_OPP
#include "point_ball_query_fused_def.h"
