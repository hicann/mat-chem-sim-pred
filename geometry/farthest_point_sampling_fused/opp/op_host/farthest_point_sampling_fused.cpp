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
BEGIN_TILING_DATA_DEF(FarthestPointSamplingFusedTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batch);
    TILING_DATA_FIELD_DEF(uint32_t, pointCount);
    TILING_DATA_FIELD_DEF(uint32_t, sampleCount);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(FarthestPointSamplingFused, FarthestPointSamplingFusedTilingData)

namespace
{
template <typename Context>
bool Validate(Context* ctx, FarthestPointSamplingFusedTilingData& data)
{
    if (ctx == nullptr || ctx->GetAttrs() == nullptr) return false;
    const auto* points = geometry_opp::Input(ctx, 0);
    const auto* samples = ctx->GetAttrs()->GetInt(0);
    if (points == nullptr || points->GetDimNum() != 3 || points->GetDim(2) != 3 || samples == nullptr) return false;
    const auto batch = points->GetDim(0);
    const auto count = points->GetDim(1);
    if (batch <= 0 || batch > UINT32_MAX || count < 2 || count > 4096 || *samples <= 0 ||
        *samples > count || *samples > 512 || !geometry_opp::Output(ctx, 0, {batch, *samples})) return false;
    data.set_batch(static_cast<uint32_t>(batch));
    data.set_pointCount(static_cast<uint32_t>(count));
    data.set_sampleCount(static_cast<uint32_t>(*samples));
    return true;
}

ge::graphStatus Infer(gert::InferShapeContext* ctx)
{
    FarthestPointSamplingFusedTilingData data;
    return Validate(ctx, data) ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

ge::graphStatus Tile(gert::TilingContext* ctx)
{
    FarthestPointSamplingFusedTilingData data;
    if (!Validate(ctx, data)) return ge::GRAPH_FAILED;
    return geometry_opp::Save(ctx, data, std::min<uint32_t>(data.get_batch(), 40U));
}
}  // namespace
}  // namespace optiling

#define GEOMETRY_OPP
#include "farthest_point_sampling_fused_def.h"
