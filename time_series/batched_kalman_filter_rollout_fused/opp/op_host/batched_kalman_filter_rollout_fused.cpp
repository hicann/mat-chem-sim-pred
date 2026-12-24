/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <limits>
#include "../../common/opp_control_utils.h"
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(BatchedKalmanFilterRolloutFusedTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batch_size);
    TILING_DATA_FIELD_DEF(uint32_t, seq_len);
    TILING_DATA_FIELD_DEF(uint32_t, d_x);
    TILING_DATA_FIELD_DEF(uint32_t, d_z);
    TILING_DATA_FIELD_DEF(uint32_t, d_u);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(BatchedKalmanFilterRolloutFused, BatchedKalmanFilterRolloutFusedTilingData)

static ge::graphStatus InferKalmanShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetInputShape(2) == nullptr ||
        context->GetOutputShape(0) == nullptr || context->GetOutputShape(1) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& z = *context->GetInputShape(0);
    const auto& x0 = *context->GetInputShape(2);
    if (z.GetDimNum() != 3 || x0.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    auto* state = context->GetOutputShape(0);
    *state = z;
    state->SetDim(2, x0.GetDim(1));
    auto* covariance = context->GetOutputShape(1);
    *covariance = *state;
    covariance->SetDimNum(4);
    covariance->SetDim(3, x0.GetDim(1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferKalmanType(gert::InferDataTypeContext* context)
{
    if (context == nullptr || context->GetInputDataType(0) != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 2; ++i) {
        if (context->SetOutputDataType(i, ge::DT_FLOAT) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

static bool MatchesKalmanShapes(gert::TilingContext* context, int64_t b, int64_t t, int64_t dx, int64_t dz, int64_t du)
{
    const auto matches = timeseries_host::MatchesControlShape;
    if (du > 0 && (!matches(context->GetOptionalInputShape(1), {b, t, du}) ||
                   !matches(context->GetOptionalInputShape(5), {dx, du}))) {
        return false;
    }
    return matches(context->GetInputShape(0), {b, t, dz}) && matches(context->GetInputShape(2), {b, dx}) &&
           matches(context->GetInputShape(3), {b, dx, dx}) && matches(context->GetInputShape(4), {dx, dx}) &&
           matches(context->GetInputShape(6), {dz, dx}) && matches(context->GetInputShape(7), {dx, dx}) &&
           matches(context->GetInputShape(8), {dz, dz}) && matches(context->GetOutputShape(0), {b, t, dx}) &&
           matches(context->GetOutputShape(1), {b, t, dx, dx});
}

static ge::graphStatus TileKalman(gert::TilingContext* context)
{
    int64_t b, t, dx, dz, du;
    if (!timeseries_host::ReadBatchSequence(context, b, t)) {
        return ge::GRAPH_FAILED;
    }
    const auto* attrs = context->GetAttrs();
    if (!timeseries_host::ReadControlAttr(attrs, 2, 1, 4, dx) ||
        !timeseries_host::ReadControlAttr(attrs, 3, 1, 2, dz) ||
        !timeseries_host::ReadControlAttr(attrs, 4, 0, 2, du)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t width = dx * dx > 2 ? dx * dx : 2;
    if (b * t > std::numeric_limits<int64_t>::max() / width / static_cast<int64_t>(sizeof(float)) ||
        !MatchesKalmanShapes(context, b, t, dx, dz, du)) {
        return ge::GRAPH_FAILED;
    }
    BatchedKalmanFilterRolloutFusedTilingData data;
    data.set_batch_size(static_cast<uint32_t>(b));
    data.set_seq_len(static_cast<uint32_t>(t));
    data.set_d_x(static_cast<uint32_t>(dx));
    data.set_d_z(static_cast<uint32_t>(dz));
    data.set_d_u(static_cast<uint32_t>(du));
    return timeseries_host::StoreControlTiling(context, data, static_cast<uint32_t>(b));
}
} // namespace optiling

#define BATCHED_KALMAN_FILTER_ROLLOUT_OPP
#include "batched_kalman_filter_rollout_fused_def.h"
