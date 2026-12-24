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
BEGIN_TILING_DATA_DEF(CusumAlarmBatchFusedTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batch_size);
    TILING_DATA_FIELD_DEF(uint32_t, seq_len);
    TILING_DATA_FIELD_DEF(uint32_t, reset_on_alarm);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(CusumAlarmBatchFused, CusumAlarmBatchFusedTilingData)

static ge::graphStatus InferCusumShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetInputShape(0)->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 3; ++i) {
        if (context->GetOutputShape(i) == nullptr) {
            return ge::GRAPH_FAILED;
        }
        *context->GetOutputShape(i) = *context->GetInputShape(0);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferCusumType(gert::InferDataTypeContext* context)
{
    if (context == nullptr || context->GetInputDataType(0) != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 3; ++i) {
        if (context->SetOutputDataType(i, ge::DT_FLOAT) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TileCusum(gert::TilingContext* context)
{
    using timeseries_host::MatchesControlShape;
    int64_t b, t, reset;
    if (!timeseries_host::ReadBatchSequence(context, b, t) ||
        !timeseries_host::ReadControlAttr(context->GetAttrs(), 2, 0, 1, reset) ||
        b * t > std::numeric_limits<int64_t>::max() / static_cast<int64_t>(sizeof(float)) ||
        !MatchesControlShape(context->GetInputShape(0), {b, t})) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 3; ++i) {
        if (!MatchesControlShape(context->GetInputShape(i + 1), {b}) ||
            !MatchesControlShape(context->GetOutputShape(i), {b, t})) {
            return ge::GRAPH_FAILED;
        }
    }
    CusumAlarmBatchFusedTilingData data;
    data.set_batch_size(static_cast<uint32_t>(b));
    data.set_seq_len(static_cast<uint32_t>(t));
    data.set_reset_on_alarm(static_cast<uint32_t>(reset));
    return timeseries_host::StoreControlTiling(context, data, static_cast<uint32_t>(b));
}
} // namespace optiling

#define CUSUM_ALARM_OPP
#include "cusum_alarm_batch_fused_def.h"
