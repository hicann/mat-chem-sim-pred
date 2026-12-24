/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../common/pid_opp_host.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(PidWindowedResidualDiagnosticsTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batch);
    TILING_DATA_FIELD_DEF(uint32_t, sample_count);
    TILING_DATA_FIELD_DEF(uint32_t, window_size);
    TILING_DATA_FIELD_DEF(uint32_t, stride);
    TILING_DATA_FIELD_DEF(uint32_t, max_lag);
    TILING_DATA_FIELD_DEF(uint32_t, window_count);
    TILING_DATA_FIELD_DEF(uint32_t, core_num);
    TILING_DATA_FIELD_DEF(uint32_t, metric_count);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(PidWindowedResidualDiagnostics, PidWindowedResidualDiagnosticsTilingData)

namespace {
using namespace pid_opp;
using Data = PidWindowedResidualDiagnosticsTilingData;

template <typename Context>
bool Validate(Context* ctx, Data& data)
{
    uint32_t batch, samples, window, stride, lag;
    if (!Positive(ctx, 0, batch) || !Positive(ctx, 1, samples) || !Positive(ctx, 2, window) ||
        !Positive(ctx, 3, stride) || !Positive(ctx, 4, lag) || window > samples || lag >= window) return false;
    const uint32_t count = 1U + (samples - window) / stride;
    if (batch > UINT32_MAX / count || !Input(ctx, 0, {batch, samples}) || !Input(ctx, 1, {batch, samples}) ||
        !Output(ctx, 0, {batch, count, 8}) || !Output(ctx, 1, {batch, count, lag})) return false;
    SetResidualTiling(data, batch, samples, lag);
    data.set_window_size(window);
    data.set_stride(stride);
    data.set_window_count(count);
    return true;
}

constexpr auto Infer = &pid_opp::Infer<Data, Validate>;
constexpr auto Tile = &pid_opp::Tile<Data, Validate>;
}  // namespace
}  // namespace optiling

#define PID_OPP
#include "pid_windowed_residual_diagnostics_def.h"
