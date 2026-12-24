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
BEGIN_TILING_DATA_DEF(PidControlPerformanceMetricsTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batch);
    TILING_DATA_FIELD_DEF(uint32_t, sample_count);
    TILING_DATA_FIELD_DEF(uint32_t, core_num);
    TILING_DATA_FIELD_DEF(uint32_t, metric_count);
    TILING_DATA_FIELD_DEF(float, sample_interval);
    TILING_DATA_FIELD_DEF(float, settle_band);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(PidControlPerformanceMetrics, PidControlPerformanceMetricsTilingData)

namespace {
using namespace pid_opp;
using Data = PidControlPerformanceMetricsTilingData;

template <typename Context>
bool Validate(Context* ctx, Data& data)
{
    uint32_t batch, samples;
    if (!Positive(ctx, 0, batch) || !Positive(ctx, 1, samples)) return false;
    const auto* interval = ctx->GetAttrs()->template GetAttrPointer<float>(2);
    const auto* band = ctx->GetAttrs()->template GetAttrPointer<float>(3);
    const float dt = interval == nullptr ? 1.0F : *interval;
    const float tolerance = band == nullptr ? 0.1F : *band;
    if (!std::isfinite(dt) || dt <= 0 || !std::isfinite(tolerance) || tolerance < 0 ||
        !Input(ctx, 0, {batch, samples}) || !Input(ctx, 1, {batch, samples}) ||
        !Input(ctx, 2, {batch}) || !Input(ctx, 3, {batch}) || !Input(ctx, 4, {batch}) ||
        !Output(ctx, 0, {batch, 20})) return false;
    data.set_batch(batch);
    data.set_sample_count(samples);
    data.set_core_num(pid_scalar::kSingleCore);
    data.set_metric_count(20);
    data.set_sample_interval(dt);
    data.set_settle_band(tolerance);
    return true;
}

constexpr auto Infer = &pid_opp::Infer<Data, Validate>;
constexpr auto Tile = &pid_opp::Tile<Data, Validate>;
}  // namespace
}  // namespace optiling

#define PID_OPP
#include "pid_control_performance_metrics_def.h"
