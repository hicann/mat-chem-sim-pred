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
BEGIN_TILING_DATA_DEF(PidProcessCapabilityMetricsTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batch);
    TILING_DATA_FIELD_DEF(uint32_t, sample_count);
    TILING_DATA_FIELD_DEF(uint32_t, core_num);
    TILING_DATA_FIELD_DEF(uint32_t, metric_count);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(PidProcessCapabilityMetrics, PidProcessCapabilityMetricsTilingData)

namespace {
using namespace pid_opp;
using Data = PidProcessCapabilityMetricsTilingData;

template <typename Context>
bool Validate(Context* ctx, Data& data)
{
    uint32_t batch, samples;
    if (!Positive(ctx, 0, batch) || !Positive(ctx, 1, samples) ||
        !Input(ctx, 0, {batch, samples}) || !Input(ctx, 1, {batch}) || !Input(ctx, 2, {batch}) ||
        !Output(ctx, 0, {batch, 13})) return false;
    data.set_batch(batch);
    data.set_sample_count(samples);
    data.set_core_num(pid_scalar::kSingleCore);
    data.set_metric_count(13);
    return true;
}

constexpr auto Infer = &pid_opp::Infer<Data, Validate>;
constexpr auto Tile = &pid_opp::Tile<Data, Validate>;
}  // namespace
}  // namespace optiling

#define PID_OPP
#include "pid_process_capability_metrics_def.h"
