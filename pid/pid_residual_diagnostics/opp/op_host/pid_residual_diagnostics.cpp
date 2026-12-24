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
BEGIN_TILING_DATA_DEF(PidResidualDiagnosticsTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batch);
    TILING_DATA_FIELD_DEF(uint32_t, sample_count);
    TILING_DATA_FIELD_DEF(uint32_t, max_lag);
    TILING_DATA_FIELD_DEF(uint32_t, core_num);
    TILING_DATA_FIELD_DEF(uint32_t, metric_count);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(PidResidualDiagnostics, PidResidualDiagnosticsTilingData)

namespace {
using namespace pid_opp;
using Data = PidResidualDiagnosticsTilingData;

template <typename Context>
bool Validate(Context* ctx, Data& data)
{
    uint32_t batch, samples, lag;
    if (!Positive(ctx, 0, batch) || !Positive(ctx, 1, samples) || !Positive(ctx, 2, lag) || lag >= samples ||
        !Input(ctx, 0, {batch, samples}) || !Input(ctx, 1, {batch, samples}) ||
        !Output(ctx, 0, {batch, 8}) || !Output(ctx, 1, {batch, lag})) return false;
    SetResidualTiling(data, batch, samples, lag);
    return true;
}

constexpr auto Infer = &pid_opp::Infer<Data, Validate>;
constexpr auto Tile = &pid_opp::Tile<Data, Validate>;
}  // namespace
}  // namespace optiling

#define PID_OPP
#include "pid_residual_diagnostics_def.h"
