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
BEGIN_TILING_DATA_DEF(PidStepResponseFeaturesTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batch);
    TILING_DATA_FIELD_DEF(uint32_t, candidates);
    TILING_DATA_FIELD_DEF(uint32_t, sample_count);
    TILING_DATA_FIELD_DEF(uint32_t, total_tasks);
    TILING_DATA_FIELD_DEF(uint32_t, core_num);
    TILING_DATA_FIELD_DEF(uint32_t, feature_count);
    TILING_DATA_FIELD_DEF(float, sample_interval);
    TILING_DATA_FIELD_DEF(float, settle_band_ratio);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(PidStepResponseFeatures, PidStepResponseFeaturesTilingData)

namespace {
using namespace pid_opp;
using Data = PidStepResponseFeaturesTilingData;

template <typename Context>
bool Validate(Context* ctx, Data& data)
{
    uint32_t batch, candidates, samples;
    if (!Positive(ctx, 0, batch) || !Positive(ctx, 1, candidates) || !Positive(ctx, 2, samples) ||
        samples <= 1 || batch > UINT32_MAX / candidates) return false;
    const auto* dt = ctx->GetAttrs()->template GetAttrPointer<float>(3);
    const auto* ratio = ctx->GetAttrs()->template GetAttrPointer<float>(4);
    if (!dt || !std::isfinite(*dt) || *dt <= 0 || !ratio || !std::isfinite(*ratio) || *ratio < 0 ||
        !Input(ctx, 0, {batch, candidates, samples}) || !Input(ctx, 1, {batch, samples}) ||
        !Output(ctx, 0, {batch, candidates, 12})) return false;
    data.set_batch(batch);
    data.set_candidates(candidates);
    data.set_sample_count(samples);
    data.set_total_tasks(static_cast<uint32_t>(static_cast<uint64_t>(batch) * candidates));
    data.set_core_num(pid_scalar::kSingleCore);
    data.set_feature_count(12);
    data.set_sample_interval(*dt);
    data.set_settle_band_ratio(*ratio);
    return true;
}

constexpr auto Infer = &pid_opp::Infer<Data, Validate>;
constexpr auto Tile = &pid_opp::Tile<Data, Validate>;
}  // namespace
}  // namespace optiling

#define PID_OPP
#include "pid_step_response_features_def.h"
