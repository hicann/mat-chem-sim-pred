/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "pid_opp_host.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
// Both phase descriptors are immutable. Keep the final phase 32-byte aligned.
BEGIN_TILING_DATA_DEF(PidRolloutOppTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batch);
    TILING_DATA_FIELD_DEF(uint32_t, candidates);
    TILING_DATA_FIELD_DEF(uint32_t, sim_steps);
    TILING_DATA_FIELD_DEF(uint32_t, candidate_start);
    TILING_DATA_FIELD_DEF(uint32_t, candidate_count);
    TILING_DATA_FIELD_DEF(uint32_t, tile_index);
    TILING_DATA_FIELD_DEF(uint32_t, tile_count);
    TILING_DATA_FIELD_DEF(uint32_t, core_num);
    TILING_DATA_FIELD_DEF(uint32_t, reserved);
    TILING_DATA_FIELD_DEF(float, sample_interval);
    TILING_DATA_FIELD_DEF(float, settle_band);
    TILING_DATA_FIELD_DEF(float, overshoot_weight);
    TILING_DATA_FIELD_DEF(float, settling_weight);
    TILING_DATA_FIELD_DEF(float, control_weight);
    TILING_DATA_FIELD_DEF(uint32_t, padding0);
    TILING_DATA_FIELD_DEF(uint32_t, padding1);
    TILING_DATA_FIELD_DEF(uint32_t, final_batch);
    TILING_DATA_FIELD_DEF(uint32_t, final_candidates);
    TILING_DATA_FIELD_DEF(uint32_t, final_core_num);
    TILING_DATA_FIELD_DEF(uint32_t, final_reserved);
END_TILING_DATA_DEF;

namespace {
template <size_t PlantInputs, typename Context>
bool ValidateRollout(Context* ctx, PidRolloutOppTilingData& data, size_t& bytes)
{
    uint32_t batch, candidates, steps;
    if (!pid_opp::Positive(ctx, 0, batch) || !pid_opp::Positive(ctx, 1, candidates) ||
        !pid_opp::Positive(ctx, 2, steps) || candidates > INT32_MAX) return false;
    const auto* attrs = ctx->GetAttrs();
    const auto* hint = attrs->GetInt(3);
    if (hint != nullptr && (*hint < 0 || *hint > UINT32_MAX)) return false;
    float weights[] = {1.0F, 0.02F, 50.0F, 0.02F, 0.001F};
    for (size_t i = 0; i < 5; ++i) {
        const auto* value = attrs->template GetAttrPointer<float>(4 + i);
        if (value != nullptr) weights[i] = *value;
        if (!std::isfinite(weights[i]) || weights[i] < 0) return false;
    }
    if (weights[0] <= 0) return false;
    for (size_t i = 0; i < PlantInputs; ++i) {
        if (!pid_opp::Input(ctx, i, {batch})) return false;
    }
    for (size_t i = 0; i < 3; ++i) {
        if (!pid_opp::Input(ctx, PlantInputs + i, {candidates})) return false;
    }
    if (!pid_opp::Output(ctx, 0, {batch, 8}) || !pid_opp::Output(ctx, 1, {batch})) return false;
    // The C++11 OPP host cannot include the direct launcher's C++14 constexpr helpers.
    // Match PlaneStride and the five GM planes (score, IAE, ISE, overshoot, settling).
    const uint64_t stride = pid_scalar::AlignUp(static_cast<uint64_t>(batch) * candidates, 8U);
    constexpr size_t planeBytes = 5U * sizeof(float);
    if (stride > SIZE_MAX / planeBytes) return false;
    bytes = static_cast<size_t>(stride) * planeBytes;
    const uint32_t cores = pid_scalar::ComputeCoreNum(batch);
    data.set_batch(batch);
    data.set_candidates(candidates);
    data.set_sim_steps(steps);
    // candidate_tile is a direct-launch scheduling hint. In OPP all candidates
    // are covered by LocalRollout's bounded kLane loop in a single invocation.
    data.set_candidate_start(0);
    data.set_candidate_count(candidates);
    data.set_tile_index(0);
    data.set_tile_count(1);
    data.set_core_num(cores);
    data.set_reserved(0);
    data.set_sample_interval(weights[0]);
    data.set_settle_band(weights[1]);
    data.set_overshoot_weight(weights[2]);
    data.set_settling_weight(weights[3]);
    data.set_control_weight(weights[4]);
    data.set_padding0(0);
    data.set_padding1(0);
    data.set_final_batch(batch);
    data.set_final_candidates(candidates);
    data.set_final_core_num(cores);
    data.set_final_reserved(0);
    return true;
}

template <size_t PlantInputs>
ge::graphStatus InferRollout(gert::InferShapeContext* ctx)
{
    PidRolloutOppTilingData data;
    size_t bytes = 0;
    return ValidateRollout<PlantInputs>(ctx, data, bytes) ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

template <size_t PlantInputs>
ge::graphStatus TileRollout(gert::TilingContext* ctx)
{
    PidRolloutOppTilingData data;
    size_t bytes = 0;
    if (!ValidateRollout<PlantInputs>(ctx, data, bytes)) return ge::GRAPH_FAILED;
    auto* raw = ctx->GetRawTilingData();
    auto* workspace = ctx->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetData() == nullptr || raw->GetCapacity() < data.GetDataSize() || workspace == nullptr)
        return ge::GRAPH_FAILED;
    if (ctx->GetPlatformInfo() == nullptr) return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    const size_t systemBytes = platform.GetLibApiWorkSpaceSize();
    // Each metric plane already occupies a multiple of eight floats (32 bytes).
    if (systemBytes > SIZE_MAX - bytes) return ge::GRAPH_FAILED;
    workspace[0] = systemBytes + bytes;
    ctx->SetBlockDim(data.get_core_num());
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
}  // namespace
}  // namespace optiling
