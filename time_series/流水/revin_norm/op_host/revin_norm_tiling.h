/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef REVIN_NORM_TILING_H_
#define REVIN_NORM_TILING_H_

#include <cstdint>
#include <limits>

struct AffineShapeArgs
{
    uint16_t b;
    uint16_t l;
    uint16_t c;
    uint16_t aff;
};

struct RevINNormTiling
{
    uint32_t tag;
    uint32_t batch;
    uint32_t horizon;
    uint32_t channels;
    uint32_t baseWork;
    uint32_t remWork;
    uint32_t affine;
    float eps;
};

namespace revin_host_plan
{
constexpr uint64_t kTilingKeyAiv = 0ULL;
constexpr uint64_t kTilingKeyMix = 1ULL;

struct LaunchSpec {
    uint32_t tag;
    uint32_t grid;
    uint32_t baseWork;
    uint32_t remWork;
};

struct WorkloadShape {
    int64_t batch;
    int64_t horizon;
    int64_t channels;
    int64_t coreBudget;
    float   epsilon;
    bool    hasAffine;
};

static inline uint32_t SafeDivU32(uint32_t num, uint32_t den)
{
    if (den == 0u) {
        return 0u;
    }
    return num / den;
}

static inline uint32_t SafeModU32(uint32_t num, uint32_t den)
{
    if (den == 0u) {
        return 0u;
    }
    return num % den;
}

static inline uint32_t ClampClusterGrid(int64_t batch, int64_t channels)
{
    uint32_t work = static_cast<uint32_t>(batch * ((channels + 63) / 64));
    uint32_t cl   = (work + 1u) >> 1;
    if (cl < 1u) {
        cl = 1u;
    }
    if (cl > 10u) {
        cl = 10u;
    }
    return cl;
}

static inline uint32_t ComputeDieCores(int64_t coreBudget)
{
    if (coreBudget > 20) {
        return 20u;
    }
    if (coreBudget > 0) {
        return static_cast<uint32_t>(coreBudget);
    }
    return 1u;
}

static inline bool TryBuildSmallOrDualSpec(
    const WorkloadShape& w, int64_t volBytes, int64_t sampleByt, LaunchSpec& spec)
{
    const bool tinyVol = (volBytes <= 2048LL && w.channels <= 64);
    const bool unitH = (w.horizon == 1 && volBytes <= 32768LL && w.channels <= 256);
    if (tinyVol || unitH) {
        spec = LaunchSpec{(w.horizon <= 3) ? 10u : 11u, 1u, 0u, 0u};
        return true;
    }
    const bool dualBatch = (w.batch >= 4 && (w.batch % 4 == 0));
    const bool dualBytes = (sampleByt >= 1024LL && sampleByt <= 16384LL && volBytes <= 131072LL);
    if (dualBatch && dualBytes) {
        uint32_t cl = static_cast<uint32_t>((w.batch / 4 > 10) ? 10 : (w.batch / 4));
        spec = LaunchSpec{12u, cl, 0u, 0u};
        return true;
    }
    return false;
}

static inline bool TryBuildDieBatchSpec(const WorkloadShape& w, uint32_t dieCores, LaunchSpec& spec)
{
    const bool validBatch = (w.epsilon > 0.0f && w.batch >= static_cast<int64_t>(dieCores) && ((w.batch % 16) == 0));
    if (!validBatch || dieCores == 0u) {
        return false;
    }
    const uint32_t grp = static_cast<uint32_t>(w.batch / 16);
    const uint32_t qW = SafeDivU32(grp, dieCores);
    const uint32_t rW = SafeModU32(grp, dieCores);
    if (qW + 1u > 16u) {
        return false;
    }
    if (w.horizon == 3 && w.channels == 2) {
        spec = LaunchSpec{20u, dieCores, qW, rW};
        return true;
    }
    if (w.horizon == 512 && w.channels == 1) {
        spec = LaunchSpec{21u, dieCores, qW, rW};
        return true;
    }
    return false;
}

static inline bool TryBuildDieSplitSpec(const WorkloadShape& w, uint32_t dieCores, LaunchSpec& spec)
{
    const bool validShape = (w.epsilon > 0.0f && w.channels == 64 && w.horizon >= 512);
    const bool validBatch = (w.batch > 0 && w.batch <= 8 && dieCores >= static_cast<uint32_t>(w.batch * 2));
    if (!validShape || !validBatch) {
        return false;
    }
    uint32_t segs = SafeDivU32(dieCores, static_cast<uint32_t>(w.batch));
    if (segs > 16u) {
        segs = 16u;
    }
    if (segs == 0u) {
        return false;
    }
    const uint32_t qRows = SafeDivU32(static_cast<uint32_t>(w.horizon), segs);
    const uint32_t rRows = SafeModU32(static_cast<uint32_t>(w.horizon), segs);
    const uint32_t hiRow = qRows + ((rRows > 0u) ? 1u : 0u);
    if (qRows >= 128u && hiRow <= 416u && (segs * 2u) <= (qRows >> 2)) {
        spec = LaunchSpec{22u, dieCores, 0u, 0u};
        return true;
    }
    return false;
}

static inline LaunchSpec BuildLaunchSpec(const WorkloadShape& w)
{
    const int64_t volBytes = w.batch * w.horizon * w.channels * 4LL;
    const int64_t sampleByt = w.horizon * w.channels * 4LL;
    const uint32_t dieCores = ComputeDieCores(w.coreBudget);

    if (w.hasAffine) {
        const bool smallAff = (w.batch * w.channels <= 16 && w.horizon <= 16 && w.channels <= 4);
        if (smallAff && volBytes <= 2048LL) {
            return LaunchSpec{30u, 1u, 0u, 0u};
        }
        return LaunchSpec{30u, ClampClusterGrid(w.batch, w.channels), 0u, 0u};
    }
    LaunchSpec spec{30u, 1u, 0u, 0u};
    if (TryBuildSmallOrDualSpec(w, volBytes, sampleByt, spec)) {
        return spec;
    }
    if (TryBuildDieBatchSpec(w, dieCores, spec)) {
        return spec;
    }
    if (TryBuildDieSplitSpec(w, dieCores, spec)) {
        return spec;
    }
    return LaunchSpec{30u, ClampClusterGrid(w.batch, w.channels), 0u, 0u};
}

static inline bool ValidatePlanInputs(
    int64_t batch, int64_t horizon, int64_t channels, float eps, int64_t coreBudget)
{
    const bool nonPositive = (batch <= 0 || horizon <= 0 || channels <= 0 || coreBudget <= 0);
    if (nonPositive || eps < 0.0F) {
        return false;
    }
    if (batch > 65535 || horizon > 65535 || channels > 65535) {
        return false;
    }
    int64_t bh = 0LL;
    int64_t bhc = 0LL;
    int64_t bytes = 0LL;
    if (__builtin_mul_overflow(batch, horizon, &bh)) {
        return false;
    }
    if (__builtin_mul_overflow(bh, channels, &bhc)) {
        return false;
    }
    return !__builtin_mul_overflow(bhc, 4LL, &bytes);
}

inline bool BuildPlan(int64_t batch, int64_t horizon, int64_t channels, float eps, bool affine, int64_t coreBudget,
                      RevINNormTiling& tiling, uint32_t& blockDim, uint64_t& tilingKey)
{
    if (!ValidatePlanInputs(batch, horizon, channels, eps, coreBudget)) {
        return false;
    }
    const WorkloadShape w{batch, horizon, channels, coreBudget, eps, affine};
    const LaunchSpec spec = BuildLaunchSpec(w);
    tiling.tag = spec.tag;
    tiling.batch = static_cast<uint32_t>(batch);
    tiling.horizon = static_cast<uint32_t>(horizon);
    tiling.channels = static_cast<uint32_t>(channels);
    tiling.baseWork = spec.baseWork;
    tiling.remWork = spec.remWork;
    tiling.affine = affine ? 1U : 0U;
    tiling.eps = eps;
    blockDim = spec.grid > 0U ? spec.grid : 1U;
    tilingKey = (spec.tag == 20U || spec.tag == 21U || spec.tag == 22U) ? kTilingKeyAiv : kTilingKeyMix;
    return true;
}

}  // namespace revin_host_plan

#endif  // REVIN_NORM_TILING_H_
