/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TIME_SERIES_QUANT_SCALE_CALIB_TILING_H
#define TIME_SERIES_QUANT_SCALE_CALIB_TILING_H

#include <cmath>
#include <cstdint>

namespace quant_scale_calib
{

constexpr int64_t kMaxChannels = 8192;
constexpr int64_t kMaxElements = int64_t{1} << 26;
constexpr int64_t kMaxPercentileRows = int64_t{1} << 22;
constexpr uint32_t kDefaultMaxCores = 40U;

constexpr uint32_t kPathGeneral = 0U;
constexpr uint32_t kPathWide64 = 1U;

union FloatBits
{
    float f;
    uint32_t u;
};

struct QuantScaleCalibTilingPlan
{
    uint32_t rows;
    uint32_t cols;
    uint32_t mode;
    int32_t qmin;
    int32_t qmax;
    uint32_t pctBits;
    uint32_t pathKey;
    uint32_t blockDim;
};

inline uint32_t FloatToBits(float v)
{
    FloatBits b{};
    b.f = v;
    return b.u;
}

inline uint32_t MinU32(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

inline bool ValidateCalibArgs(int64_t rows, int64_t cols, int64_t mode, int64_t qmin, int64_t qmax, float percentile)
{
    if (rows < 1 || rows > kMaxElements || cols < 1 || cols > kMaxChannels)
    {
        return false;
    }
    if (rows * cols > kMaxElements)
    {
        return false;
    }
    if (mode < 0 || mode > 3)
    {
        return false;
    }
    if (qmin < -128 || qmax > 127 || qmin >= qmax || qmax < 1)
    {
        return false;
    }
    if (mode == 2)
    {
        if (!std::isfinite(percentile) || percentile < 50.0F || percentile >= 100.0F)
        {
            return false;
        }
        if (rows > kMaxPercentileRows)
        {
            return false;
        }
    }
    return true;
}

inline bool PlanQuantScaleCalib(int64_t rows, int64_t cols, int64_t mode, int64_t qmin, int64_t qmax, float percentile,
                                uint32_t availableCores, QuantScaleCalibTilingPlan* plan)
{
    if (plan == nullptr || availableCores == 0U || !ValidateCalibArgs(rows, cols, mode, qmin, qmax, percentile))
    {
        return false;
    }
    *plan = QuantScaleCalibTilingPlan{};
    plan->rows = static_cast<uint32_t>(rows);
    plan->cols = static_cast<uint32_t>(cols);
    plan->mode = static_cast<uint32_t>(mode);
    plan->qmin = static_cast<int32_t>(qmin);
    plan->qmax = static_cast<int32_t>(qmax);
    plan->pctBits = FloatToBits(percentile);

    const uint32_t maxCores = MinU32(availableCores, 24U);
    if (plan->cols >= 64U && (plan->cols & 63U) == 0U && plan->mode != 2U)
    {
        plan->pathKey = kPathWide64;
        plan->blockDim = MinU32(maxCores, plan->cols >> 6);
        return true;
    }
    plan->pathKey = kPathGeneral;
    plan->blockDim = 1U;
    return true;
}

}  // namespace quant_scale_calib

#endif  // TIME_SERIES_QUANT_SCALE_CALIB_TILING_H
