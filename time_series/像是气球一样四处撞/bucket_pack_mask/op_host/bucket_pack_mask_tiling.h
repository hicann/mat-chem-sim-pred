/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TIME_SERIES_BUCKET_PACK_MASK_TILING_H
#define TIME_SERIES_BUCKET_PACK_MASK_TILING_H

#include <cstdint>

namespace bucket_pack_mask
{

constexpr int64_t kMaxBuckets = 16;
constexpr int64_t kMaxBatch = 1000000;
constexpr int64_t kMaxChannels = 4096;
constexpr int64_t kMaxPayloadElements = int64_t{1} << 28;
constexpr uint32_t kDefaultMaxCores = 40U;

constexpr uint32_t kPathEmpty = 0U;
constexpr uint32_t kPathDenseSingle = 1U;
constexpr uint32_t kPathGeneralPack = 2U;

union FloatBits
{
    float f;
    uint32_t u;
};

struct BucketPackMaskTilingPlan
{
    uint32_t batch;
    uint32_t rows;
    uint32_t channels;
    uint32_t groups;
    uint32_t cap;
    uint32_t buckets;
    uint32_t isHalf;
    uint32_t padBits;
    uint32_t pathKey;
    uint32_t blockDim;
};

inline uint32_t FloatToF32Bits(float v)
{
    FloatBits b{};
    b.f = v;
    return b.u;
}

inline uint16_t FloatToF16Bits(float v)
{
    const uint32_t bits = FloatToF32Bits(v);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000U);
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFU) - 127;
    const uint32_t mant = bits & 0x007FFFFFU;
    if (exp == 128)
    {
        return static_cast<uint16_t>(sign | 0x7C00U | ((mant != 0U) ? 0x0200U : 0U));
    }
    if (exp > 15)
    {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (exp < -14)
    {
        const int32_t shift = -14 - exp;
        if (shift > 10)
        {
            return sign;
        }
        const uint32_t sub = (0x00800000U | mant) >> static_cast<uint32_t>(shift + 13);
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(sub));
    }
    const uint32_t rounded = mant + 0x00000FFFU + ((mant >> 13) & 1U);
    if ((rounded & 0x00800000U) != 0U)
    {
        return static_cast<uint16_t>(sign | static_cast<uint16_t>((exp + 16) << 10));
    }
    return static_cast<uint16_t>(sign | static_cast<uint16_t>((exp + 15) << 10) | static_cast<uint16_t>(rounded >> 13));
}

inline uint32_t MinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

inline bool ValidateBucketArgs(int64_t batch, int64_t rows, int64_t channels, int64_t groups, int64_t cap,
                               int64_t buckets)
{
    if (batch < 0 || batch > kMaxBatch || rows < 0 || channels < 0 || channels > kMaxChannels)
    {
        return false;
    }
    if (buckets < 1 || buckets > kMaxBuckets || groups < 0 || groups > buckets || cap < 0)
    {
        return false;
    }
    if ((groups == 0) != (cap == 0))
    {
        return false;
    }
    if (rows > kMaxPayloadElements || cap > kMaxPayloadElements)
    {
        return false;
    }
    if (channels > 0 && rows * channels > kMaxPayloadElements)
    {
        return false;
    }
    const int64_t outRows = groups * cap;
    if (outRows > kMaxPayloadElements)
    {
        return false;
    }
    return channels == 0 || outRows * channels <= kMaxPayloadElements;
}

inline bool PlanBucketPackMask(int64_t batch, int64_t rows, int64_t channels, int64_t groups, int64_t cap,
                               int64_t buckets, bool isHalf, float padValue, uint32_t availableCores,
                               BucketPackMaskTilingPlan* plan)
{
    if (plan == nullptr || availableCores == 0U || !ValidateBucketArgs(batch, rows, channels, groups, cap, buckets))
    {
        return false;
    }
    *plan = BucketPackMaskTilingPlan{};
    plan->batch = static_cast<uint32_t>(batch);
    plan->rows = static_cast<uint32_t>(rows);
    plan->channels = static_cast<uint32_t>(channels);
    plan->groups = static_cast<uint32_t>(groups);
    plan->cap = static_cast<uint32_t>(cap);
    plan->buckets = static_cast<uint32_t>(buckets);
    plan->isHalf = isHalf ? 1U : 0U;
    plan->padBits = isHalf ? static_cast<uint32_t>(FloatToF16Bits(padValue)) : FloatToF32Bits(padValue);

    const uint32_t maxCores = MinU32(availableCores, 24U);
    if (plan->groups == 0U)
    {
        plan->pathKey = kPathEmpty;
        const uint32_t chunks = (plan->batch + 1023U) / 1024U;
        plan->blockDim = MinU32(maxCores, (chunks > 0U) ? chunks : 1U);
        return true;
    }
    if (plan->groups == 1U && plan->cap == plan->rows && plan->rows >= 256U)
    {
        plan->pathKey = kPathDenseSingle;
        const uint32_t rowChunks = (plan->rows + 127U) / 128U;
        plan->blockDim = MinU32(maxCores, (rowChunks > 0U) ? rowChunks : 1U);
        return true;
    }
    plan->pathKey = kPathGeneralPack;
    plan->blockDim = 1U;
    return true;
}

}  // namespace bucket_pack_mask

#endif  // TIME_SERIES_BUCKET_PACK_MASK_TILING_H
