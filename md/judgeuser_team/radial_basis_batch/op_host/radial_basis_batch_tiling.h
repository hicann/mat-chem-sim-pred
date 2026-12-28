/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RADIAL_BASIS_BATCH_TILING_H
#define RADIAL_BASIS_BATCH_TILING_H

#include <cmath>
#include <cstdint>
#include <limits>

namespace rbf_tiling {

constexpr float kDefaultRc = 5.0f;
constexpr float kDefaultRmin = 0.5f;
constexpr int64_t kDefaultNb = 8;
constexpr int64_t kDefaultP = 5;

struct Params {
    int64_t b = 0;
    int64_t n = 0;
    int64_t k = 0;
    int64_t totalSlots = 0;
    int64_t slotAlign = 16;
    int32_t dtype = 0;
    uint32_t uNb = 8;
    int32_t pOrder = 5;
    float rc = kDefaultRc;
    float rmin = kDefaultRmin;
    float negSpInvRc = 0.0f;
    float invSpan = 0.0f;
    uint32_t blockDim = 1;
};

inline bool CheckRbfArgs(
    int64_t b, int64_t n, int64_t k, int32_t dtype, float rc, float rmin, int64_t nb, int64_t p)
{
    if (b <= 0 || n <= 0 || k <= 0 || (dtype != 0 && dtype != 1)) {
        return false;
    }
    if (!std::isfinite(rc) || !std::isfinite(rmin) || !(rmin >= 0.0f) || !(rmin < rc)) {
        return false;
    }
    return nb >= 1 && nb <= 16 && (p == 4 || p == 5);
}

inline bool CheckSlotOverflow(int64_t b, int64_t n, int64_t k, int64_t nb, int64_t& totalSlots)
{
    const int64_t safeN = (n > 0) ? n : 1;
    const int64_t safeK = (k > 0) ? k : 1;
    const int64_t safeNb4 = (nb > 0) ? (nb * 4) : 1;
    if (b > std::numeric_limits<int64_t>::max() / safeN) {
        return false;
    }
    const int64_t bn = b * safeN;
    if (bn > std::numeric_limits<int64_t>::max() / safeK) {
        return false;
    }
    totalSlots = bn * safeK;
    return totalSlots <= std::numeric_limits<int64_t>::max() / safeNb4;
}

inline bool ValidateAndCompute(
    int64_t b, int64_t n, int64_t k, int32_t dtype,
    float rc, float rmin, int64_t nb, int64_t p, int64_t maxCores, Params& out)
{
    int64_t totalSlots = 0;
    if (!CheckRbfArgs(b, n, k, dtype, rc, rmin, nb, p) || !CheckSlotOverflow(b, n, k, nb, totalSlots)) {
        return false;
    }
    const double spanD = static_cast<double>(rc) - static_cast<double>(rmin);
    const double safeSpan = (spanD > 0.0) ? spanD : 1.0;
    const double safeRc = (rc > 0.0f) ? static_cast<double>(rc) : 1.0;
    const double safeP = (p > 0) ? static_cast<double>(p) : 1.0;
    constexpr double kPiD = 3.14159265358979323846;
    const double spD = std::pow(std::sqrt(2.0 / safeSpan) * kPiD / safeSpan, 1.0 / safeP);
    const int64_t slotAlign = 16;
    const int64_t numGroups = (totalSlots + slotAlign - 1) / slotAlign;
    const int64_t cores = (maxCores > 0) ? maxCores : 1;
    const int64_t elemBytes = (dtype == 1) ? 2 : 4;
    const int64_t ioBytes = totalSlots * (elemBytes + 4 + nb * elemBytes);
    const int64_t cap = (ioBytes <= (64LL << 20) && cores > 24) ? 24 : cores;
    const int64_t rawBlk = (totalSlots <= 1024) ? 1 : ((numGroups < cap) ? numGroups : cap);
    out.b = b;
    out.n = n;
    out.k = k;
    out.totalSlots = totalSlots;
    out.slotAlign = slotAlign;
    out.dtype = dtype;
    out.uNb = static_cast<uint32_t>(nb);
    out.pOrder = static_cast<int32_t>(p);
    out.rc = rc;
    out.rmin = rmin;
    out.negSpInvRc = static_cast<float>(-spD / safeRc);
    out.invSpan = static_cast<float>(1.0 / safeSpan);
    out.blockDim = static_cast<uint32_t>((rawBlk < 1) ? 1 : rawBlk);
    return true;
}

}  // namespace rbf_tiling

#endif  // RADIAL_BASIS_BATCH_TILING_H
