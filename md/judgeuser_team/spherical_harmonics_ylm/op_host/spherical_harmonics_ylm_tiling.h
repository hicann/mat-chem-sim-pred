/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SPHERICAL_HARMONICS_YLM_TILING_H
#define SPHERICAL_HARMONICS_YLM_TILING_H

#include <cstdint>
#include <limits>

namespace ylm_tiling {

constexpr int64_t kDefaultLmax = 3;
constexpr int64_t kMaxLmax = 4;

struct Params {
    int64_t b = 0;
    int64_t n = 0;
    int64_t k = 0;
    uint32_t totalDirs = 0;
    uint32_t lmax = static_cast<uint32_t>(kDefaultLmax);
    uint32_t outC = 16;
    uint32_t baseB8 = 0;
    uint32_t remB8 = 0;
    uint32_t blockDim = 1;
};

inline bool CheckTotalDirsOverflow(int64_t b, int64_t n, int64_t k, uint32_t& totalDirs)
{
    const int64_t safeN = (n > 0) ? n : 1;
    const int64_t safeK = (k > 0) ? k : 1;
    if (b > std::numeric_limits<int64_t>::max() / safeN) {
        return false;
    }
    const int64_t bn = b * safeN;
    if (bn > std::numeric_limits<int64_t>::max() / safeK) {
        return false;
    }
    const int64_t totalDirs64 = bn * safeK;
    if (totalDirs64 > std::numeric_limits<uint32_t>::max() / 25) {
        return false;
    }
    totalDirs = static_cast<uint32_t>(totalDirs64);
    return true;
}

inline uint32_t ComputeCoreCap(int64_t maxCores, uint32_t lm, uint64_t workBytes)
{
    uint32_t cap = (maxCores > 0) ? static_cast<uint32_t>(maxCores) : 1U;
    cap = (cap > 48U) ? 48U : cap;
    if (workBytes < (48ULL << 20U)) {
        const uint32_t lim = (lm == 4U) ? 20U : 24U;
        cap = (cap > lim) ? lim : cap;
    }
    return cap;
}

inline bool ValidateAndCompute(
    int64_t b, int64_t n, int64_t k, int64_t lastDim, int64_t lmax, int64_t maxCores, Params& out)
{
    if (b <= 0 || n <= 0 || k <= 0 || lastDim != 3 || lmax < 0 || lmax > kMaxLmax) {
        return false;
    }
    uint32_t totalDirs = 0U;
    if (!CheckTotalDirsOverflow(b, n, k, totalDirs)) {
        return false;
    }
    const uint32_t lm = static_cast<uint32_t>(lmax);
    const uint32_t outC = (lm + 1U) * (lm + 1U);
    const uint64_t workBytes = static_cast<uint64_t>(totalDirs) * (3ULL + outC) * 4ULL;
    const uint32_t cap = ComputeCoreCap(maxCores, lm, workBytes);
    const uint32_t totalB8 = (totalDirs + 7U) >> 3U;
    const uint32_t rawAc = (totalDirs <= 64U) ? 1U : ((totalB8 < cap) ? totalB8 : cap);
    const uint32_t ac = (rawAc > 0U) ? rawAc : 1U;
    out.b = b;
    out.n = n;
    out.k = k;
    out.totalDirs = totalDirs;
    out.lmax = lm;
    out.outC = outC;
    out.baseB8 = totalB8 / ac;
    out.remB8 = totalB8 % ac;
    out.blockDim = ac;
    return true;
}

}  // namespace ylm_tiling

#endif  // SPHERICAL_HARMONICS_YLM_TILING_H
