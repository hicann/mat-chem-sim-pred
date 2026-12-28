/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef NEIGHBOR_LIST_PBC_FIXED_K_TILING_H
#define NEIGHBOR_LIST_PBC_FIXED_K_TILING_H

#include <cmath>
#include <cstdint>
#include <limits>

namespace nl_tiling {

constexpr float kDefaultRCut = 5.0f;
constexpr int64_t kDefaultK = 64;
constexpr int64_t kMaxK = 128;

struct Params {
    uint32_t b = 0;
    uint32_t n = 0;
    uint32_t k = static_cast<uint32_t>(kDefaultK);
    float rCut = kDefaultRCut;
    uint32_t blockDim = 1;
};

inline bool ValidateShapesAndCut(
    int64_t b, int64_t n, int64_t posDim2, int64_t boxB, int64_t boxR, int64_t boxC,
    float rCut, int64_t k)
{
    if (b <= 0 || n <= 0 || posDim2 != 3) return false;
    if (boxB != b || boxR != 3 || boxC != 3) return false;
    if (!std::isfinite(rCut) || rCut < 0.0f) return false;
    if (k < 1 || k > kMaxK) return false;
    return true;
}

inline bool ValidateAndCompute(
    int64_t b, int64_t n, int64_t posDim2, int64_t boxB, int64_t boxR, int64_t boxC,
    float rCut, int64_t k, int64_t maxCores, Params& out)
{
    if (!ValidateShapesAndCut(b, n, posDim2, boxB, boxR, boxC, rCut, k)) return false;
    const int64_t maxU32 = std::numeric_limits<uint32_t>::max();
    if (b > maxU32 || n > maxU32) return false;
    // CWE-190 fix: validate output element count in 64-bit arithmetic.
    const int64_t safeN = (n > 0) ? n : 1;
    if (b > std::numeric_limits<int64_t>::max() / safeN) return false;
    const int64_t bn = b * safeN;
    const int64_t safeK = (k > 0) ? k : 1;
    if (bn > std::numeric_limits<int64_t>::max() / safeK) return false;

    const int64_t cores = (maxCores > 0) ? maxCores : 1;
    const int64_t qGroups = (n + 7) / 8;
    int64_t blk = (qGroups < cores) ? qGroups : cores;
    if (blk < 1) blk = 1;
    out.b = static_cast<uint32_t>(b);
    out.n = static_cast<uint32_t>(n);
    out.k = static_cast<uint32_t>(k);
    out.rCut = rCut;
    out.blockDim = static_cast<uint32_t>(blk);
    return true;
}

}  // namespace nl_tiling

#endif  // NEIGHBOR_LIST_PBC_FIXED_K_TILING_H
