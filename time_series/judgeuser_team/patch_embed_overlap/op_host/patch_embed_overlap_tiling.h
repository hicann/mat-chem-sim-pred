/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PATCH_EMBED_OVERLAP_TILING_H
#define PATCH_EMBED_OVERLAP_TILING_H

#include <cstdint>
#include <cstring>
#include <limits>

namespace peo_tiling {

constexpr int64_t kDefaultPatchLen = 16;
constexpr int64_t kDefaultStride = 8;
constexpr int64_t kMinPatchLen = 2;
constexpr int64_t kMaxPatchLen = 512;

struct Params {
    int64_t b = 0;
    int64_t c = 0;
    int64_t l = 0;
    int64_t m = 0;
    int64_t p = 0;
    int64_t patchLen = kDefaultPatchLen;
    int64_t stride = kDefaultStride;
    uint32_t padLast = 0;
    uint32_t maskVal = 1;
    uint32_t stepUnit = 1;
    uint32_t baseB = 0;
    uint32_t remB = 0;
    uint32_t maskBaseB = 0;
    uint32_t maskRemB = 0;
    uint32_t blockDim = 1;
};

inline uint32_t StepFor64B(uint32_t elems)
{
    if ((elems & 15U) == 0U) return 1U;
    if ((elems & 7U) == 0U) return 2U;
    if ((elems & 3U) == 0U) return 4U;
    if ((elems & 1U) == 0U) return 8U;
    return 16U;
}

inline bool ParsePad(const char* padStr, uint32_t& padLast)
{
    if (padStr == nullptr || padStr[0] == '\0' || std::strcmp(padStr, "zero") == 0) {
        padLast = 0U;
        return true;
    }
    if (std::strcmp(padStr, "last") == 0) {
        padLast = 1U;
        return true;
    }
    return false;
}

inline bool CheckShapeOverflow(int64_t b, int64_t c, int64_t l, int64_t patchLen, int64_t stride,
                               int64_t& m, int64_t& p)
{
    const int64_t safeC = (c > 0) ? c : 1;
    if (b > std::numeric_limits<int64_t>::max() / safeC) return false;
    m = b * c;
    const int64_t safeS = (stride > 0) ? stride : 1;
    p = (l < patchLen) ? 1 : ((l - patchLen) / safeS + 1);
    const int64_t maxU32 = std::numeric_limits<uint32_t>::max();
    if (m > maxU32 || l > maxU32 || p > maxU32) return false;
    const int64_t safeP = (p > 0) ? p : 1;
    const int64_t safeD = (patchLen > 0) ? patchLen : 1;
    if (m > std::numeric_limits<int64_t>::max() / safeP) return false;
    return (m * p) <= std::numeric_limits<int64_t>::max() / safeD;
}

inline bool FillPartition(int64_t maxCores, uint32_t uD, Params& out)
{
    const uint32_t stepUnit = StepFor64B(uD);
    const uint64_t safeStep = (stepUnit > 0U) ? static_cast<uint64_t>(stepUnit) : 1ULL;
    const uint64_t totalMP = static_cast<uint64_t>(out.m) * static_cast<uint64_t>(out.p);
    const uint64_t workItems = (out.l < out.patchLen) ? static_cast<uint64_t>(out.m) : totalMP;
    const uint64_t blocks = (workItems + safeStep - 1ULL) / safeStep;
    const uint64_t maskBlocks64 = (totalMP + 63ULL) / 64ULL;
    const uint64_t ioBytes = totalMP * static_cast<uint64_t>(uD) * 8ULL + totalMP;
    const uint64_t cores = static_cast<uint64_t>((maxCores > 0) ? maxCores : 1);
    uint64_t want = (ioBytes + 24575ULL) / 24576ULL;
    want = (want < 1ULL) ? 1ULL : want;
    want = (want > cores) ? cores : want;
    want = (want > blocks) ? blocks : want;
    want = (want < 1ULL) ? 1ULL : want;
    const uint64_t maxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    if (blocks > maxU32 || maskBlocks64 > maxU32) return false;
    out.stepUnit = stepUnit;
    out.blockDim = static_cast<uint32_t>(want);
    out.baseB = static_cast<uint32_t>(blocks / want);
    out.remB = static_cast<uint32_t>(blocks % want);
    out.maskBaseB = static_cast<uint32_t>(maskBlocks64 / want);
    out.maskRemB = static_cast<uint32_t>(maskBlocks64 % want);
    return true;
}

inline bool ValidateAndCompute(
    int64_t b, int64_t c, int64_t l, int64_t patchLen, int64_t stride,
    const char* padStr, int64_t maxCores, Params& out)
{
    uint32_t padLast = 0U;
    if (b <= 0 || c <= 0 || l <= 0 || patchLen < kMinPatchLen || patchLen > kMaxPatchLen ||
        stride < 1 || stride > patchLen || !ParsePad(padStr, padLast)) {
        return false;
    }
    int64_t m = 0;
    int64_t p = 0;
    // CWE-190 fix: validate all products in 64-bit before narrowing to uint32_t.
    if (!CheckShapeOverflow(b, c, l, patchLen, stride, m, p)) {
        return false;
    }
    out.b = b;
    out.c = c;
    out.l = l;
    out.m = m;
    out.p = p;
    out.patchLen = patchLen;
    out.stride = stride;
    out.padLast = padLast;
    out.maskVal = (l < patchLen) ? 0U : 1U;
    return FillPartition(maxCores, static_cast<uint32_t>(patchLen), out);
}

}  // namespace peo_tiling

#endif  // PATCH_EMBED_OVERLAP_TILING_H
