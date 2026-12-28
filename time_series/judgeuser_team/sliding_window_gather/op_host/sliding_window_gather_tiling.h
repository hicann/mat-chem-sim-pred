/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SLIDING_WINDOW_GATHER_TILING_H
#define SLIDING_WINDOW_GATHER_TILING_H

#include <cstdint>
#include <limits>

namespace swg_tiling {

constexpr int64_t kMaxWin = 8192;
constexpr int64_t kMaxDilation = 64;
constexpr int64_t kDefaultWin = 1024;
constexpr int64_t kDefaultStride = 256;
constexpr int64_t kDefaultDilation = 1;

struct Params {
    int64_t n = 0;
    int64_t c = 0;
    int64_t win = kDefaultWin;
    int64_t stride = kDefaultStride;
    int64_t dilation = kDefaultDilation;
    int64_t p = 0;
    uint32_t blockDim = 1;
};

inline uint32_t ComputeBlockDim(int64_t p, int64_t win, int64_t c, int64_t maxCores)
{
    if (p <= 0) {
        return 1U;
    }
    const int64_t cores = (maxCores > 0) ? maxCores : 1;
    const int64_t totalElems = p * win * c;
    const int64_t ioBytes = totalElems * 8 + p * win * 4;
    int64_t needed = (ioBytes + 16383) / 16384;
    if (needed < 1) {
        needed = 1;
    }
    if (needed > p) {
        needed = p;
    }
    if (needed > cores) {
        needed = cores;
    }
    return static_cast<uint32_t>(needed);
}

inline bool CheckOverflow(int64_t p, int64_t win, int64_t c)
{
    if (p <= 0) {
        return true;
    }
    if (win <= 0 || c <= 0) {
        return false;
    }
    const int64_t safeWin = (win != 0) ? win : 1;
    if (p > std::numeric_limits<int64_t>::max() / safeWin) {
        return false;
    }
    const int64_t pWin = p * win;
    const int64_t safeC = (c != 0) ? c : 1;
    return pWin <= std::numeric_limits<int64_t>::max() / safeC;
}

inline bool ValidateAndCompute(
    int64_t n, int64_t c, int64_t win, int64_t stride, int64_t dilation, int64_t maxCores, Params& out)
{
    if (n < 0 || c <= 0 || win < 1 || win > kMaxWin || stride < 1 || dilation < 1 || dilation > kMaxDilation) {
        return false;
    }
    // CWE-190 fix: compute span and output element counts in 64-bit arithmetic before narrowing.
    const int64_t span = (win - 1) * dilation + 1;
    const int64_t p = (n >= span) ? ((n - span) / stride + 1) : 0;
    const int64_t maxInt32 = std::numeric_limits<int32_t>::max();
    if (c > maxInt32 || p > maxInt32 || n > maxInt32 || !CheckOverflow(p, win, c)) {
        return false;
    }
    out.n = n;
    out.c = c;
    out.win = win;
    out.stride = stride;
    out.dilation = dilation;
    out.p = p;
    out.blockDim = ComputeBlockDim(p, win, c, maxCores);
    return true;
}

}  // namespace swg_tiling

#endif  // SLIDING_WINDOW_GATHER_TILING_H
