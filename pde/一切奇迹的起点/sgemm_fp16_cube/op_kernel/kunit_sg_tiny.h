/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_SG_TINY_H
#define KUNIT_SG_TINY_H

#include "kunit_sg_types.h"

namespace sg_kunit {

#ifdef __DAV_C220_CUBE__
__aicore__ static inline void FlushCacheLinesF32(__gm__ float* base, int32_t count)
{
    for (int32_t i = 0; i < count; i += 16) {
        dcci(base + i, SINGLE_CACHE_LINE, CACHELINE_OUT);
    }
    if (count > 1) {
        dcci(base + count - 1, SINGLE_CACHE_LINE, CACHELINE_OUT);
    }
}

__aicore__ static inline float ComputeTinyDot(
    __gm__ float* pA, __gm__ float* pB,
    int32_t m, int32_t n, int32_t kDim, int32_t mDim, int32_t nDim,
    bool tA, bool tB)
{
    float acc = 0.0f;
    for (int32_t k = 0; k < kDim; ++k) {
        const int64_t aIdx = tA ? (static_cast<int64_t>(k) * mDim + m)
                                : (static_cast<int64_t>(m) * kDim + k);
        const int64_t bIdx = tB ? (static_cast<int64_t>(n) * kDim + k)
                                : (static_cast<int64_t>(k) * nDim + n);
        acc += pA[aIdx] * pB[bIdx];
    }
    return acc;
}

__aicore__ static inline void RunTinyScalarCube(
    GM_ADDR rawA, GM_ADDR rawB, GM_ADDR rawC, const SgKernelCfg& cfg)
{
    if (get_block_idx() != 0) {
        return;
    }
    __gm__ float* gmA = reinterpret_cast<__gm__ float*>(rawA);
    __gm__ float* gmB = reinterpret_cast<__gm__ float*>(rawB);
    __gm__ float* gmC = reinterpret_cast<__gm__ float*>(rawC);
    const int32_t nA = cfg.batch * cfg.m * cfg.k;
    const int32_t nB = cfg.batch * cfg.k * cfg.n;
    const int32_t nC = cfg.batch * cfg.m * cfg.n;
    FlushCacheLinesF32(gmA, nA);
    FlushCacheLinesF32(gmB, nB);
    const bool tA = (cfg.trFlags & 1U) != 0U;
    const bool tB = (cfg.trFlags & 2U) != 0U;
    for (int32_t b = 0; b < cfg.batch; ++b) {
        __gm__ float* pA = gmA + static_cast<int64_t>(b) * cfg.m * cfg.k;
        __gm__ float* pB = gmB + static_cast<int64_t>(b) * cfg.k * cfg.n;
        __gm__ float* pC = gmC + static_cast<int64_t>(b) * cfg.m * cfg.n;
        for (int32_t m = 0; m < cfg.m; ++m) {
            for (int32_t n = 0; n < cfg.n; ++n) {
                pC[static_cast<int64_t>(m) * cfg.n + n] =
                    ComputeTinyDot(pA, pB, m, n, cfg.k, cfg.m, cfg.n, tA, tB);
            }
        }
    }
    FlushCacheLinesF32(gmC, nC);
}
#endif

}

#endif
