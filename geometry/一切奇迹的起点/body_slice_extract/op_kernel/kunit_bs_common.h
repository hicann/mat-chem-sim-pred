/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_BS_COMMON_H
#define KUNIT_BS_COMMON_H

#include <cstdint>
#include "kernel_operator.h"

namespace kunit_bs {

constexpr uint32_t kModeNoop = 0U;
constexpr uint32_t kModeTiny = 1U;
constexpr uint32_t kModeBlock = 2U;
constexpr uint32_t kModeGeneral = 3U;
constexpr uint32_t kSlotBytes = 32768U;
constexpr uint32_t kSlotWords = kSlotBytes >> 2U;
constexpr uint32_t kChunkBlks = kSlotBytes >> 5U;

struct BsSliceDesc {
    int64_t batch;
    int64_t inD0;
    int64_t inD1;
    int64_t inD2;
    int64_t outS0;
    int64_t outS1;
    int64_t outS2;
    uint32_t dispatchMode;
    uint32_t padBits;
    bool isPad;
    bool isFp16;
};

struct BsAxisPlan {
    int64_t effStart;
    int64_t effStep;
    int64_t validBeg;
    int64_t validEnd;
};

#if defined(__CCE_AICORE__) && !defined(__DAV_C220_CUBE__) && !defined(__DAV_C310_CUBE__)
#if !defined(__DAV_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

static __aicore__ inline void BsResolveCropAxis(
    int64_t start, int64_t step, int64_t dimN, int64_t outN, BsAxisPlan& plan)
{
    int64_t s = start;
    if (step > 0LL && s < 0LL) {
        if (step == 0LL) {
            return;
        }
        int64_t k = (-s + step - 1LL) / step;
        s += k * step;
    } else if (step < 0LL && s >= dimN) {
        int64_t absStep = -step;
        if (absStep == 0LL) {
            return;
        }
        int64_t k = (s - (dimN - 1LL) + absStep - 1LL) / absStep;
        s += k * step;
    }
    plan.effStart = s;
    plan.effStep = step;
    plan.validBeg = 0LL;
    plan.validEnd = outN;
}

static __aicore__ inline void BsResolvePadBounds(
    int64_t start, int64_t step, int64_t dimN, int64_t outN, int64_t& lo, int64_t& hi)
{
    lo = 0LL;
    hi = outN - 1LL;
    if (step > 0LL) {
        if (start >= dimN || step == 0LL) {
            lo = 0LL;
            hi = -1LL;
            return;
        }
        lo = (start >= 0LL) ? 0LL : ((-start + step - 1LL) / step);
        hi = (dimN - 1LL - start) / step;
        return;
    }
    if (step < 0LL) {
        int64_t absStep = -step;
        if (start < 0LL || absStep == 0LL) {
            lo = 0LL;
            hi = -1LL;
            return;
        }
        lo = (start < dimN) ? 0LL : ((start - (dimN - 1LL) + absStep - 1LL) / absStep);
        hi = start / absStep;
        return;
    }
    if (start < 0LL || start >= dimN) {
        lo = 0LL;
        hi = -1LL;
    }
}

static __aicore__ inline void BsResolveAxis(
    int32_t stRaw, int32_t spRaw, int64_t dimN, int64_t outN, bool isPad, BsAxisPlan& plan)
{
    int64_t s = static_cast<int64_t>(stRaw);
    int64_t t = static_cast<int64_t>(spRaw);
    if (s < 0LL) {
        s += dimN;
    }
    if (!isPad) {
        BsResolveCropAxis(s, t, dimN, outN, plan);
        return;
    }
    plan.effStart = s;
    plan.effStep = t;
    int64_t lo = 0LL;
    int64_t hi = -1LL;
    BsResolvePadBounds(s, t, dimN, outN, lo, hi);
    if (lo < 0LL) {
        lo = 0LL;
    }
    if (hi >= outN) {
        hi = outN - 1LL;
    }
    plan.validBeg = lo;
    plan.validEnd = (lo <= hi) ? (hi + 1LL) : lo;
}

static __aicore__ inline void BsDcciSpan(const __gm__ void* ptr, uint32_t nbytes)
{
    if (nbytes == 0U) {
        return;
    }
    uint64_t base = reinterpret_cast<uint64_t>(ptr);
    uint64_t lo = base & ~127ULL;
    uint64_t hi = (base + static_cast<uint64_t>(nbytes) - 1ULL) & ~127ULL;
#pragma unroll(1)
    for (uint64_t cur = lo; cur <= hi; cur += 128ULL) {
        dcci(reinterpret_cast<__gm__ uint64_t*>(cur), SINGLE_CACHE_LINE, CACHELINE_OUT);
    }
}

static __aicore__ inline void BsLoadUbExact(
    __ubuf__ uint8_t* dst, const __gm__ uint8_t* src, uint32_t nbytes)
{
    uint64_t addr = reinterpret_cast<uint64_t>(src);
    if (((addr & 31ULL) == 0ULL) && ((nbytes & 31U) == 0U)) {
        copy_gm_to_ubuf(
            reinterpret_cast<__ubuf__ uint32_t*>(dst),
            reinterpret_cast<__gm__ uint32_t*>(const_cast<__gm__ uint8_t*>(src)),
            0, 1, static_cast<uint16_t>(nbytes >> 5U), 0, 0);
        return;
    }
    if (((addr & 3ULL) == 0ULL) && ((nbytes & 3U) == 0U)) {
        copy_gm_to_ubuf_align_b32(
            reinterpret_cast<__ubuf__ uint32_t*>(dst),
            reinterpret_cast<__gm__ uint32_t*>(const_cast<__gm__ uint8_t*>(src)),
            0, 1, nbytes, 0, 0, 0, 0);
        return;
    }
    copy_gm_to_ubuf_align_b16(
        reinterpret_cast<__ubuf__ uint16_t*>(dst),
        reinterpret_cast<__gm__ uint16_t*>(const_cast<__gm__ uint8_t*>(src)),
        0, 1, nbytes, 0, 0, 0, 0);
}

static __aicore__ inline void BsStoreUbExact(
    __gm__ uint8_t* dst, __ubuf__ uint8_t* src, uint32_t nbytes, bool isFp16)
{
    uint64_t addr = reinterpret_cast<uint64_t>(dst);
    if (((addr & 31ULL) == 0ULL) && ((nbytes & 31U) == 0U)) {
        copy_ubuf_to_gm(
            reinterpret_cast<__gm__ uint32_t*>(dst),
            reinterpret_cast<__ubuf__ uint32_t*>(src),
            0, 1, static_cast<uint16_t>(nbytes >> 5U), 0, 0);
        return;
    }
    bool align32 = ((addr & 3ULL) == 0ULL) && ((nbytes & 3U) == 0U);
    if (!isFp16 || align32) {
        copy_ubuf_to_gm_align_b32(
            reinterpret_cast<__gm__ uint32_t*>(dst),
            reinterpret_cast<__ubuf__ uint32_t*>(src),
            0, 1, nbytes, 0, 0, 0, 0);
        return;
    }
    copy_ubuf_to_gm_align_b16(
        reinterpret_cast<__gm__ uint16_t*>(dst),
        reinterpret_cast<__ubuf__ uint16_t*>(src),
        0, 1, nbytes, 0, 0, 0, 0);
}

static __aicore__ inline void BsFillUbWords(
    __ubuf__ uint32_t* dst, uint32_t nbytes, uint32_t pattern)
{
    uint32_t nw = (nbytes + 3U) >> 2U;
#pragma unroll(1)
    for (uint32_t wi = 0U; wi < nw; ++wi) {
        dst[wi] = pattern;
    }
}

#endif
#endif

}

#endif
