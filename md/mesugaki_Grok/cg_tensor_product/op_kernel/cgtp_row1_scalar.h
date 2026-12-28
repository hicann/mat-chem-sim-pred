/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "cgtp_common.h"

namespace cg_v19 {

#if !defined(__DAV_C220_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

static __attribute__((always_inline)) __aicore__ inline float Row1Dot33(
    const __ubuf__ float* wr, float a0, float a1, float a2, float b0, float b1, float b2) {
    float t0 = (cg_exact::StrictMul(wr[0], b0) + cg_exact::StrictMul(wr[1], b1)) + cg_exact::StrictMul(wr[2], b2);
    float t1 = (cg_exact::StrictMul(wr[3], b0) + cg_exact::StrictMul(wr[4], b1)) + cg_exact::StrictMul(wr[5], b2);
    float t2 = (cg_exact::StrictMul(wr[6], b0) + cg_exact::StrictMul(wr[7], b1)) + cg_exact::StrictMul(wr[8], b2);
    return (cg_exact::StrictMul(t0, a0) + cg_exact::StrictMul(t1, a1)) + cg_exact::StrictMul(t2, a2);
}

static __attribute__((always_inline)) __aicore__ inline float Row1Dot31(
    const __ubuf__ float* wr, float a0, float a1, float a2, float b0) {
    return (cg_exact::StrictMul(cg_exact::StrictMul(wr[0], b0), a0) +
            cg_exact::StrictMul(cg_exact::StrictMul(wr[1], b0), a1)) +
           cg_exact::StrictMul(cg_exact::StrictMul(wr[2], b0), a2);
}

static __attribute__((always_inline)) __aicore__ inline float Row1Dot13(
    const __ubuf__ float* wr, float a0, float b0, float b1, float b2) {
    return cg_exact::StrictMul(
        (cg_exact::StrictMul(wr[0], b0) + cg_exact::StrictMul(wr[1], b1)) + cg_exact::StrictMul(wr[2], b2), a0);
}

static __attribute__((always_inline)) __aicore__ inline void Row1ApplyPath(
    const __ubuf__ float* wp, const __ubuf__ float* aloc, const __ubuf__ float* bloc,
    __ubuf__ float* oloc, uint32_t oo, uint32_t moCnt, uint32_t ca, uint32_t cb, bool addMode) {
    if (ca == 3U && cb == 3U) {
        float a0 = aloc[0], a1 = aloc[1], a2 = aloc[2];
        float b0 = bloc[0], b1 = bloc[1], b2 = bloc[2];
        for (uint32_t mo = 0U; mo < moCnt; ++mo) {
            float v = Row1Dot33(wp + mo * 9U, a0, a1, a2, b0, b1, b2);
            oloc[oo + mo] = addMode ? (oloc[oo + mo] + v) : v;
        }
    } else if (ca == 3U) {
        float a0 = aloc[0], a1 = aloc[1], a2 = aloc[2], b0 = bloc[0];
        for (uint32_t mo = 0U; mo < moCnt; ++mo) {
            float v = Row1Dot31(wp + mo * 3U, a0, a1, a2, b0);
            oloc[oo + mo] = addMode ? (oloc[oo + mo] + v) : v;
        }
    } else if (cb == 3U) {
        float a0 = aloc[0], b0 = bloc[0], b1 = bloc[1], b2 = bloc[2];
        for (uint32_t mo = 0U; mo < moCnt; ++mo) {
            float v = Row1Dot13(wp + mo * 3U, a0, b0, b1, b2);
            oloc[oo + mo] = addMode ? (oloc[oo + mo] + v) : v;
        }
    } else {
        float v = cg_exact::StrictMul(cg_exact::StrictMul(wp[0], bloc[0]), aloc[0]);
        oloc[0] = addMode ? (oloc[0] + v) : v;
    }
}

static __attribute__((always_inline)) __aicore__ inline void Row1StoreOut(
    GM_ADDR out, __ubuf__ float* oloc, uint32_t width) {
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    StoreBytesB32(out, oloc, width * 4U);
}

static __attribute__((always_inline)) __aicore__ inline bool Row1ValidPairOrder(
    int32_t lo0, int32_t lo1, int32_t o0, int32_t o1, uint32_t m0, uint32_t m1, bool sameLo) {
    if (sameLo) return o0 == 0 && o1 == 0;
    if (lo0 < lo1) return o0 == 0 && o1 == static_cast<int32_t>(m0);
    return o1 == 0 && o0 == static_cast<int32_t>(m1);
}

static __attribute__((always_inline)) __aicore__ inline bool Row1ValidateP2(
    const __ubuf__ int32_t* ploc, const Params& p, int32_t limit,
    uint32_t& m0, uint32_t& m1, uint32_t& oo0, uint32_t& oo1, bool& sameLo) {
    int32_t lo0 = ploc[0], oa0 = ploc[1], ob0 = ploc[2], o0 = ploc[3];
    int32_t lo1 = ploc[4], oa1 = ploc[5], ob1 = ploc[6], o1 = ploc[7];
    if (lo0 < 0 || lo0 > limit || oa0 != 0 || ob0 != 0) return false;
    if (lo1 < 0 || lo1 > limit || oa1 != 0 || ob1 != 0) return false;
    m0 = static_cast<uint32_t>(2 * lo0 + 1);
    m1 = static_cast<uint32_t>(2 * lo1 + 1);
    sameLo = (lo0 == lo1);
    uint32_t expW = sameLo ? m0 : (m0 + m1);
    uint32_t maxM = (m0 > m1) ? m0 : m1;
    if (expW != p.width || maxM > p.wm) return false;
    if (!Row1ValidPairOrder(lo0, lo1, o0, o1, m0, m1, sameLo)) return false;
    oo0 = static_cast<uint32_t>(o0);
    oo1 = static_cast<uint32_t>(o1);
    return true;
}

static __attribute__((always_inline)) __aicore__ inline void Row1RunP1(
    const __ubuf__ int32_t* ploc, const __ubuf__ float* aloc, const __ubuf__ float* bloc,
    const __ubuf__ float* wloc, __ubuf__ float* oloc, GM_ADDR out, const Params& p, int32_t limit) {
    int32_t lo = ploc[0], oa = ploc[1], ob = ploc[2], oo = ploc[3];
    uint32_t moCnt = static_cast<uint32_t>(2 * lo + 1);
    if (lo < 0 || lo > limit || oa != 0 || ob != 0 || oo != 0 || moCnt != p.width || moCnt > p.wm) return;
    Row1ApplyPath(wloc, aloc, bloc, oloc, 0U, moCnt, p.ca, p.cb, false);
    Row1StoreOut(out, oloc, p.width);
}

static __attribute__((always_inline)) __aicore__ inline void Row1RunP2(
    const __ubuf__ int32_t* ploc, const __ubuf__ float* aloc, const __ubuf__ float* bloc,
    const __ubuf__ float* wloc, __ubuf__ float* oloc, GM_ADDR out, const Params& p, int32_t limit, uint32_t nw) {
    uint32_t m0 = 0U, m1 = 0U, oo0 = 0U, oo1 = 0U;
    bool sameLo = false;
    if (!Row1ValidateP2(ploc, p, limit, m0, m1, oo0, oo1, sameLo)) return;
    Row1ApplyPath(wloc, aloc, bloc, oloc, oo0, m0, p.ca, p.cb, false);
    Row1ApplyPath(wloc + nw, aloc, bloc, oloc, oo1, m1, p.ca, p.cb, sameLo);
    Row1StoreOut(out, oloc, p.width);
}

static __attribute__((always_inline)) __aicore__ inline void RunRow1ScalarNpu(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out, const Params& p) {
    __ubuf__ int32_t* ploc = UbAt<int32_t>(0x0000U);
    __ubuf__ float* aloc   = UbAt<float>(0x0080U);
    __ubuf__ float* bloc   = UbAt<float>(0x0100U);
    __ubuf__ float* oloc   = UbAt<float>(0x0180U);
    __ubuf__ float* wloc   = UbAt<float>(0x0200U);

    uint32_t nw = p.wm * p.ca * p.cb;
    Load32B(ploc, path, p.paths * 16U);
    Load32B(wloc, w, p.paths * nw * 4U);
    Load32B(aloc, a, p.ca * 4U);
    Load32B(bloc, b, p.cb * 4U);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    int32_t limit = (static_cast<int32_t>(p.ca + p.cb) - 2) / 2;
    if (p.paths == 1U) {
        Row1RunP1(ploc, aloc, bloc, wloc, oloc, out, p, limit);
        return;
    }
    if (p.paths == 2U) {
        Row1RunP2(ploc, aloc, bloc, wloc, oloc, out, p, limit, nw);
        return;
    }
    uint32_t offsets[5];
    uint32_t seenMask = 0U;
    if (!ValidatePathsUb(ploc, p, offsets, seenMask)) return;
    for (uint32_t o = 0U; o < p.width; ++o) oloc[o] = 0.0f;
    for (uint32_t j = 0U; j < p.paths; ++j) {
        uint32_t oo = static_cast<uint32_t>(ploc[j * 4U + 3U]);
        uint32_t moCnt = static_cast<uint32_t>(2 * ploc[j * 4U] + 1);
        Row1ApplyPath(wloc + j * nw, aloc, bloc, oloc, oo, moCnt, p.ca, p.cb, true);
    }
    Row1StoreOut(out, oloc, p.width);
}

#endif  // !__DAV_C220_CUBE__ && !ASCENDC_CPU_DEBUG

}  // namespace cg_v19
