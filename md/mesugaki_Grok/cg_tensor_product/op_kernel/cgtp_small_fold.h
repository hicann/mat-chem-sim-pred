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

#include "cgtp_small_33_common.h"

namespace cg_v19 {

#if !defined(__DAV_C220_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

constexpr uint32_t F_WRAW_ADDR = 0x05400U;

struct FoldPathState {
    Small33GroupMasks m;
    uint32_t colGPacked;
    uint32_t maxLayers;
};

static __attribute__((always_inline)) __aicore__ inline void FoldComputeRn2(
    __ubuf__ float* a0, __ubuf__ float* a1, __ubuf__ float* a2,
    __ubuf__ float* b0, __ubuf__ float* b1, __ubuf__ float* b2) {
    __ubuf__ float* tmpA = UbAt<float>(0x01700U), *tmpB = UbAt<float>(0x01800U);
    __ubuf__ float* wEffSq = UbAt<float>(0x01900U), *outSoa = UbAt<float>(0x02400U);
    __ubuf__ float* out1 = UbAt<float>(0x03500U), *outAos = UbAt<float>(0x04600U);
    vmul(tmpA, a0, a0, 1, 1, 1, 1, 8, 8, 8);
    vmul(tmpB, b0, b0, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(out1,   a1, a1, 1, 1, 1, 1, 8, 8, 8);
    vmul(outAos, b1, b1, 1, 1, 1, 1, 8, 8, 8);
    vmul(outSoa, a2, a2, 1, 1, 1, 1, 8, 8, 8);
    vmul(wEffSq, b2, b2, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(tmpA, tmpA, out1,   1, 1, 1, 1, 8, 8, 8);
    vadd(tmpB, tmpB, outAos, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(tmpA, tmpA, outSoa, 1, 1, 1, 1, 8, 8, 8);
    vadd(tmpB, tmpB, wEffSq, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(UbAt<float>(0x01600U), tmpA, tmpB, 1, 1, 1, 1, 8, 8, 8);
}

static __attribute__((always_inline)) __aicore__ inline void FoldDeintAndAbRn2(uint32_t nr) {
    __ubuf__ float* asoa_p = UbAt<float>(0x01000U), *bsoa_p = UbAt<float>(0x01300U);
    __ubuf__ float* ab = UbAt<float>(0x07800U);
    __ubuf__ float* a0 = asoa_p, *a1 = asoa_p + 64U, *a2 = asoa_p + 128U;
    __ubuf__ float* b0 = bsoa_p, *b1 = bsoa_p + 64U, *b2 = bsoa_p + 128U;
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    Deint3PairUb(a0, a1, a2, b0, b1, b2, UbAt<float>(0x00800U), UbAt<float>(0x00C00U), nr,
                 UbAt<uint64_t>(0x00400U), UbAt<uint64_t>(0x00420U), UbAt<uint64_t>(0x00440U));
    pipe_barrier(PIPE_V);
    VecMaskN(nr);
    vmul(ab + 0U * 128U, a0, b0, 1, 1, 1, 1, 8, 8, 8);
    vmul(ab + 1U * 128U, a0, b1, 1, 1, 1, 1, 8, 8, 8);
    vmul(ab + 2U * 128U, a0, b2, 1, 1, 1, 1, 8, 8, 8);
    vmul(ab + 3U * 128U, a1, b0, 1, 1, 1, 1, 8, 8, 8);
    vmul(ab + 4U * 128U, a1, b1, 1, 1, 1, 1, 8, 8, 8);
    vmul(ab + 5U * 128U, a1, b2, 1, 1, 1, 1, 8, 8, 8);
    vmul(ab + 6U * 128U, a2, b0, 1, 1, 1, 1, 8, 8, 8);
    vmul(ab + 7U * 128U, a2, b1, 1, 1, 1, 1, 8, 8, 8);
    vmul(ab + 8U * 128U, a2, b2, 1, 1, 1, 1, 8, 8, 8);
    FoldComputeRn2(a0, a1, a2, b0, b1, b2);
}

static __attribute__((always_inline)) __aicore__ inline bool FoldPopulateGroup(
    const __ubuf__ int32_t* ploc, __ubuf__ uint32_t* wOff, __ubuf__ float* gcFUb,
    uint64_t gMask, uint32_t gCnt, uint32_t offG, uint32_t gIdx, uint32_t nw4, uint32_t& colGPacked) {
    if (gCnt == 0U) return true;
    uint32_t moCnt = 2U * gIdx + 1U;
    float gcF = static_cast<float>(static_cast<int32_t>(gCnt));
    for (uint32_t mo = 0U; mo < moCnt; ++mo) {
        gcFUb[offG + mo] = gcF;
        colGPacked |= (gIdx << (2U * (offG + mo)));
    }
    uint32_t L = 0U;
    while (gMask) {
        uint32_t pid = static_cast<uint32_t>(__builtin_ctzll(gMask));
        gMask &= (gMask - 1ULL);
        if (ploc[pid * 4U + 3U] != static_cast<int32_t>(offG)) return false;
        uint32_t baseB = pid * nw4, baseS = L * 16U + offG;
        for (uint32_t mo = 0U; mo < moCnt; ++mo) wOff[baseS + mo] = baseB + mo * 36U;
        ++L;
    }
    return true;
}

static __attribute__((always_inline)) __aicore__ inline bool FoldPopulateAllGroups(
    const __ubuf__ int32_t* ploc, __ubuf__ uint32_t* wOff, const Params& p,
    uint32_t seenMask, int32_t maxlo, uint32_t nw, FoldPathState& st) {
    st.m.off0 = 0U;
    st.m.off1 = (seenMask & 1U) ? 1U : 0U;
    st.m.off2 = st.m.off1 + ((seenMask & 2U) ? 3U : 0U);
    uint32_t expW = st.m.off2 + ((seenMask & 4U) ? 5U : 0U);
    if (expW != p.width || static_cast<uint32_t>(2 * maxlo + 1) > p.wm) return false;
    st.maxLayers = (st.m.gCnt0 > st.m.gCnt1) ? st.m.gCnt0 : st.m.gCnt1;
    if (st.m.gCnt2 > st.maxLayers) st.maxLayers = st.m.gCnt2;
    __ubuf__ float* gcFUb = UbAt<float>(0x01A00U);
    uint32_t nw4 = nw * 4U;
    if (!FoldPopulateGroup(ploc, wOff, gcFUb, st.m.gMask0, st.m.gCnt0, st.m.off0, 0U, nw4, st.colGPacked)) return false;
    if (!FoldPopulateGroup(ploc, wOff, gcFUb, st.m.gMask1, st.m.gCnt1, st.m.off1, 1U, nw4, st.colGPacked)) return false;
    return FoldPopulateGroup(ploc, wOff, gcFUb, st.m.gMask2, st.m.gCnt2, st.m.off2, 2U, nw4, st.colGPacked);
}

static __attribute__((always_inline)) __aicore__ inline bool FoldParsePathsAndWOff(
    const __ubuf__ int32_t* ploc, __ubuf__ uint32_t* wOff, const Params& p, uint32_t nw, FoldPathState& st) {
    st = {{0ULL, 0ULL, 0ULL, 0U, 0U, 0U, 0U, 0U, 0U}, 0U, 0U};
    uint32_t seenMask = 0U;
    int32_t maxlo = -1;
    for (uint32_t j = 0U; j < p.paths; ++j) {
        int32_t lo = ploc[j * 4U], oa = ploc[j * 4U + 1U], ob = ploc[j * 4U + 2U];
        if (lo < 0 || lo > 2 || oa != 0 || ob != 0) return false;
        seenMask |= (1U << static_cast<uint32_t>(lo));
        if (lo > maxlo) maxlo = lo;
        if (lo == 0)      { st.m.gMask0 |= (1ULL << j); ++st.m.gCnt0; }
        else if (lo == 1) { st.m.gMask1 |= (1ULL << j); ++st.m.gCnt1; }
        else              { st.m.gMask2 |= (1ULL << j); ++st.m.gCnt2; }
    }
    return FoldPopulateAllGroups(ploc, wOff, p, seenMask, maxlo, nw, st);
}

static __attribute__((always_inline)) __aicore__ inline void FoldTreeReduceLayers(
    __ubuf__ float* wT, __ubuf__ float* wSqT, uint32_t maxLayers, uint8_t wRepSt, uint32_t width) {
    VecMaskN(width);
    uint32_t remL = maxLayers;
    while (remL > 1U) {
        uint32_t h = remL >> 1;
        for (uint32_t L = 0U; L < h; ++L) {
            vadd(wT + L * 16U,   wT + L * 16U,   wT + (L + h) * 16U,   9, 1, 1, 1, wRepSt, wRepSt, wRepSt);
            vadd(wSqT + L * 16U, wSqT + L * 16U, wSqT + (L + h) * 16U, 1, 1, 1, 1, 8,      8,      8);
        }
        if (remL & 1U) {
            pipe_barrier(PIPE_V);
            vadd(wT,   wT,   wT + (remL - 1U) * 16U,   9, 1, 1, 1, wRepSt, wRepSt, wRepSt);
            vadd(wSqT, wSqT, wSqT + (remL - 1U) * 16U, 1, 1, 1, 1, 8,      8,      8);
        }
        remL = h;
        pipe_barrier(PIPE_V);
    }
}

static __attribute__((always_inline)) __aicore__ inline void FoldGatherAndTreeReduceW(
    uint32_t maxLayers, uint32_t maxL16, uint8_t wReps, uint8_t wRepSt, uint32_t width) {
    __ubuf__ uint32_t* wOff = UbAt<uint32_t>(0x0A000U);
    __ubuf__ float* wT = UbAt<float>(0x10C00U), *wSqTmp = UbAt<float>(0x17800U), *wSqT = UbAt<float>(0x1E400U);
    VecMask64();
    for (uint32_t k = 1U; k < 9U; ++k) {
        vadds(reinterpret_cast<__ubuf__ int32_t*>(wOff + k * maxL16),
              reinterpret_cast<__ubuf__ int32_t*>(wOff), static_cast<int32_t>(k * 4U), wReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (uint32_t k = 0U; k < 9U; ++k) {
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(wT + k * maxL16), wOff + k * maxL16, F_WRAW_ADDR, 8, wReps);
    }
    pipe_barrier(PIPE_V);
    vmul(wSqTmp, wT, wT, static_cast<uint8_t>(9U * wReps), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(wSqT,               wSqTmp + 0U * maxL16, wSqTmp + 1U * maxL16, wReps, 1, 1, 1, 8, 8, 8);
    vadd(wSqTmp + 0U*maxL16, wSqTmp + 2U * maxL16, wSqTmp + 3U * maxL16, wReps, 1, 1, 1, 8, 8, 8);
    vadd(wSqTmp + 1U*maxL16, wSqTmp + 4U * maxL16, wSqTmp + 5U * maxL16, wReps, 1, 1, 1, 8, 8, 8);
    vadd(wSqTmp + 2U*maxL16, wSqTmp + 6U * maxL16, wSqTmp + 7U * maxL16, wReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(wSqT,               wSqT,                 wSqTmp + 0U * maxL16, wReps, 1, 1, 1, 8, 8, 8);
    vadd(wSqTmp + 1U*maxL16, wSqTmp + 1U * maxL16, wSqTmp + 2U * maxL16, wReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(wSqT, wSqT, wSqTmp + 1U * maxL16, wReps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vadd(wSqT, wSqT, wSqTmp + 8U * maxL16, wReps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    FoldTreeReduceLayers(wT, wSqT, maxLayers, wRepSt, width);
}

static __attribute__((always_inline)) __aicore__ inline void FoldBroadcastWAndPrepSq(
    uint32_t width, uint32_t maxL16, uint8_t wRepSt) {
    __ubuf__ float* wBrcb  = UbAt<float>(0x08B00U);
    __ubuf__ float* wT     = UbAt<float>(0x10C00U);
    __ubuf__ float* wSqTmp = UbAt<float>(0x17800U);
    __ubuf__ float* wSqT   = UbAt<float>(0x1E400U);
    VecMask64();
    uint8_t brcbR = static_cast<uint8_t>((width + 7U) >> 3);
    for (uint32_t k = 0U; k < 9U; ++k) {
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(wBrcb + k * 128U),
              reinterpret_cast<__ubuf__ uint32_t*>(wT + k * maxL16), 1, 8, brcbR);
    }
    VecMaskN(width);
    vmul(wSqTmp, wT, wT, 9, 1, 1, 1, 8, wRepSt, wRepSt);
    vmul(wSqTmp + 704U, wSqT, UbAt<float>(0x01A00U), 1, 1, 1, 1, 8, 8, 8);
    vmuls(wSqTmp + 768U, wSqT, 0.1f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void FoldContractWavesAtoC(
    uint32_t nr, uint32_t width) {
    __ubuf__ float* wEffSq = UbAt<float>(0x01900U);
    __ubuf__ float* outSoa = UbAt<float>(0x02400U), *out1 = UbAt<float>(0x03500U), *outAos = UbAt<float>(0x04600U);
    __ubuf__ float* ab     = UbAt<float>(0x07800U), *wBrcb = UbAt<float>(0x08B00U), *wSqTmp = UbAt<float>(0x17800U);
    __ubuf__ float* t3 = UbAt<float>(0x0A100U), *t4 = UbAt<float>(0x0AA00U), *t5 = UbAt<float>(0x0B300U);
    __ubuf__ float* t6 = UbAt<float>(0x0BC00U), *t7 = UbAt<float>(0x0C500U), *t8 = UbAt<float>(0x0CE00U);
    uint8_t widthR = static_cast<uint8_t>(width);

    VecMaskN(nr);
    vmul(outSoa, ab + 0U * 128U, wBrcb + 0U * 128U, widthR, 1, 1, 0, 8, 0, 1);
    vmul(out1,   ab + 1U * 128U, wBrcb + 1U * 128U, widthR, 1, 1, 0, 8, 0, 1);
    vmul(outAos, ab + 2U * 128U, wBrcb + 2U * 128U, widthR, 1, 1, 0, 8, 0, 1);
    vmul(t3,     ab + 3U * 128U, wBrcb + 3U * 128U, widthR, 1, 1, 0, 8, 0, 1);
    vmul(t4,     ab + 4U * 128U, wBrcb + 4U * 128U, widthR, 1, 1, 0, 8, 0, 1);
    vmul(t5,     ab + 5U * 128U, wBrcb + 5U * 128U, widthR, 1, 1, 0, 8, 0, 1);
    vmul(t6,     ab + 6U * 128U, wBrcb + 6U * 128U, widthR, 1, 1, 0, 8, 0, 1);
    vmul(t7,     ab + 7U * 128U, wBrcb + 7U * 128U, widthR, 1, 1, 0, 8, 0, 1);
    vmul(t8,     ab + 8U * 128U, wBrcb + 8U * 128U, widthR, 1, 1, 0, 8, 0, 1);
    VecMaskN(width);
    vadd(wEffSq,        wSqTmp + 0U * 64U, wSqTmp + 1U * 64U, 1, 1, 1, 1, 8, 8, 8);
    vadd(wSqTmp + 0U,   wSqTmp + 2U * 64U, wSqTmp + 3U * 64U, 1, 1, 1, 1, 8, 8, 8);
    vadd(wSqTmp + 64U,  wSqTmp + 4U * 64U, wSqTmp + 5U * 64U, 1, 1, 1, 1, 8, 8, 8);
    vadd(wSqTmp + 128U, wSqTmp + 6U * 64U, wSqTmp + 7U * 64U, 1, 1, 1, 1, 8, 8, 8);
    float fCan = GUARD_CANCEL_THRESH_SQ;
    vmuls(wSqTmp + 832U, wSqTmp + 704U, 2.2e-4f * 2.2e-4f, 1, 1, 1, 8, 8);
    vmuls(wSqTmp + 896U, wSqTmp + 704U, fCan, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    VecMaskN(nr);
    vadd(outSoa, outSoa, out1, widthR, 1, 1, 1, 8, 8, 8);
    vadd(outAos, outAos, t3,   widthR, 1, 1, 1, 8, 8, 8);
    vadd(t4,     t4,     t5,   widthR, 1, 1, 1, 8, 8, 8);
    vadd(t6,     t6,     t7,   widthR, 1, 1, 1, 8, 8, 8);
    VecMaskN(width);
    vadd(wEffSq,       wEffSq,       wSqTmp + 0U,   1, 1, 1, 1, 8, 8, 8);
    vadd(wSqTmp + 64U, wSqTmp + 64U, wSqTmp + 128U, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void FoldContractWavesDtoE(
    uint32_t nr, uint32_t width) {
    __ubuf__ float* wEffSq = UbAt<float>(0x01900U);
    __ubuf__ float* outSoa = UbAt<float>(0x02400U), *outAos = UbAt<float>(0x04600U), *wSqTmp = UbAt<float>(0x17800U);
    __ubuf__ float* t4 = UbAt<float>(0x0AA00U), *t6 = UbAt<float>(0x0BC00U), *t8 = UbAt<float>(0x0CE00U);
    uint8_t widthR = static_cast<uint8_t>(width);

    VecMaskN(nr);
    vadd(outSoa, outSoa, outAos, widthR, 1, 1, 1, 8, 8, 8);
    vadd(t4,     t4,     t6,     widthR, 1, 1, 1, 8, 8, 8);
    VecMaskN(width);
    vadd(wEffSq, wEffSq, wSqTmp + 64U, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    VecMaskN(nr);
    vadd(outSoa, outSoa, t8, widthR, 1, 1, 1, 8, 8, 8);
    VecMaskN(width);
    vadd(wEffSq, wEffSq, wSqTmp + 8U * 64U, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    VecMaskN(nr);
    vadd(outSoa, outSoa, t4, widthR, 1, 1, 1, 8, 8, 8);
    VecMaskN(width);
    vmuls(wSqTmp + 640U, wEffSq, 6.0e-4f * 6.0e-4f, 1, 1, 1, 8, 8);
    vcmp_lt(wEffSq, wSqTmp + 768U, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void FoldThresholdAndCmp(uint32_t width) {
    __ubuf__ float*   thUb   = UbAt<float>(0x00600U), *rn2 = UbAt<float>(0x01600U);
    __ubuf__ float*   outSoa = UbAt<float>(0x02400U), *out1 = UbAt<float>(0x03500U), *outAos = UbAt<float>(0x04600U);
    __ubuf__ float*   thBrcb = UbAt<float>(0x09D00U), *wSqTmp = UbAt<float>(0x17800U);
    uint8_t widthR = static_cast<uint8_t>(width), brcbR = static_cast<uint8_t>((width + 7U) >> 3);

    VecMask64();
    vmul(out1, outSoa, outSoa, widthR, 1, 1, 1, 8, 8, 8);
    VecMaskN(width);
    vadd(wSqTmp + 960U, wSqTmp + 640U, wSqTmp + 832U, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(wSqTmp + 1024U, wSqTmp + 960U, wSqTmp + 896U, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(thUb, wSqTmp + 1024U, wSqTmp + 960U, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    VecMask64();
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(thBrcb), reinterpret_cast<__ubuf__ uint32_t*>(thUb), 1, 8, brcbR);
    pipe_barrier(PIPE_V);
    vmul(outAos, rn2, thBrcb, widthR, 1, 1, 0, 8, 0, 1);
    pipe_barrier(PIPE_V);
    vcmpv_ge(UbAt<uint8_t>(0x00700U), out1, outAos, widthR, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
}

static __attribute__((always_inline)) __aicore__ inline float FoldExactEvalMask(
    const __ubuf__ float* wraw, uint64_t m, uint32_t nw, uint32_t mo,
    float ra0, float ra1, float ra2, float rb0, float rb1, float rb2) {
    float acc = 0.0f;
    while (m) {
        uint32_t pid = static_cast<uint32_t>(__builtin_ctzll(m));
        m &= (m - 1ULL);
        acc = acc + Row1Dot33(wraw + pid * nw + mo * 9U, ra0, ra1, ra2, rb0, rb1, rb2);
    }
    return acc;
}

static __attribute__((always_inline)) __aicore__ inline void FoldExactFixFlagged(
    const FoldPathState& st, const Params& p, uint32_t nr, uint32_t nw) {
    __ubuf__ float*    asoa_p = UbAt<float>(0x01000U);
    __ubuf__ float*    bsoa_p = UbAt<float>(0x01300U);
    __ubuf__ float*    outSoa = UbAt<float>(0x02400U);
    __ubuf__ float*    wraw   = UbAt<float>(F_WRAW_ADDR);
    __ubuf__ uint64_t* cmp64  = UbAt<uint64_t>(0x00700U);
    uint64_t validRowMask = (nr == 64U) ? ~0ULL : ((1ULL << nr) - 1ULL);
    bool fixedAny = false;
    for (uint32_t o = 0U; o < p.width; ++o) {
        uint64_t fail = (~cmp64[o]) & validRowMask;
        if (!fail) continue;
        fixedAny = true;
        uint32_t g = (st.colGPacked >> (2U * o)) & 3U;
        uint32_t mo = o - ((g == 0U) ? st.m.off0 : ((g == 1U) ? st.m.off1 : st.m.off2));
        uint64_t gm = (g == 0U) ? st.m.gMask0 : ((g == 1U) ? st.m.gMask1 : st.m.gMask2);
        while (fail) {
            uint32_t r = static_cast<uint32_t>(__builtin_ctzll(fail));
            fail &= (fail - 1ULL);
            outSoa[o * 64U + r] = FoldExactEvalMask(
                wraw, gm, nw, mo, asoa_p[r], asoa_p[64U + r], asoa_p[128U + r],
                bsoa_p[r], bsoa_p[64U + r], bsoa_p[128U + r]);
        }
    }
    if (fixedAny) {
        set_flag(PIPE_S, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    }
}

static __attribute__((always_inline)) __aicore__ inline void FoldIssueDmaAndSetup(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, const Params& p,
    uint32_t row0, uint32_t nr, uint32_t rawElems, uint32_t sentIdx, uint32_t sentOff) {
    __ubuf__ float* wraw = UbAt<float>(F_WRAW_ADDR);
    for (uint32_t k = 0U; k < 9U; ++k) wraw[sentIdx + k] = 0.0f;
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    Load32B(UbAt<int32_t>(0x00000U), path, p.paths * 16U); set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    LoadBytesB32(UbAt<float>(0x00800U), reinterpret_cast<const __gm__ float*>(a) + static_cast<uint64_t>(row0) * 3U, nr * 12U);
    LoadBytesB32(UbAt<float>(0x00C00U), reinterpret_cast<const __gm__ float*>(b) + static_cast<uint64_t>(row0) * 3U, nr * 12U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    Load32B(wraw, w, rawElems * 4U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    WriteDeint3Masks(UbAt<uint64_t>(0x00400U), UbAt<uint64_t>(0x00420U), UbAt<uint64_t>(0x00440U));
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);

    uint8_t initWReps = static_cast<uint8_t>(((p.paths * 16U) + 63U) >> 6);
    if (initWReps > 12U) initWReps = 12U;
    VecMask64();
    vector_dup(UbAt<int32_t>(0x0A000U), static_cast<int32_t>(sentOff), initWReps, 1, 1, 8, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    if (nr > 1U && p.width < 16U) {
        uint32_t m16 = (1U << p.width) - 1U;
        vector_dup(UbAt<uint32_t>(0x00500U), m16 | (m16 << 16), 1, 1, 1, 8, 0);
    }
}

static __attribute__((always_inline)) __aicore__ inline void RunSmallFoldNpu(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out, const Params& p) {
    uint32_t bnum = static_cast<uint32_t>(get_block_num());
    uint32_t row0 = 0U, nr = p.rows;
    if (bnum > 1U) {
        uint32_t bid = static_cast<uint32_t>(get_block_idx());
        uint32_t baseRows = p.rows / bnum, rem = p.rows % bnum;
        row0 = bid * baseRows + (bid < rem ? bid : rem);
        nr = baseRows + (bid < rem ? 1U : 0U);
        if (nr == 0U) return;
    }
    uint32_t nw = p.wm * 9U, rawElems = p.paths * nw;
    uint32_t sentIdx = (rawElems + 7U) & ~7U, sentOff = sentIdx * 4U;
    FoldIssueDmaAndSetup(a, b, w, path, p, row0, nr, rawElems, sentIdx, sentOff);
    FoldDeintAndAbRn2(nr);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    FoldPathState st;
    if (!FoldParsePathsAndWOff(UbAt<int32_t>(0x00000U), UbAt<uint32_t>(0x0A000U), p, nw, st)) {
        RunSmall33ScalarFallback(out, UbAt<uint64_t>(0x00000U), UbAt<float>(0x00800U),
                                 UbAt<float>(0x00C00U), UbAt<float>(F_WRAW_ADDR), UbAt<float>(0x04600U), p, row0, nr, nw);
        return;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    uint32_t maxL16 = ((st.maxLayers * 16U) + 63U) & ~63U;
    uint8_t wReps = static_cast<uint8_t>(maxL16 >> 6), wRepSt = static_cast<uint8_t>(maxL16 >> 3);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    FoldGatherAndTreeReduceW(st.maxLayers, maxL16, wReps, wRepSt, p.width);
    FoldBroadcastWAndPrepSq(p.width, maxL16, wRepSt);
    FoldContractWavesAtoC(nr, p.width);
    FoldContractWavesDtoE(nr, p.width);
    FoldThresholdAndCmp(p.width);
    FoldExactFixFlagged(st, p, nr, nw);
    SmallTransposePackStore(UbAt<float>(0x03500U), UbAt<float>(0x02400U), UbAt<float>(0x04600U),
                            UbAt<uint32_t>(0x00500U), out, row0, nr, p.width);
}

#endif  // !__DAV_C220_CUBE__ && !ASCENDC_CPU_DEBUG

}  // namespace cg_v19
