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

constexpr uint32_t S_WRAW_ADDR = 0x05200U;

struct SmallSoaMeta {
    uint32_t offsets[5];
    uint32_t gCnt[3];
    uint32_t maxLayers;
    uint32_t totMo;
};

static __attribute__((always_inline)) __aicore__ inline void SmallSoaDeintAB(
    const Params& p, uint32_t nr) {
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    if (p.ca != 3U && p.cb != 3U) return;
    __ubuf__ uint64_t* m0 = UbAt<uint64_t>(0x00800U);
    __ubuf__ uint64_t* m1 = UbAt<uint64_t>(0x00820U);
    __ubuf__ uint64_t* m2 = UbAt<uint64_t>(0x00840U);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(nr * 3U));
    if (p.ca == 3U) {
        __ubuf__ float* asoa_p = UbAt<float>(0x01400U);
        Deint3OneUb(asoa_p, asoa_p + 64U, asoa_p + 128U, UbAt<float>(0x00C00U), m0, m1, m2);
    }
    if (p.cb == 3U) {
        Deint3OneUb(UbAt<float>(0x01C00U), UbAt<float>(0x01E00U), UbAt<float>(0x02000U),
                    UbAt<float>(0x01000U), m0, m1, m2);
    }
    VecMask64();
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void SmallSoaBuildWOff48(
    const Params& p, uint32_t K, uint32_t nw, const SmallSoaMeta& meta) {
    __ubuf__ uint8_t*  gPaths = UbAt<uint8_t>(0x00880U);
    __ubuf__ uint8_t*  lSlot  = UbAt<uint8_t>(0x00A00U);
    __ubuf__ uint32_t* wOff   = UbAt<uint32_t>(0x07400U);
    uint32_t curSlot = p.width, k4 = K * 4U;
    for (uint32_t L = 0U; L < meta.maxLayers; ++L) {
        for (uint32_t g = 0U; g < 3U; ++g) {
            if (L >= meta.gCnt[g]) continue;
            uint32_t s = (L == 0U) ? meta.offsets[g] : curSlot;
            if (L > 0U) curSlot += 2U * g + 1U;
            lSlot[L * 3U + g] = static_cast<uint8_t>(s);
            uint32_t baseB = static_cast<uint32_t>(gPaths[g * 128U + L]) * nw * 4U;
            uint32_t moCnt = 2U * g + 1U;
            for (uint32_t mo = 0U; mo < moCnt; ++mo) wOff[s + mo] = baseB + mo * k4;
        }
    }
}

static __attribute__((always_inline)) __aicore__ inline void SmallSoaFast48Body33(
    __ubuf__ float* a0, __ubuf__ float* a1, __ubuf__ float* a2,
    __ubuf__ float* b0_e, __ubuf__ float* b1_e, __ubuf__ float* b2_e,
    __ubuf__ float* wBrcb, uint8_t totR) {
    __ubuf__ float* t0_p = UbAt<float>(0x0D000U), *p1_p = UbAt<float>(0x10100U), *p2_p = UbAt<float>(0x13300U);
    __ubuf__ float* t1_p = UbAt<float>(0x16400U), *q0_p = UbAt<float>(0x19500U), *q1_p = UbAt<float>(0x1C600U);
    __ubuf__ float* t2_p = UbAt<float>(0x1F800U), *q2_p = UbAt<float>(0x22900U), *p3_p = UbAt<float>(0x25B00U);
    vmul(t0_p, b0_e, wBrcb + 0U * 512U, totR, 1, 1, 0, 8, 0, 1);
    vmul(p1_p, b1_e, wBrcb + 1U * 512U, totR, 1, 1, 0, 8, 0, 1);
    vmul(p2_p, b2_e, wBrcb + 2U * 512U, totR, 1, 1, 0, 8, 0, 1);
    vmul(t1_p, b0_e, wBrcb + 3U * 512U, totR, 1, 1, 0, 8, 0, 1);
    vmul(q0_p, b1_e, wBrcb + 4U * 512U, totR, 1, 1, 0, 8, 0, 1);
    vmul(q1_p, b2_e, wBrcb + 5U * 512U, totR, 1, 1, 0, 8, 0, 1);
    vmul(t2_p, b0_e, wBrcb + 6U * 512U, totR, 1, 1, 0, 8, 0, 1);
    vmul(q2_p, b1_e, wBrcb + 7U * 512U, totR, 1, 1, 0, 8, 0, 1);
    vmul(p3_p, b2_e, wBrcb + 8U * 512U, totR, 1, 1, 0, 8, 0, 1);
    pipe_barrier(PIPE_V);
    vadd(t0_p, t0_p, p1_p, totR, 1, 1, 1, 8, 8, 8);
    vadd(t1_p, t1_p, q0_p, totR, 1, 1, 1, 8, 8, 8);
    vadd(t2_p, t2_p, q2_p, totR, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(t0_p, t0_p, p2_p, totR, 1, 1, 1, 8, 8, 8);
    vadd(t1_p, t1_p, q1_p, totR, 1, 1, 1, 8, 8, 8);
    vadd(t2_p, t2_p, p3_p, totR, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(q0_p, t0_p, a0, totR, 1, 1, 1, 8, 8, 0);
    vmul(q1_p, t1_p, a1, totR, 1, 1, 1, 8, 8, 0);
    vmul(q2_p, t2_p, a2, totR, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vadd(q0_p, q0_p, q1_p, totR, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(q0_p, q0_p, q2_p, totR, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void SmallSoaFast48Body1D(
    __ubuf__ float* a0, __ubuf__ float* a1, __ubuf__ float* a2,
    __ubuf__ float* b0_e, __ubuf__ float* b1_e, __ubuf__ float* b2_e,
    __ubuf__ float* wBrcb, uint32_t cb, uint8_t totR) {
    __ubuf__ float* t0_p = UbAt<float>(0x0D000U), *p1_p = UbAt<float>(0x10100U), *p2_p = UbAt<float>(0x13300U);
    __ubuf__ float* t1_p = UbAt<float>(0x16400U), *q0_p = UbAt<float>(0x19500U), *q1_p = UbAt<float>(0x1C600U);
    __ubuf__ float* t2_p = UbAt<float>(0x1F800U), *q2_p = UbAt<float>(0x22900U);
    if (cb == 3U) {
        vmul(t0_p, b0_e, wBrcb + 0U * 512U, totR, 1, 1, 0, 8, 0, 1);
        vmul(p1_p, b1_e, wBrcb + 1U * 512U, totR, 1, 1, 0, 8, 0, 1);
        vmul(p2_p, b2_e, wBrcb + 2U * 512U, totR, 1, 1, 0, 8, 0, 1);
        pipe_barrier(PIPE_V);
        vadd(t0_p, t0_p, p1_p, totR, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vadd(t0_p, t0_p, p2_p, totR, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmul(q0_p, t0_p, a0, totR, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);
        return;
    }
    vmul(t0_p, b0_e, wBrcb + 0U * 512U, totR, 1, 1, 0, 8, 0, 1);
    vmul(t1_p, b0_e, wBrcb + 1U * 512U, totR, 1, 1, 0, 8, 0, 1);
    vmul(t2_p, b0_e, wBrcb + 2U * 512U, totR, 1, 1, 0, 8, 0, 1);
    pipe_barrier(PIPE_V);
    vmul(q0_p, t0_p, a0, totR, 1, 1, 1, 8, 8, 0);
    vmul(q1_p, t1_p, a1, totR, 1, 1, 1, 8, 8, 0);
    vmul(q2_p, t2_p, a2, totR, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vadd(q0_p, q0_p, q1_p, totR, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vadd(q0_p, q0_p, q2_p, totR, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void SmallSoaGatherBrcbW48(
    uint32_t K, uint32_t cb, uint32_t totMo) {
    __ubuf__ uint32_t* wOff  = UbAt<uint32_t>(0x07400U);
    __ubuf__ float*    wT    = UbAt<float>(0x07E00U);
    __ubuf__ float*    wBrcb = UbAt<float>(0x08700U);
    VecMask64();
    if (cb == 1U) {
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(UbAt<float>(0x01C00U)),
              reinterpret_cast<__ubuf__ uint32_t*>(UbAt<float>(0x01000U)), 1, 1, 1, 8, 8);
    }
    for (uint32_t idx = 1U; idx < K; ++idx) {
        vadds(reinterpret_cast<__ubuf__ int32_t*>(wOff + idx * 64U),
              reinterpret_cast<__ubuf__ int32_t*>(wOff), static_cast<int32_t>(idx * 4U), 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (uint32_t idx = 0U; idx < K; ++idx) {
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(wT + idx * 64U), wOff + idx * 64U, S_WRAW_ADDR, 8, 1);
    }
    pipe_barrier(PIPE_V);
    uint8_t brcbR = static_cast<uint8_t>((totMo + 7U) >> 3);
    for (uint32_t idx = 0U; idx < K; ++idx) {
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(wBrcb + idx * 512U),
              reinterpret_cast<__ubuf__ uint32_t*>(wT + idx * 64U), 1, 8, brcbR);
    }
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline __ubuf__ float* SmallSoaRunFast48(
    const Params& p, uint32_t K, uint32_t nr, const SmallSoaMeta& meta,
    __ubuf__ float* a0, __ubuf__ float* a1, __ubuf__ float* a2) {
    SmallSoaGatherBrcbW48(K, p.cb, meta.totMo);
    __ubuf__ float* b0_e = UbAt<float>(0x01C00U), *b1_e = UbAt<float>(0x01E00U), *b2_e = UbAt<float>(0x02000U);
    __ubuf__ float* wBrcb = UbAt<float>(0x08700U), *q0_p = UbAt<float>(0x19500U);
    __ubuf__ uint8_t* lSlot = UbAt<uint8_t>(0x00A00U);
    VecMaskN(nr);
    uint8_t totR = static_cast<uint8_t>(meta.totMo);
    if (p.ca == 3U && p.cb == 3U) SmallSoaFast48Body33(a0, a1, a2, b0_e, b1_e, b2_e, wBrcb, totR);
    else                          SmallSoaFast48Body1D(a0, a1, a2, b0_e, b1_e, b2_e, wBrcb, p.cb, totR);
    for (uint32_t L = 1U; L < meta.maxLayers; ++L) {
        for (uint32_t g = 0U; g < 3U; ++g) {
            if (L < meta.gCnt[g]) {
                uint32_t dst64 = meta.offsets[g] * 64U;
                uint32_t src64 = static_cast<uint32_t>(lSlot[L * 3U + g]) * 64U;
                vadd(q0_p + dst64, q0_p + dst64, q0_p + src64, static_cast<uint8_t>(2U * g + 1U), 1, 1, 1, 8, 8, 8);
            }
        }
        pipe_barrier(PIPE_V);
    }
    return q0_p;
}

static __attribute__((always_inline)) __aicore__ inline void SmallSoaAccumLayerGroups(
    __ubuf__ float* outSoa, __ubuf__ float* q0_p, const SmallSoaMeta& meta, uint32_t L) {
    pipe_barrier(PIPE_V);
    for (uint32_t g = 0U; g < 3U; ++g) {
        if (L < meta.gCnt[g]) {
            uint32_t o64 = meta.offsets[g] * 64U;
            vadd(outSoa + o64, outSoa + o64, q0_p + o64, static_cast<uint8_t>(2U * g + 1U), 1, 1, 1, 8, 8, 8);
        }
    }
}

static __attribute__((always_inline)) __aicore__ inline void SmallSoaScaleLayer33(
    const __ubuf__ float* wraw, const SmallSoaMeta& meta, uint32_t L, uint32_t nw,
    __ubuf__ float* b0, __ubuf__ float* b1, __ubuf__ float* b2) {
    __ubuf__ uint8_t* gPaths = UbAt<uint8_t>(0x00880U);
    __ubuf__ float* t0_p = UbAt<float>(0x0D000U), *p1_p = UbAt<float>(0x10100U), *p2_p = UbAt<float>(0x13300U);
    __ubuf__ float* t1_p = UbAt<float>(0x16400U), *q0_p = UbAt<float>(0x19500U), *q1_p = UbAt<float>(0x1C600U);
    __ubuf__ float* t2_p = UbAt<float>(0x1F800U), *q2_p = UbAt<float>(0x22900U), *p3_p = UbAt<float>(0x25B00U);
    for (uint32_t g = 0U; g < 3U; ++g) {
        if (L >= meta.gCnt[g]) continue;
        const __ubuf__ float* wp = wraw + static_cast<uint32_t>(gPaths[g * 128U + L]) * nw;
        uint32_t oo = meta.offsets[g], moCnt = 2U * g + 1U;
        for (uint32_t mo = 0U; mo < moCnt; ++mo) {
            const __ubuf__ float* wr = wp + mo * 9U;
            uint32_t o64 = (oo + mo) * 64U;
            vmuls(t0_p + o64, b0, static_cast<float>(wr[0]), 1, 1, 1, 8, 8);
            vmuls(p1_p + o64, b1, static_cast<float>(wr[1]), 1, 1, 1, 8, 8);
            vmuls(p2_p + o64, b2, static_cast<float>(wr[2]), 1, 1, 1, 8, 8);
            vmuls(t1_p + o64, b0, static_cast<float>(wr[3]), 1, 1, 1, 8, 8);
            vmuls(q0_p + o64, b1, static_cast<float>(wr[4]), 1, 1, 1, 8, 8);
            vmuls(q1_p + o64, b2, static_cast<float>(wr[5]), 1, 1, 1, 8, 8);
            vmuls(t2_p + o64, b0, static_cast<float>(wr[6]), 1, 1, 1, 8, 8);
            vmuls(q2_p + o64, b1, static_cast<float>(wr[7]), 1, 1, 1, 8, 8);
            vmuls(p3_p + o64, b2, static_cast<float>(wr[8]), 1, 1, 1, 8, 8);
        }
    }
}

static __attribute__((always_inline)) __aicore__ inline void SmallSoaScaleLayer1D(
    const __ubuf__ float* wraw, const SmallSoaMeta& meta, uint32_t L, uint32_t nw,
    __ubuf__ float* dst0, __ubuf__ float* dst1, __ubuf__ float* dst2,
    __ubuf__ float* src0, __ubuf__ float* src1, __ubuf__ float* src2) {
    __ubuf__ uint8_t* gPaths = UbAt<uint8_t>(0x00880U);
    for (uint32_t g = 0U; g < 3U; ++g) {
        if (L >= meta.gCnt[g]) continue;
        const __ubuf__ float* wp = wraw + static_cast<uint32_t>(gPaths[g * 128U + L]) * nw;
        uint32_t oo = meta.offsets[g], moCnt = 2U * g + 1U;
        for (uint32_t mo = 0U; mo < moCnt; ++mo) {
            const __ubuf__ float* wr = wp + mo * 3U;
            uint32_t o64 = (oo + mo) * 64U;
            vmuls(dst0 + o64, src0, static_cast<float>(wr[0]), 1, 1, 1, 8, 8);
            vmuls(dst1 + o64, src1, static_cast<float>(wr[1]), 1, 1, 1, 8, 8);
            vmuls(dst2 + o64, src2, static_cast<float>(wr[2]), 1, 1, 1, 8, 8);
        }
    }
}

static __attribute__((always_inline)) __aicore__ inline void SmallSoaLayerReduceA(
    __ubuf__ float* outSoa, const SmallSoaMeta& meta, uint32_t L, uint32_t m64, uint8_t spanR, uint8_t widthR,
    __ubuf__ float* a0, __ubuf__ float* a1, __ubuf__ float* a2) {
    __ubuf__ float* t0_p = UbAt<float>(0x0D000U), *t1_p = UbAt<float>(0x16400U), *t2_p = UbAt<float>(0x1F800U);
    __ubuf__ float* q0_p = UbAt<float>(0x19500U), *q1_p = UbAt<float>(0x1C600U), *q2_p = UbAt<float>(0x22900U);
    vmul(q0_p + m64, t0_p + m64, a0, spanR, 1, 1, 1, 8, 8, 0);
    vmul(q1_p + m64, t1_p + m64, a1, spanR, 1, 1, 1, 8, 8, 0);
    vmul(q2_p + m64, t2_p + m64, a2, spanR, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vadd(q0_p + m64, q0_p + m64, q1_p + m64, spanR, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (L == 0U) {
        vadd(outSoa, q0_p, q2_p, widthR, 1, 1, 1, 8, 8, 8);
    } else {
        vadd(q0_p + m64, q0_p + m64, q2_p + m64, spanR, 1, 1, 1, 8, 8, 8);
        SmallSoaAccumLayerGroups(outSoa, q0_p, meta, L);
    }
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void SmallSoaFindSpan(
    const SmallSoaMeta& meta, uint32_t L, uint32_t& m64, uint8_t& spanR) {
    uint32_t minO = 16U, maxO = 0U;
    for (uint32_t g = 0U; g < 3U; ++g) {
        if (L < meta.gCnt[g]) {
            uint32_t oo = meta.offsets[g], oe = oo + 2U * g;
            if (oo < minO) minO = oo;
            if (oe > maxO) maxO = oe;
        }
    }
    m64 = minO * 64U;
    spanR = static_cast<uint8_t>(maxO - minO + 1U);
}

static __attribute__((always_inline)) __aicore__ inline void SmallSoaRunOneLayer(
    const Params& p, uint32_t nw, const SmallSoaMeta& meta, uint32_t L,
    __ubuf__ float* a0, __ubuf__ float* a1, __ubuf__ float* a2,
    __ubuf__ float* b0, __ubuf__ float* b1, __ubuf__ float* b2) {
    __ubuf__ float* outSoa = UbAt<float>(0x02200U), *wraw = UbAt<float>(S_WRAW_ADDR);
    __ubuf__ float* t0_p = UbAt<float>(0x0D000U), *p1_p = UbAt<float>(0x10100U), *p2_p = UbAt<float>(0x13300U);
    __ubuf__ float* t1_p = UbAt<float>(0x16400U), *q0_p = UbAt<float>(0x19500U), *q1_p = UbAt<float>(0x1C600U);
    __ubuf__ float* t2_p = UbAt<float>(0x1F800U), *q2_p = UbAt<float>(0x22900U), *p3_p = UbAt<float>(0x25B00U);
    uint32_t m64 = 0U;
    uint8_t spanR = 0U, widthR = static_cast<uint8_t>(p.width);
    SmallSoaFindSpan(meta, L, m64, spanR);
    if (p.ca == 3U && p.cb == 3U) {
        SmallSoaScaleLayer33(wraw, meta, L, nw, b0, b1, b2);
        pipe_barrier(PIPE_V);
        vadd(t0_p + m64, t0_p + m64, p1_p + m64, spanR, 1, 1, 1, 8, 8, 8);
        vadd(t1_p + m64, t1_p + m64, q0_p + m64, spanR, 1, 1, 1, 8, 8, 8);
        vadd(t2_p + m64, t2_p + m64, q2_p + m64, spanR, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(t0_p + m64, t0_p + m64, p2_p + m64, spanR, 1, 1, 1, 8, 8, 8);
        vadd(t1_p + m64, t1_p + m64, q1_p + m64, spanR, 1, 1, 1, 8, 8, 8);
        vadd(t2_p + m64, t2_p + m64, p3_p + m64, spanR, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        SmallSoaLayerReduceA(outSoa, meta, L, m64, spanR, widthR, a0, a1, a2);
    } else if (p.cb == 3U) {
        SmallSoaScaleLayer1D(wraw, meta, L, nw, t0_p, p1_p, p2_p, b0, b1, b2);
        pipe_barrier(PIPE_V);
        vadd(t0_p + m64, t0_p + m64, p1_p + m64, spanR, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vadd(t0_p + m64, t0_p + m64, p2_p + m64, spanR, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        if (L == 0U) vmul(outSoa, t0_p, a0, widthR, 1, 1, 1, 8, 8, 0);
        else { vmul(q0_p + m64, t0_p + m64, a0, spanR, 1, 1, 1, 8, 8, 0); SmallSoaAccumLayerGroups(outSoa, q0_p, meta, L); }
        pipe_barrier(PIPE_V);
    } else {
        SmallSoaScaleLayer1D(wraw, meta, L, nw, t0_p, t1_p, t2_p, b0, b0, b0);
        pipe_barrier(PIPE_V);
        SmallSoaLayerReduceA(outSoa, meta, L, m64, spanR, widthR, a0, a1, a2);
    }
}

static __attribute__((always_inline)) __aicore__ inline void SmallSoaRunMultiLayer(
    const Params& p, uint32_t nw, uint32_t nr, const SmallSoaMeta& meta,
    __ubuf__ float* a0, __ubuf__ float* a1, __ubuf__ float* a2) {
    __ubuf__ float* b0 = (p.cb == 1U) ? UbAt<float>(0x01000U) : UbAt<float>(0x01C00U);
    __ubuf__ float* b1 = UbAt<float>(0x01E00U), *b2 = UbAt<float>(0x02000U);
    VecMaskN(nr);
    for (uint32_t L = 0U; L < meta.maxLayers; ++L) {
        SmallSoaRunOneLayer(p, nw, meta, L, a0, a1, a2, b0, b1, b2);
    }
}

static __attribute__((always_inline)) __aicore__ inline void SmallSoaIssueDma(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, const Params& p, uint32_t row0, uint32_t nr, uint32_t nw) {
    LoadBytesB32(UbAt<int32_t>(0x00000U), path, p.paths * 16U); set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    LoadBytesB32(UbAt<float>(0x00C00U), reinterpret_cast<const __gm__ float*>(a) + static_cast<uint64_t>(row0) * p.ca, nr * p.ca * 4U);
    LoadBytesB32(UbAt<float>(0x01000U), reinterpret_cast<const __gm__ float*>(b) + static_cast<uint64_t>(row0) * p.cb, nr * p.cb * 4U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    LoadBytesB32(UbAt<float>(S_WRAW_ADDR), w, p.paths * nw * 4U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (p.ca == 3U || p.cb == 3U) {
        WriteDeint3Masks(UbAt<uint64_t>(0x00800U), UbAt<uint64_t>(0x00820U), UbAt<uint64_t>(0x00840U));
        set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    }
    VecMask64();
    vector_dup(UbAt<int32_t>(0x07400U), 0, 1, 1, 1, 8, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    if (nr > 1U && p.width < 16U) {
        uint32_t m16 = (1U << p.width) - 1U;
        vector_dup(UbAt<uint32_t>(0x00B00U), m16 | (m16 << 16), 1, 1, 1, 8, 0);
    }
}

static __attribute__((always_inline)) __aicore__ inline void RunSmallExactSoaNpu(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out, const Params& p) {
    uint32_t bid = static_cast<uint32_t>(get_block_idx()), bnum = static_cast<uint32_t>(get_block_num());
    uint32_t baseRows = p.rows / bnum, rem = p.rows % bnum;
    uint32_t row0 = bid * baseRows + (bid < rem ? bid : rem);
    uint32_t nr = baseRows + (bid < rem ? 1U : 0U);
    if (nr == 0U) return;

    uint32_t K = p.ca * p.cb, nw = p.wm * K;
    SmallSoaIssueDma(a, b, w, path, p, row0, nr, nw);
    SmallSoaDeintAB(p, nr);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    SmallSoaMeta meta = {{0U, 0U, 0U, 0U, 0U}, {0U, 0U, 0U}, 0U, 0U};
    uint32_t seenMask = 0U;
    __ubuf__ int32_t* ploc = UbAt<int32_t>(0x00000U);
    if (!ValidatePathsUb(ploc, p, meta.offsets, seenMask)) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); return; }
    __ubuf__ uint8_t* gPaths = UbAt<uint8_t>(0x00880U);
    for (uint32_t j = 0U; j < p.paths; ++j) {
        uint32_t lo = static_cast<uint32_t>(ploc[j * 4U]);
        uint32_t idx = meta.gCnt[lo]++;
        gPaths[lo * 128U + idx] = static_cast<uint8_t>(j);
        if (idx + 1U > meta.maxLayers) meta.maxLayers = idx + 1U;
        meta.totMo += 2U * lo + 1U;
    }
    if (meta.totMo <= 48U) SmallSoaBuildWOff48(p, K, nw, meta);
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID1);

    __ubuf__ float* asoa_p = UbAt<float>(0x01400U);
    __ubuf__ float* a0 = (p.ca == 1U) ? UbAt<float>(0x00C00U) : asoa_p;
    __ubuf__ float* finalSoa = UbAt<float>(0x02200U);
    if (meta.totMo <= 48U) finalSoa = SmallSoaRunFast48(p, K, nr, meta, a0, asoa_p + 64U, asoa_p + 128U);
    else                   SmallSoaRunMultiLayer(p, nw, nr, meta, a0, asoa_p + 64U, asoa_p + 128U);
    SmallTransposePackStore(UbAt<float>(0x03200U), finalSoa, UbAt<float>(0x04200U),
                            UbAt<uint32_t>(0x00B00U), out, row0, nr, p.width);
}

#endif  // !__DAV_C220_CUBE__ && !ASCENDC_CPU_DEBUG

}  // namespace cg_v19
