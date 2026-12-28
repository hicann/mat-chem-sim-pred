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

static __attribute__((always_inline)) __aicore__ inline void ZW1AccumPath(
    __ubuf__ float* a0, __ubuf__ float* a1, __ubuf__ float* a2,
    __ubuf__ float* b0, __ubuf__ float* b1, __ubuf__ float* b2,
    __ubuf__ float* wB, __ubuf__ float* acc, uint32_t wb, bool firstPath) {
    __ubuf__ float* t0 = UbAt<float>(0x1600U), *p1 = UbAt<float>(0x1700U), *p2 = UbAt<float>(0x1800U);
    __ubuf__ float* t1 = UbAt<float>(0x1900U), *p3 = UbAt<float>(0x1A00U), *p4 = UbAt<float>(0x1B00U);
    __ubuf__ float* t2 = UbAt<float>(0x1C00U), *p5 = UbAt<float>(0x1D00U), *p6 = UbAt<float>(0x1E00U);
    vmul(t0, b0, wB + wb + 0U,  1, 1, 1, 0, 8, 8, 0);
    vmul(p1, b1, wB + wb + 8U,  1, 1, 1, 0, 8, 8, 0);
    vmul(p2, b2, wB + wb + 16U, 1, 1, 1, 0, 8, 8, 0);
    vmul(t1, b0, wB + wb + 24U, 1, 1, 1, 0, 8, 8, 0);
    vmul(p3, b1, wB + wb + 32U, 1, 1, 1, 0, 8, 8, 0);
    vmul(p4, b2, wB + wb + 40U, 1, 1, 1, 0, 8, 8, 0);
    vmul(t2, b0, wB + wb + 48U, 1, 1, 1, 0, 8, 8, 0);
    vmul(p5, b1, wB + wb + 56U, 1, 1, 1, 0, 8, 8, 0);
    vmul(p6, b2, wB + wb + 64U, 1, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vadd(t0, t0, p1, 1, 1, 1, 1, 8, 8, 8);
    vadd(t1, t1, p3, 1, 1, 1, 1, 8, 8, 8);
    vadd(t2, t2, p5, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(t0, t0, p2, 1, 1, 1, 1, 8, 8, 8);
    vadd(t1, t1, p4, 1, 1, 1, 1, 8, 8, 8);
    vadd(t2, t2, p6, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(t0, t0, a0, 1, 1, 1, 1, 8, 8, 8);
    vmul(t1, t1, a1, 1, 1, 1, 1, 8, 8, 8);
    vmul(t2, t2, a2, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(t0, t0, t1, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (firstPath) vadd(acc, t0, t2, 1, 1, 1, 1, 8, 8, 8);
    else { vadd(t0, t0, t2, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); vadd(acc, acc, t0, 1, 1, 1, 1, 8, 8, 8); }
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void RunZW1(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR out, uint32_t nr, uint32_t paths) {
    __ubuf__ uint64_t* m0 = UbAt<uint64_t>(0x0000U), *m1 = UbAt<uint64_t>(0x0020U), *m2 = UbAt<uint64_t>(0x0040U);
    __ubuf__ float* wloc = UbAt<float>(0x0100U), *aloc = UbAt<float>(0x0200U), *bloc = UbAt<float>(0x0600U);
    __ubuf__ float* wB = UbAt<float>(0x0A00U), *acc = UbAt<float>(0x1F00U);
    __ubuf__ float* a0 = UbAt<float>(0x1000U), *a1 = UbAt<float>(0x1100U), *a2 = UbAt<float>(0x1200U);
    __ubuf__ float* b0 = UbAt<float>(0x1300U), *b1 = UbAt<float>(0x1400U), *b2 = UbAt<float>(0x1500U);

    Load32B(wloc, w, paths * 36U); Load32B(aloc, a, nr * 12U); Load32B(bloc, b, nr * 12U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    WriteDeint3Masks(m0, m1, m2); set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    VecMask64();
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(wB), reinterpret_cast<__ubuf__ uint32_t*>(wloc),
          1, 8, static_cast<uint8_t>((paths * 9U + 7U) >> 3));
    Deint3PairUb(a0, a1, a2, b0, b1, b2, aloc, bloc, nr, m0, m1, m2);
    VecMask64(); pipe_barrier(PIPE_V);
    for (uint32_t j = 0U; j < paths; ++j) {
        ZW1AccumPath(a0, a1, a2, b0, b1, b2, wB, acc, j * 72U, j == 0U);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreBytesB32(out, acc, nr * 4U);
}

static __attribute__((always_inline)) __aicore__ inline void ZRow133Contract(
    __ubuf__ float* wloc, __ubuf__ float* aBrcb, __ubuf__ float* bBrcb,
    __ubuf__ uint64_t* m0, __ubuf__ uint64_t* m1, __ubuf__ uint64_t* m2,
    __ubuf__ float* res, uint32_t paths, uint32_t wm, uint32_t nw) {
    __ubuf__ float* c0 = UbAt<float>(0x0600U), *c1 = UbAt<float>(0x0700U), *c2 = UbAt<float>(0x0800U);
    __ubuf__ float* s0 = UbAt<float>(0x0900U), *s1 = UbAt<float>(0x0A00U), *s2 = UbAt<float>(0x0B00U);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(paths * nw));
    Deint3OneUb(c0, c1, c2, wloc, m0, m1, m2);
    VecMaskN(32U); pipe_barrier(PIPE_V);
    vmul(c0, c0, bBrcb + 0U,  1, 1, 1, 0, 8, 8, 0);
    vmul(c1, c1, bBrcb + 8U,  1, 1, 1, 0, 8, 8, 0);
    vmul(c2, c2, bBrcb + 16U, 1, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vadd(c0, c0, c1, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vadd(c0, c0, c2, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(paths * wm * 3U));
    Deint3OneUb(s0, s1, s2, c0, m0, m1, m2);
    VecMaskN(16U); pipe_barrier(PIPE_V);
    vmul(s0, s0, aBrcb + 0U,  1, 1, 1, 0, 8, 8, 0);
    vmul(s1, s1, aBrcb + 8U,  1, 1, 1, 0, 8, 8, 0);
    vmul(s2, s2, aBrcb + 16U, 1, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vadd(s0, s0, s1, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vadd(res, s0, s2, 1, 1, 1, 1, 8, 8, 8);
}

static __attribute__((always_inline)) __aicore__ inline void ZRow133MergeP2(
    __ubuf__ int32_t* ploc, __ubuf__ float* res, __ubuf__ uint32_t* mskA, __ubuf__ uint32_t* mskB,
    uint32_t wm, uint32_t width) {
    __ubuf__ float* candA = UbAt<float>(0x0D00U), *candB = UbAt<float>(0x0E00U);
    __ubuf__ float* pF = UbAt<float>(0x0F00U), *pB = UbAt<float>(0x1000U);
    pipe_barrier(PIPE_V);
    if (width == wm) {
        set_mask_count(); set_vector_mask(0ULL, 16ULL);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(candA), reinterpret_cast<__ubuf__ uint32_t*>(res), mskA, 1, 1, 0, 8, 0);
        VecMaskN(8U); pipe_barrier(PIPE_V);
        vadd(res, res, candA, 1, 1, 1, 1, 8, 8, 8);
        return;
    }
    VecMaskN(8U);
    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(res + 16U), reinterpret_cast<__ubuf__ uint32_t*>(res), 1, 1, 1, 8, 8);
    vconv_s322f32(pF, ploc, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    VecMask64();
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(pB), reinterpret_cast<__ubuf__ uint32_t*>(pF), 1, 8, 1);
    set_mask_count(); set_vector_mask(0ULL, 16ULL);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(candA), reinterpret_cast<__ubuf__ uint32_t*>(res), mskA, 1, 1, 0, 8, 0);
    set_vector_mask(0ULL, 24ULL);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(candB), reinterpret_cast<__ubuf__ uint32_t*>(res), mskB, 1, 1, 0, 8, 0);
    VecMaskN(16U); pipe_barrier(PIPE_V);
    vcmp_lt(pB + 0U, pB + 32U, 1, 1, 0, 0, 8, 0, 0);
    pipe_barrier(PIPE_V);
    vsel(res, candA, candB, 1, 1, 1, 1, 8, 8, 8);
}

static __attribute__((always_inline)) __aicore__ inline void RunZRow133(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out,
    uint32_t paths, uint32_t wm, uint32_t width) {
    __ubuf__ int32_t*  ploc = UbAt<int32_t>(0x0000U);
    __ubuf__ float*    aloc = UbAt<float>(0x0040U), *bloc = UbAt<float>(0x0060U);
    __ubuf__ uint32_t* mskA = UbAt<uint32_t>(0x0080U), *mskB = UbAt<uint32_t>(0x00A0U);
    __ubuf__ uint64_t* m0 = UbAt<uint64_t>(0x00C0U), *m1 = UbAt<uint64_t>(0x00E0U), *m2 = UbAt<uint64_t>(0x0100U);
    __ubuf__ float*    wloc = UbAt<float>(0x0200U), *aBrcb = UbAt<float>(0x0400U), *bBrcb = UbAt<float>(0x0500U);
    __ubuf__ float*    res = UbAt<float>(0x0C00U);

    uint32_t nw = wm * 9U;
    if (paths == 2U && width != wm) Load32B(ploc, path, 32U);
    Load32B(wloc, w, paths * nw * 4U); Load32B(aloc, a, 12U); Load32B(bloc, b, 12U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    WriteDeint3Masks(m0, m1, m2);
    if (paths == 2U && width == wm) {
        mskA[0] = ((1U << wm) - 1U) << wm;
    } else if (paths == 2U) {
        uint32_t mS = width - wm, mL = wm;
        mskA[0] = ((1U << mS) - 1U) | (((1U << mL) - 1U) << wm);
        mskB[0] = (((1U << mS) - 1U) << wm) | (((1U << mL) - 1U) << 16U);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    VecMask64();
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(aBrcb), reinterpret_cast<__ubuf__ uint32_t*>(aloc), 1, 8, 1);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bBrcb), reinterpret_cast<__ubuf__ uint32_t*>(bloc), 1, 8, 1);
    ZRow133Contract(wloc, aBrcb, bBrcb, m0, m1, m2, res, paths, wm, nw);
    if (paths == 2U) ZRow133MergeP2(ploc, res, mskA, mskB, wm, width);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreBytesB32(out, res, width * 4U);
}

#endif  // !__DAV_C220_CUBE__ && !ASCENDC_CPU_DEBUG

}  // namespace cg_v19
