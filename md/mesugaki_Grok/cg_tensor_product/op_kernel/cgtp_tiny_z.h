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

static __attribute__((always_inline)) __aicore__ inline void RunZ1x1(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR out) {
    __ubuf__ float* aloc = UbAt<float>(0x0000U);
    __ubuf__ float* bloc = UbAt<float>(0x0020U);
    __ubuf__ float* wloc = UbAt<float>(0x0040U);
    __ubuf__ float* oloc = UbAt<float>(0x0060U);
    Load32B(wloc, w, 4U);
    Load32B(aloc, a, 4U);
    Load32B(bloc, b, 4U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0ULL, 1ULL);
    vmul(oloc, wloc, bloc, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(oloc, oloc, aloc, 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreBytesB32(out, oloc, 4U);
}

static __attribute__((always_inline)) __aicore__ inline void Z1dRow1Contract(
    __ubuf__ float* w0, __ubuf__ float* w1, __ubuf__ float* w2,
    __ubuf__ float* aBrcb, __ubuf__ float* bBrcb, __ubuf__ float* res, uint32_t ca) {
    if (ca == 3U) {
        vmul(w0, w0, bBrcb, 1, 1, 1, 0, 8, 8, 0);
        vmul(w1, w1, bBrcb, 1, 1, 1, 0, 8, 8, 0);
        vmul(w2, w2, bBrcb, 1, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vmul(w0, w0, aBrcb + 0U,  1, 1, 1, 0, 8, 8, 0);
        vmul(w1, w1, aBrcb + 8U,  1, 1, 1, 0, 8, 8, 0);
        vmul(w2, w2, aBrcb + 16U, 1, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vadd(w0, w0, w1, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(res, w0, w2, 1, 1, 1, 1, 8, 8, 8);
    } else {
        vmul(w0, w0, bBrcb + 0U,  1, 1, 1, 0, 8, 8, 0);
        vmul(w1, w1, bBrcb + 8U,  1, 1, 1, 0, 8, 8, 0);
        vmul(w2, w2, bBrcb + 16U, 1, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vadd(w0, w0, w1, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(w0, w0, w2, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmul(res, w0, aBrcb + 0U, 1, 1, 1, 0, 8, 8, 0);
    }
}

static __attribute__((always_inline)) __aicore__ inline void Z1dRow1AccumPaths(
    __ubuf__ float* res, __ubuf__ float* tmp, __ubuf__ uint32_t* pMsk, uint32_t paths) {
    for (uint32_t j = 1U; j < paths; ++j) {
        pipe_barrier(PIPE_V);
        set_mask_count();
        set_vector_mask(0ULL, 16ULL);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(tmp), reinterpret_cast<__ubuf__ uint32_t*>(res),
                  pMsk + (j - 1U) * 8U, 1, 1, 0, 8, 0);
        VecMaskN(8U);
        pipe_barrier(PIPE_V);
        vadd(res, res, tmp, 1, 1, 1, 1, 8, 8, 8);
    }
}

static __attribute__((always_inline)) __aicore__ inline void RunZ1dRow1(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR out, uint32_t paths, uint32_t ca) {
    __ubuf__ float*    aloc  = UbAt<float>(0x0000U), *bloc = UbAt<float>(0x0020U);
    __ubuf__ uint64_t* m0    = UbAt<uint64_t>(0x0040U), *m1 = UbAt<uint64_t>(0x0060U), *m2 = UbAt<uint64_t>(0x0080U);
    __ubuf__ uint32_t* pMsk  = UbAt<uint32_t>(0x00A0U);
    __ubuf__ float*    wloc  = UbAt<float>(0x0100U), *aBrcb = UbAt<float>(0x0200U), *bBrcb = UbAt<float>(0x0300U);
    __ubuf__ float*    w0    = UbAt<float>(0x0400U), *w1 = UbAt<float>(0x0500U), *w2 = UbAt<float>(0x0600U);
    __ubuf__ float*    res   = UbAt<float>(0x0700U);

    Load32B(wloc, w, paths * 36U);
    Load32B(aloc, a, ca * 4U);
    Load32B(bloc, b, (4U - ca) * 4U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    WriteDeint3Masks(m0, m1, m2);
    for (uint32_t j = 1U; j < paths; ++j) pMsk[(j - 1U) * 8U] = 7U << (j * 3U);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    VecMask64();
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(aBrcb), reinterpret_cast<__ubuf__ uint32_t*>(aloc), 1, 8, 1);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bBrcb), reinterpret_cast<__ubuf__ uint32_t*>(bloc), 1, 8, 1);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(paths * 9U));
    Deint3OneUb(w0, w1, w2, wloc, m0, m1, m2);
    VecMaskN(16U);
    pipe_barrier(PIPE_V);
    Z1dRow1Contract(w0, w1, w2, aBrcb, bBrcb, res, ca);
    if (paths > 1U) Z1dRow1AccumPaths(res, UbAt<float>(0x0800U), pMsk, paths);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreBytesB32(out, res, 12U);
}

static __attribute__((always_inline)) __aicore__ inline void Z1dVecScalarTiny(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR out, uint32_t nr, uint32_t ca) {
    __ubuf__ float* wloc = UbAt<float>(0x0000U), *aloc = UbAt<float>(0x0040U);
    __ubuf__ float* bloc = UbAt<float>(0x00C0U), *oloc = UbAt<float>(0x0140U);
    Load32B(wloc, w, 36U); Load32B(aloc, a, nr * ca * 4U); Load32B(bloc, b, nr * (4U - ca) * 4U);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    float w0 = wloc[0], w1 = wloc[1], w2 = wloc[2];
    float w3 = wloc[3], w4 = wloc[4], w5 = wloc[5];
    float w6 = wloc[6], w7 = wloc[7], w8 = wloc[8];
    if (ca == 1U) {
        for (uint32_t r = 0U; r < nr; ++r) {
            float a0 = aloc[r], b0 = bloc[r * 3U], b1 = bloc[r * 3U + 1U], b2 = bloc[r * 3U + 2U];
            oloc[r * 3U]      = ((w0 * b0 + w1 * b1) + w2 * b2) * a0;
            oloc[r * 3U + 1U] = ((w3 * b0 + w4 * b1) + w5 * b2) * a0;
            oloc[r * 3U + 2U] = ((w6 * b0 + w7 * b1) + w8 * b2) * a0;
        }
    } else {
        for (uint32_t r = 0U; r < nr; ++r) {
            float a0 = aloc[r * 3U], a1 = aloc[r * 3U + 1U], a2 = aloc[r * 3U + 2U], b0 = bloc[r];
            oloc[r * 3U]      = ((w0 * b0) * a0 + (w1 * b0) * a1) + (w2 * b0) * a2;
            oloc[r * 3U + 1U] = ((w3 * b0) * a0 + (w4 * b0) * a1) + (w5 * b0) * a2;
            oloc[r * 3U + 2U] = ((w6 * b0) * a0 + (w7 * b0) * a1) + (w8 * b0) * a2;
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    StoreBytesB32(out, oloc, nr * 12U);
}

static __attribute__((always_inline)) __aicore__ inline void Z1dVecStepMo(
    __ubuf__ float* dstY, __ubuf__ float* x0, __ubuf__ float* x1, __ubuf__ float* x2,
    __ubuf__ float* sclIn, __ubuf__ float* wB, __ubuf__ float* t0, __ubuf__ float* t1, __ubuf__ float* t2,
    uint32_t wb, uint32_t ca, bool firstPath) {
    if (ca == 1U) {
        vmul(t0, x0, wB + wb + 0U,  1, 1, 1, 0, 8, 8, 0);
        vmul(t1, x1, wB + wb + 8U,  1, 1, 1, 0, 8, 8, 0);
        vmul(t2, x2, wB + wb + 16U, 1, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vadd(t0, t0, t1, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vadd(t0, t0, t2, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        if (firstPath) vmul(dstY, t0, sclIn, 1, 1, 1, 1, 8, 8, 8);
        else { vmul(t0, t0, sclIn, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); vadd(dstY, dstY, t0, 1, 1, 1, 1, 8, 8, 8); }
    } else {
        vmul(t0, sclIn, wB + wb + 0U,  1, 1, 1, 0, 8, 8, 0);
        vmul(t1, sclIn, wB + wb + 8U,  1, 1, 1, 0, 8, 8, 0);
        vmul(t2, sclIn, wB + wb + 16U, 1, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vmul(t0, t0, x0, 1, 1, 1, 1, 8, 8, 8);
        vmul(t1, t1, x1, 1, 1, 1, 1, 8, 8, 8);
        vmul(t2, t2, x2, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(t0, t0, t1, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        if (firstPath) vadd(dstY, t0, t2, 1, 1, 1, 1, 8, 8, 8);
        else { vadd(t0, t0, t2, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); vadd(dstY, dstY, t0, 1, 1, 1, 1, 8, 8, 8); }
    }
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void Z1dVecTransposeStore(
    __ubuf__ float* y0, __ubuf__ float* y1, __ubuf__ float* y2,
    __ubuf__ float* outPad, __ubuf__ float* outAos, __ubuf__ uint32_t* oMsk, GM_ADDR out, uint32_t nr) {
    uint64_t va[8];
    va[0] = reinterpret_cast<uint64_t>(y0); va[1] = reinterpret_cast<uint64_t>(y1);
    va[2] = reinterpret_cast<uint64_t>(y2); va[3] = reinterpret_cast<uint64_t>(y0);
    va[4] = reinterpret_cast<uint64_t>(y0); va[5] = reinterpret_cast<uint64_t>(y0);
    va[6] = reinterpret_cast<uint64_t>(y0); va[7] = reinterpret_cast<uint64_t>(y0);
    set_va_reg_sb(VA2, va); set_va_reg_sb(VA3, va);
    for (uint32_t r = 0U; r < 4U; ++r) {
        va[2U * r] = reinterpret_cast<uint64_t>(outPad + r * 16U);
        va[2U * r + 1U] = reinterpret_cast<uint64_t>(outPad + r * 16U + 8U);
    }
    set_va_reg_sb(VA0, va);
    for (uint32_t r = 0U; r < 4U; ++r) {
        va[2U * r] = reinterpret_cast<uint64_t>(outPad + (r + 4U) * 16U);
        va[2U * r + 1U] = reinterpret_cast<uint64_t>(outPad + (r + 4U) * 16U + 8U);
    }
    set_va_reg_sb(VA1, va);
    uint8_t colReps = static_cast<uint8_t>((nr + 7U) >> 3);
    if (colReps == 1U) scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
    else               scatter_vnchwconv_b32(VA0, VA2, colReps, 16, 1);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(nr * 16U));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(outAos),
              reinterpret_cast<__ubuf__ uint32_t*>(outPad), oMsk, 1, 1, 0, 8, 0);
    VecMask64();
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreBytesB32(out, outAos, nr * 12U);
}

static __attribute__((always_inline)) __aicore__ inline void RunZ1dVec(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR out, uint32_t nr, uint32_t paths, uint32_t ca) {
    if (nr <= 8U && paths == 1U) { Z1dVecScalarTiny(a, b, w, out, nr, ca); return; }
    __ubuf__ uint64_t* m0 = UbAt<uint64_t>(0x0000U), *m1 = UbAt<uint64_t>(0x0020U), *m2 = UbAt<uint64_t>(0x0040U);
    __ubuf__ uint32_t* oMsk = UbAt<uint32_t>(0x0100U);
    __ubuf__ float* wloc = UbAt<float>(0x0200U), *aloc = UbAt<float>(0x0300U), *bloc = UbAt<float>(0x0600U);
    __ubuf__ float* wB = UbAt<float>(0x0A00U);
    __ubuf__ float* x0 = UbAt<float>(0x1000U), *x1 = UbAt<float>(0x1100U), *x2 = UbAt<float>(0x1200U);
    __ubuf__ float* t0 = UbAt<float>(0x1300U), *t1 = UbAt<float>(0x1400U), *t2 = UbAt<float>(0x1500U);
    __ubuf__ float* ys[3] = { UbAt<float>(0x1600U), UbAt<float>(0x1700U), UbAt<float>(0x1800U) };

    Load32B(wloc, w, paths * 36U); Load32B(aloc, a, nr * ca * 4U); Load32B(bloc, b, nr * (4U - ca) * 4U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    WriteDeint3Masks(m0, m1, m2); set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    VecMask64();
    vector_dup(oMsk, 0x00070007U, 1, 1, 1, 8, 0);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(wB), reinterpret_cast<__ubuf__ uint32_t*>(wloc),
          1, 8, static_cast<uint8_t>((paths * 9U + 7U) >> 3));
    __ubuf__ float* vecIn = (ca == 3U) ? aloc : bloc, *sclIn = (ca == 3U) ? bloc : aloc;
    set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(nr * 3U));
    Deint3OneUb(x0, x1, x2, vecIn, m0, m1, m2);
    VecMask64(); pipe_barrier(PIPE_V);
    for (uint32_t j = 0U; j < paths; ++j) {
        for (uint32_t mo = 0U; mo < 3U; ++mo) {
            Z1dVecStepMo(ys[mo], x0, x1, x2, sclIn, wB, t0, t1, t2, (j * 9U + mo * 3U) * 8U, ca, j == 0U);
        }
    }
    Z1dVecTransposeStore(ys[0], ys[1], ys[2], UbAt<float>(0x1900U), UbAt<float>(0x2900U), oMsk, out, nr);
}

#endif  // !__DAV_C220_CUBE__ && !ASCENDC_CPU_DEBUG

}  // namespace cg_v19
