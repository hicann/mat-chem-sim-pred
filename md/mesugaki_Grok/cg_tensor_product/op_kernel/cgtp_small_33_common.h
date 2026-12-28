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
#include "cgtp_row1_scalar.h"

namespace cg_v19 {

#if !defined(__DAV_C220_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

struct Small33GroupMasks {
    uint64_t gMask0;
    uint64_t gMask1;
    uint64_t gMask2;
    uint32_t gCnt0;
    uint32_t gCnt1;
    uint32_t gCnt2;
    uint32_t off0;
    uint32_t off1;
    uint32_t off2;
};

struct Small33VecUb {
    __ubuf__ float* a0;
    __ubuf__ float* a1;
    __ubuf__ float* a2;
    __ubuf__ float* b0;
    __ubuf__ float* b1;
    __ubuf__ float* b2;
    __ubuf__ float* t0;
    __ubuf__ float* t1;
    __ubuf__ float* t2;
    __ubuf__ float* p1;
    __ubuf__ float* p2;
    __ubuf__ float* p3;
    __ubuf__ float* p4;
    __ubuf__ float* p5;
    __ubuf__ float* p6;
    __ubuf__ float* q1;
    __ubuf__ float* q2;
};

static __attribute__((always_inline)) __aicore__ inline void Small33FallbackRow(
    __ubuf__ float* dstR, const __ubuf__ uint64_t* ploc64,
    float a0v, float a1v, float a2v, float b0v, float b1v, float b2v,
    const __ubuf__ float* wraw, const Params& p, uint32_t nw) {
    for (uint32_t o = 0U; o < p.width; ++o) dstR[o] = 0.0f;
    for (uint32_t j = 0U; j < p.paths; ++j) {
        uint64_t q0 = ploc64[j * 2U], q1 = ploc64[j * 2U + 1U];
        int32_t lo = static_cast<int32_t>(static_cast<uint32_t>(q0));
        int32_t oo = static_cast<int32_t>(static_cast<uint32_t>(q1 >> 32));
        int32_t mo = 2 * lo + 1;
        if (lo < 0 || mo > static_cast<int32_t>(p.wm) || oo < 0 || oo + mo > static_cast<int32_t>(p.width)) continue;
        const __ubuf__ float* wj = wraw + j * nw;
        for (int32_t m = 0; m < mo; ++m) {
            dstR[oo + m] += Row1Dot33(wj + m * 9, a0v, a1v, a2v, b0v, b1v, b2v);
        }
    }
}

static __attribute__((noinline)) __aicore__ void RunSmall33ScalarFallback(
    GM_ADDR out, __ubuf__ uint64_t* ploc64, __ubuf__ float* ain_p, __ubuf__ float* bin_p,
    __ubuf__ float* wraw, __ubuf__ float* outAos,
    const Params& p, uint32_t row0, uint32_t nr, uint32_t nw) {
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    __gm__ float* outGm = reinterpret_cast<__gm__ float*>(out);
    for (uint32_t r = 0U; r < nr; ++r) {
        Small33FallbackRow(outAos + r * p.width, ploc64,
                           ain_p[r * 3U], ain_p[r * 3U + 1U], ain_p[r * 3U + 2U],
                           bin_p[r * 3U], bin_p[r * 3U + 1U], bin_p[r * 3U + 2U],
                           wraw, p, nw);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    StoreBytesB32(outGm + static_cast<uint64_t>(row0) * p.width, outAos, nr * p.width * 4U);
}

template <uint32_t WStep, uint8_t B1Blk, uint8_t B1Rep, bool FinalInPlace>
static __attribute__((always_inline)) __aicore__ inline void Small33ContractVec(
    const Small33VecUb& u, __ubuf__ float* wBrcb, uint8_t reps) {
    vmul(u.t0, u.b0, wBrcb + 0U * WStep, reps, 1, 1, B1Blk, 8, 0, B1Rep);
    vmul(u.p1, u.b1, wBrcb + 1U * WStep, reps, 1, 1, B1Blk, 8, 0, B1Rep);
    vmul(u.p2, u.b2, wBrcb + 2U * WStep, reps, 1, 1, B1Blk, 8, 0, B1Rep);
    vmul(u.t1, u.b0, wBrcb + 3U * WStep, reps, 1, 1, B1Blk, 8, 0, B1Rep);
    vmul(u.p3, u.b1, wBrcb + 4U * WStep, reps, 1, 1, B1Blk, 8, 0, B1Rep);
    vmul(u.p4, u.b2, wBrcb + 5U * WStep, reps, 1, 1, B1Blk, 8, 0, B1Rep);
    vmul(u.t2, u.b0, wBrcb + 6U * WStep, reps, 1, 1, B1Blk, 8, 0, B1Rep);
    vmul(u.p5, u.b1, wBrcb + 7U * WStep, reps, 1, 1, B1Blk, 8, 0, B1Rep);
    vmul(u.p6, u.b2, wBrcb + 8U * WStep, reps, 1, 1, B1Blk, 8, 0, B1Rep);
    pipe_barrier(PIPE_V);
    vadd(u.t0, u.t0, u.p1, reps, 1, 1, 1, 8, 8, 8);
    vadd(u.t1, u.t1, u.p3, reps, 1, 1, 1, 8, 8, 8);
    vadd(u.t2, u.t2, u.p5, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(u.t0, u.t0, u.p2, reps, 1, 1, 1, 8, 8, 8);
    vadd(u.t1, u.t1, u.p4, reps, 1, 1, 1, 8, 8, 8);
    vadd(u.t2, u.t2, u.p6, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(u.p1, u.t0, u.a0, reps, 1, 1, 1, 8, 8, 0);
    vmul(u.q1, u.t1, u.a1, reps, 1, 1, 1, 8, 8, 0);
    vmul(u.q2, u.t2, u.a2, reps, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vadd(u.p1, u.p1, u.q1, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if constexpr (FinalInPlace) {
        vadd(u.p1, u.p1, u.q2, reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

static __attribute__((always_inline)) __aicore__ inline void Small33PackOut16AndStore(
    __ubuf__ float* srcSoa, uint32_t srcStride, __ubuf__ float* outPad, __ubuf__ float* outAos,
    __ubuf__ uint32_t* compMsk, GM_ADDR out, uint32_t row0, uint32_t nr, uint32_t width) {
    SetupVnchw16x8(outPad, srcSoa, 0U, srcStride, 16U);
    uint8_t colReps = static_cast<uint8_t>((nr + 7U) >> 3);
    if (colReps == 1U) scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
    else               scatter_vnchwconv_b32(VA0, VA2, colReps, 16, 1);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(nr * 16U));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(outAos),
              reinterpret_cast<__ubuf__ uint32_t*>(outPad), compMsk, 1, 1, 0, 8, 0);
    VecMask64();
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreBytesB32(reinterpret_cast<__gm__ float*>(out) + static_cast<uint64_t>(row0) * width,
                  outAos, nr * width * 4U);
}

static __attribute__((always_inline)) __aicore__ inline void SmallTransposePackStore(
    __ubuf__ float* outPad, __ubuf__ float* finalSoa, __ubuf__ float* outAos,
    __ubuf__ uint32_t* compMsk, GM_ADDR out, uint32_t row0, uint32_t nr, uint32_t width) {
    VecMask64();
    TransposeToStrideUb(outPad, finalSoa, width, nr, 16U);
    __ubuf__ float* storeSrc = outPad;
    if (nr > 1U && width < 16U) {
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(nr * 16U));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(outAos),
                  reinterpret_cast<__ubuf__ uint32_t*>(outPad), compMsk, 1, 1, 0, 8, 0);
        VecMask64();
        pipe_barrier(PIPE_V);
        storeSrc = outAos;
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreBytesB32(reinterpret_cast<__gm__ float*>(out) + static_cast<uint64_t>(row0) * width,
                  storeSrc, nr * width * 4U);
}

#endif  // !__DAV_C220_CUBE__ && !ASCENDC_CPU_DEBUG

}  // namespace cg_v19
