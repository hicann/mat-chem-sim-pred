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

#include "revin_norm_common.h"

namespace revin_v9 {

namespace stream_c1_ub {
constexpr uint32_t TILE = 4096u;
constexpr uint32_t UB_X0 = 0x00000u;
constexpr uint32_t UB_X1 = 0x04100u;
constexpr uint32_t UB_SQ = 0x08200u;
constexpr uint32_t UB_S = 0x0C300u;
constexpr uint32_t UB_N = 0x0CB00u;
constexpr uint32_t UB_T0 = 0x0D300u;
constexpr uint32_t UB_T1 = 0x0D400u;
constexpr uint32_t UB_ONE = 0x0D500u;
constexpr uint32_t UB_ZERO = 0x0D600u;
constexpr uint32_t UB_CMP = 0x0D700u;
constexpr uint32_t UB_MK = 0x0D800u;
constexpr uint32_t UB_MU = 0x0DC00u;
constexpr uint32_t UB_SD = 0x0DD00u;
constexpr uint32_t UB_GB = 0x0DE00u;
}  // namespace stream_c1_ub

static __aicore__ __attribute__((always_inline)) inline uint32_t RvStreamC1LoadTilePad(
    __gm__ float* xBase, uint32_t r, uint32_t n, uint32_t padBits) {
    using namespace stream_c1_ub;
    uint32_t full = n & ~63u;
    uint32_t tail = n & 63u;
    uint32_t reps = (n + 63u) >> 6;
    RvLoadF32Fast(UB_X0, xBase + r, n);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (tail > 0u) {
        set_vector_mask(0ULL, ~((1ULL << tail) - 1ULL));
        vector_dup(RvUbAt<uint32_t>(UB_X0 + (full << 2)), padBits, 1, 1, 1, 8, 8);
        RvResetMask();
        pipe_barrier(PIPE_V);
    }
    return reps;
}

static __aicore__ __attribute__((always_inline)) inline void RvColdStreamC1Pass1(
    __gm__ float* xBase, uint32_t L, float& totSum, float& totCnt) {
    using namespace stream_c1_ub;
    totSum = 0.0f;
    totCnt = 0.0f;
    for (uint32_t r = 0u; r < L; r += TILE) {
        uint32_t n = (L - r > TILE) ? TILE : (L - r);
        uint32_t reps = RvStreamC1LoadTilePad(xBase, r, n, 0x7FC00000u);
        uint8_t uReps = static_cast<uint8_t>(reps);
        vcmpv_eq(RvUb<uint8_t, UB_MK>(), RvUb<float, UB_X0>(), RvUb<float, UB_X0>(), uReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsel(RvUb<float, UB_X1>(), RvUb<float, UB_X0>(), RvUb<float, UB_ZERO>(), uReps, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
        vsel(RvUb<float, UB_SQ>(), RvUb<float, UB_ONE>(), RvUb<float, UB_ZERO>(), uReps, 1, 1, 1, 8, 0, 0, REVIN_VSEL_TENSOR);
        pipe_barrier(PIPE_V);
        uint32_t gCnt = reps << 3;
        RvZeroPadC1TailGroups(UB_S, UB_N, gCnt);
        vcgadd(RvUb<float, UB_S>(), RvUb<float, UB_X1>(), uReps, 1, 1, 8);
        vcgadd(RvUb<float, UB_N>(), RvUb<float, UB_SQ>(), uReps, 1, 1, 8);
        pipe_barrier(PIPE_V);
        RvReduceC1Pair(UB_S, UB_N, UB_X1, UB_SQ, UB_T0, UB_T1, gCnt);
        set_flag(PIPE_V, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
        totSum += RvUb<float, UB_T0>()[0];
        totCnt += RvUb<float, UB_T1>()[0];
    }
}

static __aicore__ __attribute__((always_inline)) inline void RvColdStreamC1Pass2(
    __gm__ float* xBase, uint32_t L, float mu, float& dSum, float& totM2) {
    using namespace stream_c1_ub;
    dSum = 0.0f;
    totM2 = 0.0f;
    for (uint32_t r = 0u; r < L; r += TILE) {
        uint32_t n = (L - r > TILE) ? TILE : (L - r);
        uint32_t reps = RvStreamC1LoadTilePad(xBase, r, n, 0x7FC00000u);
        uint8_t uReps = static_cast<uint8_t>(reps);
        vcmpv_eq(RvUb<uint8_t, UB_MK>(), RvUb<float, UB_X0>(), RvUb<float, UB_X0>(), uReps, 1, 1, 1, 8, 8, 8);
        vadds(RvUb<float, UB_X1>(), RvUb<float, UB_X0>(), -mu, uReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vsel(RvUb<float, UB_X1>(), RvUb<float, UB_X1>(), RvUb<float, UB_ZERO>(), uReps, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
        pipe_barrier(PIPE_V);
        uint32_t gCnt = reps << 3;
        RvZeroPadC1TailGroups(UB_S, UB_N, gCnt);
        vmul(RvUb<float, UB_SQ>(), RvUb<float, UB_X1>(), RvUb<float, UB_X1>(), uReps, 1, 1, 1, 8, 8, 8);
        vcgadd(RvUb<float, UB_S>(), RvUb<float, UB_X1>(), uReps, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vcgadd(RvUb<float, UB_N>(), RvUb<float, UB_SQ>(), uReps, 1, 1, 8);
        pipe_barrier(PIPE_V);
        RvReduceC1Pair(UB_S, UB_N, UB_X1, UB_SQ, UB_T0, UB_T1, gCnt);
        set_flag(PIPE_V, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
        dSum += RvUb<float, UB_T0>()[0];
        totM2 += RvUb<float, UB_T1>()[0];
    }
}

static __attribute__((noinline))
__aicore__ void ColdStreamC1Stats(__gm__ float* xBase, uint32_t L, float eps,
                                  float& outMu, float& outSd, float& outInv) {
#ifndef __DAV_C220_CUBE__
    using namespace stream_c1_ub;
    RvResetMask();
    vector_dup(RvUb<float, UB_ONE>(), 1.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<float, UB_ZERO>(), 0.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<uint32_t, UB_CMP>(), UB_MK, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_cmpmask(RvUb<uint32_t, UB_CMP>());

    float totSum = 0.0f, totCnt = 0.0f;
    RvColdStreamC1Pass1(xBase, L, totSum, totCnt);
    if (totCnt == 0.0f) {
        union { float f; uint32_t u; } nu;
        nu.u = 0x7FC00000u;
        outMu = nu.f; outSd = nu.f; outInv = nu.f;
        return;
    }
    float mu = totSum / totCnt;
    float dSum = 0.0f, totM2 = 0.0f;
    RvColdStreamC1Pass2(xBase, L, mu, dSum, totM2);
    float dMu = dSum / totCnt;
    float var = (totM2 - dSum * dMu) / totCnt;
    if (var < 0.0f) var = 0.0f;
    mu += dMu;
    RvUb<float, UB_T0>()[0] = var;
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    vsqrt(RvUb<float, UB_T1>(), RvUb<float, UB_T0>(), 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    outMu = mu;
    outSd = RvUb<float, UB_T1>()[0];
    outInv = (outSd == 0.0f) ? 0.0f : (1.0f / (outSd + eps));
#else
    (void)xBase; (void)L; (void)eps; (void)outMu; (void)outSd; (void)outInv;
#endif
}

static __aicore__ __attribute__((always_inline)) inline void RvStreamC1FastPass1(
    __gm__ float* xB, uint32_t L, float& totSum, float& totSq) {
    using namespace stream_c1_ub;
    totSum = 0.0f;
    totSq = 0.0f;
    for (uint32_t r = 0u; r < L; r += TILE) {
        uint32_t n = (L - r > TILE) ? TILE : (L - r);
        uint32_t reps = RvStreamC1LoadTilePad(xB, r, n, 0u);
        uint8_t uReps = static_cast<uint8_t>(reps);
        uint32_t gCnt = reps << 3;
        RvZeroPadC1TailGroups(UB_S, UB_N, gCnt);
        vmul(RvUb<float, UB_SQ>(), RvUb<float, UB_X0>(), RvUb<float, UB_X0>(), uReps, 1, 1, 1, 8, 8, 8);
        vcgadd(RvUb<float, UB_S>(), RvUb<float, UB_X0>(), uReps, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vcgadd(RvUb<float, UB_N>(), RvUb<float, UB_SQ>(), uReps, 1, 1, 8);
        pipe_barrier(PIPE_V);
        RvReduceC1Pair(UB_S, UB_N, UB_SQ, UB_SQ + 2048u, UB_T0, UB_T1, gCnt);
        set_flag(PIPE_V, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
        totSum += RvUb<float, UB_T0>()[0];
        totSq += RvUb<float, UB_T1>()[0];
    }
}

static __aicore__ __attribute__((always_inline)) inline void RvStreamC1ResolveStats(
    __gm__ float* xB, uint32_t L, float invL, float eps, float totSum, float totSq,
    float& mu, float& sd, float& inv) {
    using namespace stream_c1_ub;
    union { float f; uint32_t u; } su, qu;
    su.f = totSum;
    qu.f = totSq;
    mu = totSum * invL;
    float sm = totSum * mu;
    bool fastOk = RvCheckScalarC1FastOk(su.u, qu.u, totSq, sm, eps);
    if (__builtin_expect(fastOk, 1)) {
        float var = (totSq - sm) * invL;
        if (var < 0.0f) var = 0.0f;
        RvUb<float, UB_T0>()[0] = var;
        set_flag(PIPE_S, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
        vsqrt(RvUb<float, UB_T1>(), RvUb<float, UB_T0>(), 1, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
        sd = RvUb<float, UB_T1>()[0];
        inv = (sd == 0.0f) ? 0.0f : (1.0f / (sd + eps));
    } else {
        ColdStreamC1Stats(xB, L, eps, mu, sd, inv);
    }
}

static __aicore__ __attribute__((always_inline)) inline void RvStreamC1Pass2Norm(
    __gm__ float* xB, __gm__ float* yB, uint32_t L, float mu, float inv, float bVal, uint32_t affine) {
    using namespace stream_c1_ub;
    uint32_t nTiles = (L + TILE - 1u) / TILE;
    uint32_t n0 = (L > TILE) ? TILE : L;
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    RvLoadF32Fast(UB_X0, xB, n0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    for (uint32_t ti = 0u; ti < nTiles; ++ti) {
        uint32_t r = ti * TILE;
        uint32_t n = (L - r > TILE) ? TILE : (L - r);
        uint32_t slot = ti & 1u;
        uint32_t xCur = slot ? UB_X1 : UB_X0;
        event_t evCur = slot ? EVENT_ID1 : EVENT_ID0;
        event_t evNxt = slot ? EVENT_ID0 : EVENT_ID1;
        if (ti + 1u < nTiles) {
            if (ti >= 1u) wait_flag(PIPE_MTE3, PIPE_MTE2, evNxt);
            uint32_t nxtN = (L - (r + n) > TILE) ? TILE : (L - (r + n));
            RvLoadF32Fast(slot ? UB_X0 : UB_X1, xB + r + n, nxtN);
            set_flag(PIPE_MTE2, PIPE_V, evNxt);
        }
        wait_flag(PIPE_MTE2, PIPE_V, evCur);
        uint8_t reps = static_cast<uint8_t>((n + 63u) >> 6);
        vadds(RvUb<float, UB_SQ>(), RvUbAt<float>(xCur), -mu, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(RvUbAt<float>(xCur), RvUb<float, UB_SQ>(), inv, reps, 1, 1, 8, 8);
        if (affine) {
            pipe_barrier(PIPE_V);
            vadds(RvUbAt<float>(xCur), RvUbAt<float>(xCur), bVal, reps, 1, 1, 8, 8);
        }
        set_flag(PIPE_V, PIPE_MTE3, evCur);
        wait_flag(PIPE_V, PIPE_MTE3, evCur);
        RvStoreF32Fast(yB + r, xCur, n);
        if (ti + 2u < nTiles) set_flag(PIPE_MTE3, PIPE_MTE2, evCur);
    }
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
}

static __aicore__ __attribute__((always_inline)) inline void RunStream2PassC1(
    __gm__ float* xGm, __gm__ float* yGm, __gm__ float* mGm, __gm__ float* sGm,
    GM_ADDR gamma, GM_ADDR beta, uint32_t B, uint32_t L, float eps, uint32_t affine,
    uint32_t blkIdx, uint32_t blkNum) {
    using namespace stream_c1_ub;
    float gVal = 1.0f, bVal = 0.0f;
    if (affine) {
        RvLoadScalarGB(UB_GB, gamma, beta, gVal, bVal);
    }
    float invL = 1.0f / static_cast<float>(static_cast<int32_t>(L));
    for (uint32_t b = blkIdx; b < B; b += blkNum) {
        __gm__ float* xB = xGm + static_cast<uint64_t>(b) * L;
        __gm__ float* yB = yGm + static_cast<uint64_t>(b) * L;
        float totSum = 0.0f, totSq = 0.0f;
        RvStreamC1FastPass1(xB, L, totSum, totSq);
        float mu = 0.0f, sd = 0.0f, inv = 0.0f;
        RvStreamC1ResolveStats(xB, L, invL, eps, totSum, totSq, mu, sd, inv);
        RvUb<float, UB_MU>()[0] = mu;
        RvUb<float, UB_SD>()[0] = sd;
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
        RvStoreF32(mGm + b, UB_MU, 1u);
        RvStoreF32(sGm + b, UB_SD, 1u);
        if (affine) inv *= gVal;
        RvStreamC1Pass2Norm(xB, yB, L, mu, inv, bVal, affine);
    }
}

}  // namespace revin_v9
