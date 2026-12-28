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

#include "revin_norm_pow2c_cold.h"

namespace revin_v9 {

namespace pow2c_1b_ub {
constexpr uint32_t UB_SQ = 0x06100u;
constexpr uint32_t UB_S0 = 0x0C200u;
constexpr uint32_t UB_Q0 = 0x0F300u;
constexpr uint32_t UB_S1 = 0x12400u;
constexpr uint32_t UB_Q1 = 0x13D00u;
}  // namespace pow2c_1b_ub

static __aicore__ __attribute__((always_inline)) inline void RvPow2C1BFold(
    uint32_t nRep, uint32_t& sFold, uint32_t& qFold) {
    using namespace pow2c_ub;
    using namespace pow2c_1b_ub;
    if (nRep == 32u) {
        vadd(RvUb<float, UB_S0>(), RvUb<float, UB_X>(), RvUb<float, UB_X + 256u>(), 16, 1, 1, 1, 8, 16, 16);
        vadd(RvUb<float, UB_Q0>(), RvUb<float, UB_SQ>(), RvUb<float, UB_SQ + 256u>(), 16, 1, 1, 1, 8, 16, 16);
        pipe_barrier(PIPE_V);
        vadd(RvUb<float, UB_S1>(), RvUb<float, UB_S0>(), RvUb<float, UB_S0 + 256u>(), 8, 1, 1, 1, 8, 16, 16);
        vadd(RvUb<float, UB_Q1>(), RvUb<float, UB_Q0>(), RvUb<float, UB_Q0 + 256u>(), 8, 1, 1, 1, 8, 16, 16);
        pipe_barrier(PIPE_V);
        vadd(RvUb<float, UB_S0>(), RvUb<float, UB_S1>(), RvUb<float, UB_S1 + 256u>(), 4, 1, 1, 1, 8, 16, 16);
        vadd(RvUb<float, UB_Q0>(), RvUb<float, UB_Q1>(), RvUb<float, UB_Q1 + 256u>(), 4, 1, 1, 1, 8, 16, 16);
        pipe_barrier(PIPE_V);
        vadd(RvUb<float, UB_S1>(), RvUb<float, UB_S0>(), RvUb<float, UB_S0 + 256u>(), 2, 1, 1, 1, 8, 16, 16);
        vadd(RvUb<float, UB_Q1>(), RvUb<float, UB_Q0>(), RvUb<float, UB_Q0 + 256u>(), 2, 1, 1, 1, 8, 16, 16);
        pipe_barrier(PIPE_V);
        vadd(RvUb<float, UB_S0>(), RvUb<float, UB_S1>(), RvUb<float, UB_S1 + 256u>(), 1, 1, 1, 1, 8, 16, 16);
        vadd(RvUb<float, UB_Q0>(), RvUb<float, UB_Q1>(), RvUb<float, UB_Q1 + 256u>(), 1, 1, 1, 1, 8, 16, 16);
        pipe_barrier(PIPE_V);
        sFold = UB_S0;
        qFold = UB_Q0;
        return;
    }
    RvFold64PairEOPtr(sFold, qFold, UB_X, UB_SQ, UB_S0, UB_Q0, nRep);
    if (sFold == UB_X) {
        vadds(RvUb<float, UB_S0>(), RvUb<float, UB_X>(), 0.0f, 1, 1, 1, 8, 8);
        vadds(RvUb<float, UB_Q0>(), RvUb<float, UB_SQ>(), 0.0f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        sFold = UB_S0;
        qFold = UB_Q0;
    }
}

static __aicore__ __attribute__((always_inline)) inline void RvPow2C1BComputeStats(
    uint32_t sFold, uint32_t qFold, uint32_t C, uint64_t cMask, float invL, float eps) {
    using namespace pow2c_ub;
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    RvReduceTailPow2C8Pair(UB_SUM, UB_SQS, sFold, qFold, UB_GATH4, UB_GATH2, UB_T0, UB_T1, C);

    RvGuardAddrs ga = {UB_SUM, UB_SQS, UB_MU, UB_VAR, UB_DEN, UB_T0, UB_T1, UB_ONE, UB_ZERO, UB_CHK};
    RvEmitFastStatsGuard<true, true, EVENT_ID2>(ga, 0xFFULL, cMask, invL);
    pipe_barrier(PIPE_V);
    vsqrt(RvUb<float, UB_SD>(), RvUb<float, UB_VAR>(), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(RvUb<float, UB_DEN>(), RvUb<float, UB_SD>(), eps, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(RvUb<float, UB_INV>(), RvUb<float, UB_ONE>(), RvUb<float, UB_DEN>(), 1, 1, 1, 1, 8, 8, 8);
    RvResetMask();
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvPow2C1BFastFinish(
    uint8_t uRep, uint32_t C, uint32_t lc, __gm__ float* mGm, __gm__ float* sGm, __gm__ float* yGm) {
    using namespace pow2c_ub;
    using namespace pow2c_1b_ub;
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    if constexpr (AFF) {
        wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
        vmul(RvUb<float, UB_INV>(), RvUb<float, UB_INV>(), RvUb<float, UB_G8>(), 1, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
    } else {
        pipe_barrier(PIPE_V);
    }
    vmul(RvUb<float, UB_X>(), RvUb<float, UB_SQ>(), RvUb<float, UB_INV>(), uRep, 1, 1, 0, 8, 8, 0);
    if constexpr (AFF) {
        pipe_barrier(PIPE_V);
        vadd(RvUb<float, UB_X>(), RvUb<float, UB_X>(), RvUb<float, UB_B8>(), uRep, 1, 1, 0, 8, 8, 0);
    }
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    RvStoreF32(mGm, UB_MU, C);
    RvStoreF32(sGm, UB_SD, C);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    RvStoreF32Fast(yGm, UB_X, lc);
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvPow2C1BLoadAndSquare(
    __gm__ float* xGm, GM_ADDR gamma, GM_ADDR beta, uint32_t lc, uint32_t C, uint8_t uRep) {
    using namespace pow2c_ub;
    using namespace pow2c_1b_ub;
    RvLoadF32Fast(UB_X, xGm, lc);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if constexpr (AFF) {
        RvLoadF32(UB_G8, reinterpret_cast<__gm__ float*>(gamma), C);
        RvLoadF32(UB_B8, reinterpret_cast<__gm__ float*>(beta), C);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    } else {
        (void)gamma;
        (void)beta;
    }
    RvInitPow2CGath(UB_GATH4, UB_GATH2, C);
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    vector_dup(RvUb<float, UB_ONE>(), 1.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<float, UB_ZERO>(), 0.0f, 1, 1, 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vmul(RvUb<float, UB_SQ>(), RvUb<float, UB_X>(), RvUb<float, UB_X>(), uRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <bool AFF>
__aicore__ inline void RunUbPow2C1BRaw(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                       GM_ADDR mean, GM_ADDR sdout, uint64_t blc, float eps) {
    using namespace pow2c_ub;
    using namespace pow2c_1b_ub;
    AscendC::ICachePreLoad(2);
    RvResetMask();

    uint32_t B = static_cast<uint32_t>(blc >> 32);
    uint32_t L = static_cast<uint32_t>((blc >> 16) & 0xFFFFu);
    uint32_t C = static_cast<uint32_t>(blc & 0xFFFFu);
    uint32_t b = static_cast<uint32_t>(get_block_idx());
    if (b >= B) return;

    uint32_t lc = L * C;
    uint32_t nRep = lc >> 6;
    uint8_t uRep = static_cast<uint8_t>(nRep);
    float invL = 1.0f / static_cast<float>(static_cast<int32_t>(L));
    uint64_t cMask = (1ULL << C) - 1ULL;
    __gm__ float* xGm = reinterpret_cast<__gm__ float*>(x) + static_cast<uint64_t>(b) * lc;
    __gm__ float* yGm = reinterpret_cast<__gm__ float*>(y) + static_cast<uint64_t>(b) * lc;
    __gm__ float* mGm = reinterpret_cast<__gm__ float*>(mean) + static_cast<uint64_t>(b) * C;
    __gm__ float* sGm = reinterpret_cast<__gm__ float*>(sdout) + static_cast<uint64_t>(b) * C;

    RvPow2C1BLoadAndSquare<AFF>(xGm, gamma, beta, lc, C, uRep);
    uint32_t sFold = 0u, qFold = 0u;
    RvPow2C1BFold(nRep, sFold, qFold);
    RvPow2C1BComputeStats(sFold, qFold, C, cMask, invL, eps);
    pipe_barrier(PIPE_V);
    vsub(RvUb<float, UB_SQ>(), RvUb<float, UB_X>(), RvUb<float, UB_MU>(), uRep, 1, 1, 0, 8, 8, 0);
    if constexpr (AFF) {
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        RvReplicatePow2C8(UB_G8, C);
        RvReplicatePow2C8(UB_B8, C);
        set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    }
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    if (__builtin_expect(RvReadFastGuard<true>(UB_CHK, eps), 1)) {
        RvPow2C1BFastFinish<AFF>(uRep, C, lc, mGm, sGm, yGm);
        return;
    }
    RvPow2C1BColdInline<AFF>(L, C, lc, cMask, eps, mGm, sGm, yGm);
}

static __aicore__ __attribute__((always_inline)) inline void RvPow2CMultiFold(
    uint32_t nRep, uint8_t uRep, uint32_t C) {
    using namespace pow2c_ub;
    constexpr uint32_t M_SQ = 0x0C000u;
    constexpr uint32_t M_FA = 0x18000u;
    constexpr uint32_t M_FB = 0x1E000u;
    if (nRep == 1u) {
        vmul(RvUb<float, M_SQ>(), RvUb<float, UB_X>(), RvUb<float, UB_X>(), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        RvReduceTailPow2C(UB_SUM, UB_X, C);
        RvReduceTailPow2C(UB_SQS, M_SQ, C);
        return;
    }
    vmul(RvUb<float, M_SQ>(), RvUb<float, UB_X>(), RvUb<float, UB_X>(), uRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    uint32_t sFold = RvFold64EO(M_FA, M_FB, UB_X, nRep);
    RvReduceTailPow2C(UB_SUM, sFold, C);
    uint32_t qFold = RvFold64EO(M_FA, M_FB, M_SQ, nRep);
    RvReduceTailPow2C(UB_SQS, qFold, C);
}

static __aicore__ __attribute__((always_inline)) inline void RvPow2CMultiFastNorm(
    uint8_t uRep, uint32_t C, uint32_t affine) {
    using namespace pow2c_ub;
    constexpr uint32_t M_SQ = 0x0C000u;
    RvReplicatePow2C8(UB_MU, C);
    RvReplicatePow2C8(UB_INV, C);
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    if (affine) {
        vmul(RvUb<float, UB_INV>(), RvUb<float, UB_INV>(), RvUb<float, UB_G8>(), 1, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
    }
    vsub(RvUb<float, M_SQ>(), RvUb<float, UB_X>(), RvUb<float, UB_MU>(), uRep, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vmul(RvUb<float, UB_X>(), RvUb<float, M_SQ>(), RvUb<float, UB_INV>(), uRep, 1, 1, 0, 8, 8, 0);
    if (affine) {
        pipe_barrier(PIPE_V);
        vadd(RvUb<float, UB_X>(), RvUb<float, UB_X>(), RvUb<float, UB_B8>(), uRep, 1, 1, 0, 8, 8, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void RvPow2CMultiBatchStep(
    uint64_t b, uint32_t L, uint32_t C, uint32_t lc, uint32_t nRep, uint8_t uRep,
    uint64_t cMask, float invL, float eps, uint32_t affine,
    __gm__ float* xGm, __gm__ float* yGm, __gm__ float* mGm, __gm__ float* sGm) {
    using namespace pow2c_ub;
    RvLoadF32Fast(UB_X, xGm + b * lc, lc);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RvPow2CMultiFold(nRep, uRep, C);

    RvGuardAddrs ga = {UB_SUM, UB_SQS, UB_MU, UB_VAR, UB_DEN, UB_T0, UB_T1, UB_ONE, UB_ZERO, UB_CHK};
    RvEmitFastStatsGuard<false, true, EVENT_ID2>(ga, cMask, cMask, invL);
    pipe_barrier(PIPE_V);
    vsqrt(RvUb<float, UB_SD>(), RvUb<float, UB_VAR>(), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(RvUb<float, UB_DEN>(), RvUb<float, UB_SD>(), eps, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(RvUb<float, UB_INV>(), RvUb<float, UB_ONE>(), RvUb<float, UB_DEN>(), 1, 1, 1, 1, 8, 8, 8);
    RvResetMask();
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);

    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    bool fastOk = RvReadFastGuard<true>(UB_CHK, eps);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    if (__builtin_expect(fastOk, 1)) {
        RvPow2CMultiFastNorm(uRep, C, affine);
    } else {
        ColdPow2CBatch(UB_X, L, C, nRep, UB_MU, UB_SD, UB_G8, UB_B8, eps, affine != 0u);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    RvStoreF32(mGm + b * C, UB_MU, C);
    RvStoreF32(sGm + b * C, UB_SD, C);
    RvStoreF32Fast(yGm + b * lc, UB_X, lc);
}

__aicore__ inline void RunUbPow2CMultiRaw(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                          GM_ADDR mean, GM_ADDR sdout, uint32_t B, uint32_t L,
                                          uint32_t C, float eps, uint32_t affine, uint32_t cacheMode) {
    using namespace pow2c_ub;
    RvResetMask();
    x = RvAlterReadNC(x, cacheMode);
    y = RvAlterWriteNC(y, cacheMode);

    uint32_t bStart = 0u, myB = 0u;
    if (!RvSplitBatchRange(B, bStart, myB)) {
        return;
    }

    uint32_t lc = L * C;
    uint32_t nRep = lc >> 6;
    uint8_t uRep = static_cast<uint8_t>(nRep);
    float invL = 1.0f / static_cast<float>(static_cast<int32_t>(L));
    uint64_t cMask = (1ULL << C) - 1ULL;

    vector_dup(RvUb<float, UB_ONE>(), 1.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<float, UB_ZERO>(), 0.0f, 1, 1, 1, 8, 8);
    if (affine) {
        RvLoadF32(UB_G8, reinterpret_cast<__gm__ float*>(gamma), C);
        RvLoadF32(UB_B8, reinterpret_cast<__gm__ float*>(beta), C);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
        RvReplicatePow2C8(UB_G8, C);
        RvReplicatePow2C8(UB_B8, C);
        set_flag(PIPE_S, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    }

    __gm__ float* xGm = reinterpret_cast<__gm__ float*>(x);
    __gm__ float* yGm = reinterpret_cast<__gm__ float*>(y);
    __gm__ float* mGm = reinterpret_cast<__gm__ float*>(mean);
    __gm__ float* sGm = reinterpret_cast<__gm__ float*>(sdout);
    for (uint32_t bi = 0u; bi < myB; ++bi) {
        if (bi > 0u) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
        RvPow2CMultiBatchStep(static_cast<uint64_t>(bStart + bi), L, C, lc, nRep, uRep,
                              cMask, invL, eps, affine, xGm, yGm, mGm, sGm);
    }
}

}  // namespace revin_v9
