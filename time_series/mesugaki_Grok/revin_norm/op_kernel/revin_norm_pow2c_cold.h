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

namespace pow2c_ub {
constexpr uint32_t UB_X = 0x00000u;
constexpr uint32_t UB_SUM = 0x2E000u;
constexpr uint32_t UB_SQS = 0x2E100u;
constexpr uint32_t UB_MU = 0x2E200u;
constexpr uint32_t UB_VAR = 0x2E300u;
constexpr uint32_t UB_SD = 0x2E400u;
constexpr uint32_t UB_DEN = 0x2E500u;
constexpr uint32_t UB_INV = 0x2E600u;
constexpr uint32_t UB_T0 = 0x2E700u;
constexpr uint32_t UB_T1 = 0x2E800u;
constexpr uint32_t UB_ONE = 0x2E900u;
constexpr uint32_t UB_ZERO = 0x2EA00u;
constexpr uint32_t UB_CHK = 0x2EB00u;
constexpr uint32_t UB_G8 = 0x2EC00u;
constexpr uint32_t UB_B8 = 0x2ED00u;
constexpr uint32_t UB_GATH4 = 0x2EE00u;
constexpr uint32_t UB_GATH2 = 0x2EF00u;

constexpr uint32_t C_A = 0x0C000u;
constexpr uint32_t C_B = 0x18000u;
constexpr uint32_t C_FA = 0x24000u;
constexpr uint32_t C_FB = 0x2A000u;
constexpr uint32_t C_MK = 0x2D000u;
constexpr uint32_t C_SUM = 0x2D600u;
constexpr uint32_t C_CNT = 0x2D700u;
constexpr uint32_t C_DEN = 0x2D800u;
constexpr uint32_t C_ICNT = 0x2D900u;
constexpr uint32_t C_VAR = 0x2DA00u;
constexpr uint32_t C_INV = 0x2DB00u;
constexpr uint32_t C_ONE = 0x2DC00u;
constexpr uint32_t C_ZERO = 0x2DD00u;
constexpr uint32_t C_NAN = 0x2DE00u;
constexpr uint32_t C_CMP = 0x2DF00u;
}  // namespace pow2c_ub

static __aicore__ __attribute__((always_inline)) inline void RvColdPow2CSumCntMean(
    uint32_t xOff, uint8_t uRep, uint32_t nRep, uint32_t C, uint32_t muOff) {
    using namespace pow2c_ub;
    vcmpv_eq(RvUb<uint8_t, C_MK>(), RvUbAt<float>(xOff), RvUbAt<float>(xOff), uRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, C_A>(), RvUbAt<float>(xOff), RvUb<float, C_ZERO>(), uRep, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
    vsel(RvUb<float, C_B>(), RvUb<float, C_ONE>(), RvUb<float, C_ZERO>(), uRep, 1, 1, 1, 8, 0, 0, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);

    uint32_t sFold = RvFold64EO(C_FA, C_FB, C_A, nRep);
    RvReduceTailPow2C(C_SUM, sFold, C);
    uint32_t nFold = RvFold64EO(C_FA, C_FB, C_B, nRep);
    RvReduceTailPow2C(C_CNT, nFold, C);

    vcmp_eq(RvUb<float, C_CNT>(), RvUb<float, C_ZERO>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, C_DEN>(), RvUb<float, C_ONE>(), RvUb<float, C_CNT>(), 1, 1, 1, 1, 8, 8, 8, REVIN_VSEL_SPR);
    pipe_barrier(PIPE_V);
    vdiv(RvUb<float, C_ICNT>(), RvUb<float, C_ONE>(), RvUb<float, C_DEN>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(RvUbAt<float>(muOff), RvUb<float, C_SUM>(), RvUb<float, C_ICNT>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUbAt<float>(muOff), RvUb<float, C_NAN>(), RvUbAt<float>(muOff), 1, 1, 1, 1, 8, 8, 8, REVIN_VSEL_SPR);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    RvReplicatePow2C8(muOff, C);
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
}

static __aicore__ __attribute__((always_inline)) inline void RvColdPow2CRefineMean(
    uint32_t xOff, uint8_t uRep, uint32_t nRep, uint32_t C, uint32_t muOff) {
    using namespace pow2c_ub;
    vsub(RvUb<float, C_A>(), RvUbAt<float>(xOff), RvUbAt<float>(muOff), uRep, 1, 1, 0, 8, 8, 0);
    set_cmpmask(RvUb<uint32_t, C_CMP>());
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, C_A>(), RvUb<float, C_A>(), RvUb<float, C_ZERO>(), uRep, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    uint32_t dFold = RvFold64EO(C_FA, C_FB, C_A, nRep);
    RvReduceTailPow2C(C_SUM, dFold, C);
    vmul(RvUb<float, C_SUM>(), RvUb<float, C_SUM>(), RvUb<float, C_ICNT>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(RvUbAt<float>(muOff), RvUbAt<float>(muOff), RvUb<float, C_SUM>(), 1, 1, 1, 1, 8, 8, 8);
    vcmp_eq(RvUb<float, C_CNT>(), RvUb<float, C_ZERO>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUbAt<float>(muOff), RvUb<float, C_NAN>(), RvUbAt<float>(muOff), 1, 1, 1, 1, 8, 8, 8, REVIN_VSEL_SPR);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    RvReplicatePow2C8(muOff, C);
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
}

static __aicore__ __attribute__((always_inline)) inline void RvColdPow2CVarNorm(
    uint32_t xOff, uint8_t uRep, uint32_t nRep, uint32_t C, uint32_t muOff,
    uint32_t sdOff, uint32_t g8Off, uint32_t b8Off, float eps, bool aff) {
    using namespace pow2c_ub;
    vsub(RvUbAt<float>(xOff), RvUbAt<float>(xOff), RvUbAt<float>(muOff), uRep, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vmul(RvUb<float, C_A>(), RvUbAt<float>(xOff), RvUbAt<float>(xOff), uRep, 1, 1, 1, 8, 8, 8);
    set_cmpmask(RvUb<uint32_t, C_CMP>());
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, C_A>(), RvUb<float, C_A>(), RvUb<float, C_ZERO>(), uRep, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    uint32_t vFold = RvFold64EO(C_FA, C_FB, C_A, nRep);
    RvReduceTailPow2C(C_SUM, vFold, C);
    vmul(RvUb<float, C_VAR>(), RvUb<float, C_SUM>(), RvUb<float, C_ICNT>(), 1, 1, 1, 1, 8, 8, 8);
    vcmp_eq(RvUb<float, C_CNT>(), RvUb<float, C_ZERO>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, C_VAR>(), RvUb<float, C_NAN>(), RvUb<float, C_VAR>(), 1, 1, 1, 1, 8, 8, 8, REVIN_VSEL_SPR);
    pipe_barrier(PIPE_V);

    RvComputeSdInv64(sdOff, C_INV, C_VAR, C_DEN, C_ONE, C_ZERO, eps);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    RvReplicatePow2C8(C_INV, C);
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    if (aff) {
        vmul(RvUb<float, C_INV>(), RvUb<float, C_INV>(), RvUbAt<float>(g8Off), 1, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
    }
    vmul(RvUbAt<float>(xOff), RvUbAt<float>(xOff), RvUb<float, C_INV>(), uRep, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);
    if (aff) {
        vadd(RvUbAt<float>(xOff), RvUbAt<float>(xOff), RvUbAt<float>(b8Off), uRep, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
    }
}

static __attribute__((noinline))
__aicore__ void ColdPow2CBatch(uint32_t xOff, uint32_t L, uint32_t C, uint32_t nRep,
                               uint32_t muOff, uint32_t sdOff, uint32_t g8Off, uint32_t b8Off,
                               float eps, bool aff) {
#ifndef __DAV_C220_CUBE__
    using namespace pow2c_ub;
    (void)L;
    RvResetMask();
    uint8_t uRep = static_cast<uint8_t>(nRep);
    vector_dup(RvUb<float, C_ONE>(), 1.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<float, C_ZERO>(), 0.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<uint32_t, C_NAN>(), 0x7FC00000u, 1, 1, 1, 8, 8);
    vector_dup(RvUb<uint32_t, C_CMP>(), C_MK, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_cmpmask(RvUb<uint32_t, C_CMP>());
    pipe_barrier(PIPE_V);

    RvColdPow2CSumCntMean(xOff, uRep, nRep, C, muOff);
    RvColdPow2CRefineMean(xOff, uRep, nRep, C, muOff);
    RvColdPow2CVarNorm(xOff, uRep, nRep, C, muOff, sdOff, g8Off, b8Off, eps, aff);
#else
    (void)xOff; (void)L; (void)C; (void)nRep; (void)muOff; (void)sdOff;
    (void)g8Off; (void)b8Off; (void)eps; (void)aff;
#endif
}

static __aicore__ __attribute__((always_inline)) inline void RvPow2C1BColdStats1(
    __ubuf__ float* xp, uint32_t L, uint32_t C, uint32_t c, __ubuf__ float* mp, __ubuf__ float* vp) {
    float sum = 0.0f;
    uint32_t cnt = 0u;
    for (uint32_t t = 0u; t < L; ++t) {
        float v = xp[t * C + c];
        if (v == v) { sum += v; ++cnt; }
    }
    if (cnt == 0u) {
        float nanV = xp[c];
        mp[c] = nanV;
        vp[c] = nanV;
        return;
    }
    float invC = 1.0f / static_cast<float>(static_cast<int32_t>(cnt));
    float mu = sum * invC;
    float dSum = 0.0f;
    for (uint32_t t = 0u; t < L; ++t) {
        float v = xp[t * C + c];
        if (v == v) dSum += (v - mu);
    }
    mu += dSum * invC;
    float ss = 0.0f;
    for (uint32_t t = 0u; t < L; ++t) {
        float v = xp[t * C + c];
        if (v == v) { float d = v - mu; ss += d * d; }
    }
    mp[c] = mu;
    vp[c] = ss * invC;
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvPow2C1BColdNorm1(
    __ubuf__ float* xp, uint32_t L, uint32_t C, uint32_t c, float mu, float sd,
    float eps, __ubuf__ float* gp, __ubuf__ float* bp) {
    if (!(mu == mu)) {
        for (uint32_t t = 0u; t < L; ++t) xp[t * C + c] = mu;
        return;
    }
    if (sd == 0.0f) {
        float y0 = AFF ? bp[c] : 0.0f;
        for (uint32_t t = 0u; t < L; ++t) {
            float v = xp[t * C + c];
            xp[t * C + c] = (v == v) ? y0 : v;
        }
        return;
    }
    float inv = (AFF ? gp[c] : 1.0f) / (sd + eps);
    float bt = AFF ? bp[c] : 0.0f;
    for (uint32_t t = 0u; t < L; ++t) {
        float v = xp[t * C + c];
        float r = (v - mu) * inv;
        xp[t * C + c] = AFF ? (r + bt) : r;
    }
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvPow2C1BColdInline(
    uint32_t L, uint32_t C, uint32_t lc, uint64_t cMask, float eps,
    __gm__ float* mGm, __gm__ float* sGm, __gm__ float* yGm) {
    using namespace pow2c_ub;
    if constexpr (AFF) wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    __ubuf__ float* xp = RvUb<float, UB_X>();
    __ubuf__ float* mp = RvUb<float, UB_MU>();
    __ubuf__ float* vp = RvUb<float, UB_VAR>();
    __ubuf__ float* sp = RvUb<float, UB_SD>();
    __ubuf__ float* gp = RvUb<float, UB_G8>();
    __ubuf__ float* bp = RvUb<float, UB_B8>();
    for (uint32_t c = 0u; c < C; ++c) {
        RvPow2C1BColdStats1(xp, L, C, c, mp, vp);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    set_vector_mask(0ULL, cMask);
    vsqrt(RvUb<float, UB_SD>(), RvUb<float, UB_VAR>(), 1, 1, 1, 8, 8);
    RvResetMask();
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    for (uint32_t c = 0u; c < C; ++c) {
        RvPow2C1BColdNorm1<AFF>(xp, L, C, c, mp[c], sp[c], eps, gp, bp);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    RvStoreF32(mGm, UB_MU, C);
    RvStoreF32(sGm, UB_SD, C);
    RvStoreF32Fast(yGm, UB_X, lc);
}

}  // namespace revin_v9
