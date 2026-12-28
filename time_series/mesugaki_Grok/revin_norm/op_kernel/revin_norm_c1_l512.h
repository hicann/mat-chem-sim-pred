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

namespace c1_l512_ub {
constexpr uint32_t L = 512u;
constexpr uint32_t UB_X0 = 0x00000u;
constexpr uint32_t UB_X1 = 0x0B100u;
constexpr uint32_t ACC_STR = 5888u;
constexpr uint32_t UB_TMP2 = 0x16200u;
constexpr uint32_t UB_A_S0 = 0x21300u;
constexpr uint32_t UB_A_S1 = UB_A_S0 + 1u * ACC_STR;
constexpr uint32_t UB_A_S2 = UB_A_S0 + 2u * ACC_STR;
constexpr uint32_t UB_A_S3 = UB_A_S0 + 3u * ACC_STR;
constexpr uint32_t UB_A_Q0 = UB_A_S0 + 4u * ACC_STR;
constexpr uint32_t UB_A_Q1 = UB_A_S0 + 5u * ACC_STR;
constexpr uint32_t UB_A_Q2 = UB_A_S0 + 6u * ACC_STR;
constexpr uint32_t UB_A_Q3 = UB_A_S0 + 7u * ACC_STR;
constexpr uint32_t UB_TQ0 = UB_TMP2 + 0u * ACC_STR;
constexpr uint32_t UB_TQ1 = UB_TMP2 + 1u * ACC_STR;
constexpr uint32_t UB_TQ2 = UB_TMP2 + 2u * ACC_STR;
constexpr uint32_t UB_TQ3 = UB_TMP2 + 3u * ACC_STR;
constexpr uint32_t UB_MU0 = 0x2CC00u;
constexpr uint32_t UB_MU1 = 0x2CD00u;
constexpr uint32_t UB_SD0 = 0x2CE00u;
constexpr uint32_t UB_SD1 = 0x2CF00u;
constexpr uint32_t UB_SUM = 0x2D000u;
constexpr uint32_t UB_SQ = 0x2D100u;
constexpr uint32_t UB_VAR = 0x2D200u;
constexpr uint32_t UB_INV = 0x2D300u;
constexpr uint32_t UB_DEN = 0x2D400u;
constexpr uint32_t UB_T0 = 0x2E900u;
constexpr uint32_t UB_T1 = 0x2EA00u;
constexpr uint32_t UB_ONE = 0x2EB00u;
constexpr uint32_t UB_ZERO = 0x2EC00u;
constexpr uint32_t UB_BMU = 0x2ED00u;
constexpr uint32_t UB_BINV = 0x2F000u;
constexpr uint32_t UB_CHK = 0x2F300u;

constexpr uint32_t COLD_TMP = 0x1A300u;
constexpr uint32_t COLD_CLN = COLD_TMP;
constexpr uint32_t COLD_CNTL = COLD_TMP + 2048u;
constexpr uint32_t COLD_MK = COLD_TMP + 4096u;
constexpr uint32_t COLD_CMP = COLD_TMP + 4352u;
constexpr uint32_t COLD_S = COLD_TMP + 4608u;
constexpr uint32_t COLD_N = COLD_TMP + 4864u;
}  // namespace c1_l512_ub

static __aicore__ __attribute__((always_inline)) inline void RvColdC1L512RowSumCnt(
    uint32_t rOff, float& sum, float& cnt) {
    using namespace c1_l512_ub;
    vcmpv_eq(RvUb<uint8_t, COLD_MK>(), RvUbAt<float>(rOff), RvUbAt<float>(rOff), 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, COLD_CLN>(), RvUbAt<float>(rOff), RvUb<float, UB_ZERO>(), 8, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
    vsel(RvUb<float, COLD_CNTL>(), RvUb<float, UB_ONE>(), RvUb<float, UB_ZERO>(), 8, 1, 1, 1, 8, 0, 0, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vcgadd(RvUb<float, COLD_S>(), RvUb<float, COLD_CLN>(), 8, 1, 1, 8);
    vcgadd(RvUb<float, COLD_N>(), RvUb<float, COLD_CNTL>(), 8, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcadd(RvUb<float, UB_T0>(), RvUb<float, COLD_S>(), 1, 1, 1, 8, 0);
    vcadd(RvUb<float, UB_T1>(), RvUb<float, COLD_N>(), 1, 1, 1, 8, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    sum = RvUb<float, UB_T0>()[0];
    cnt = RvUb<float, UB_T1>()[0];
}

static __aicore__ __attribute__((always_inline)) inline void RvColdC1L512RowNorm(
    uint32_t rOff, uint32_t muCur, uint32_t sdCur, uint32_t i,
    float sum, float cnt, float eps, float gVal, float bVal, bool aff) {
    using namespace c1_l512_ub;
    float mu = sum / cnt;
    vadds(RvUb<float, COLD_CLN>(), RvUbAt<float>(rOff), -mu, 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, COLD_CNTL>(), RvUb<float, COLD_CLN>(), RvUb<float, UB_ZERO>(), 8, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vcgadd(RvUb<float, COLD_S>(), RvUb<float, COLD_CNTL>(), 8, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcadd(RvUb<float, UB_T0>(), RvUb<float, COLD_S>(), 1, 1, 1, 8, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    mu += RvUb<float, UB_T0>()[0] / cnt;
    RvUbAt<float>(muCur)[i] = mu;

    vadds(RvUbAt<float>(rOff), RvUbAt<float>(rOff), -mu, 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(RvUb<float, COLD_CLN>(), RvUbAt<float>(rOff), RvUbAt<float>(rOff), 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, COLD_CLN>(), RvUb<float, COLD_CLN>(), RvUb<float, UB_ZERO>(), 8, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vcgadd(RvUb<float, COLD_S>(), RvUb<float, COLD_CLN>(), 8, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcadd(RvUb<float, UB_T0>(), RvUb<float, COLD_S>(), 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vmuls(RvUb<float, UB_T0>(), RvUb<float, UB_T0>(), 1.0f / cnt, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsqrt(RvUb<float, UB_T1>(), RvUb<float, UB_T0>(), 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);

    float sd = RvUb<float, UB_T1>()[0];
    RvUbAt<float>(sdCur)[i] = sd;
    float inv = (sd == 0.0f) ? 0.0f : (1.0f / (sd + eps));
    if (aff) inv *= gVal;
    vmuls(RvUbAt<float>(rOff), RvUbAt<float>(rOff), inv, 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (aff) {
        vadds(RvUbAt<float>(rOff), RvUbAt<float>(rOff), bVal, 8, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

static __aicore__ __attribute__((always_inline)) inline void ColdC1L512Tile(
    uint32_t xCur, uint32_t muCur, uint32_t sdCur, uint32_t nb, float eps, float gVal, float bVal, bool aff) {
#ifndef __DAV_C220_CUBE__
    using namespace c1_l512_ub;
    RvResetMask();
    vector_dup(RvUb<uint32_t, COLD_CMP>(), COLD_MK, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_cmpmask(RvUb<uint32_t, COLD_CMP>());
    pipe_barrier(PIPE_V);
    for (uint32_t i = 0u; i < nb; ++i) {
        uint32_t rOff = xCur + (i << 11);
        float sum = 0.0f, cnt = 0.0f;
        RvColdC1L512RowSumCnt(rOff, sum, cnt);
        if (cnt == 0.0f) {
            RvUbAt<uint32_t>(muCur)[i] = 0x7FC00000u;
            RvUbAt<uint32_t>(sdCur)[i] = 0x7FC00000u;
        } else {
            RvColdC1L512RowNorm(rOff, muCur, sdCur, i, sum, cnt, eps, gVal, bVal, aff);
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
#else
    (void)xCur; (void)muCur; (void)sdCur; (void)nb; (void)eps; (void)gVal; (void)bVal; (void)aff;
#endif
}

static __aicore__ __attribute__((always_inline)) inline void RvC1L512PlanTiles(
    uint32_t myB, uint32_t& t0, uint32_t& btBody, uint32_t& numTiles) {
    t0 = myB;
    btBody = 22u;
    numTiles = 1u;
    if (myB <= 11u) {
        return;
    }
    if (myB <= 44u) {
        t0 = (myB * 2u) / 5u;
        if (t0 < 6u) t0 = 6u;
        if (myB - t0 > 22u) t0 = myB - 22u;
        btBody = myB - t0;
        numTiles = 2u;
    } else if (myB <= 66u) {
        t0 = (myB > 50u) ? (myB - 44u) : 6u;
        btBody = (myB - t0 + 1u) >> 1;
        numTiles = 3u;
    } else {
        t0 = 8u;
        numTiles = 1u + ((myB - t0 + btBody - 1u) / btBody);
    }
}

static __aicore__ __attribute__((always_inline)) inline void RvC1L512AccumMoments(
    uint32_t xCur, uint8_t uNb, uint8_t nGrp) {
    using namespace c1_l512_ub;
    vadd(RvUb<float, UB_A_S0>(), RvUbAt<float>(xCur + 0u), RvUbAt<float>(xCur + 256u), uNb, 1, 1, 1, 8, 64, 64);
    vadd(RvUb<float, UB_A_S1>(), RvUbAt<float>(xCur + 512u), RvUbAt<float>(xCur + 768u), uNb, 1, 1, 1, 8, 64, 64);
    vadd(RvUb<float, UB_A_S2>(), RvUbAt<float>(xCur + 1024u), RvUbAt<float>(xCur + 1280u), uNb, 1, 1, 1, 8, 64, 64);
    vadd(RvUb<float, UB_A_S3>(), RvUbAt<float>(xCur + 1536u), RvUbAt<float>(xCur + 1792u), uNb, 1, 1, 1, 8, 64, 64);
    vmul(RvUb<float, UB_A_Q0>(), RvUbAt<float>(xCur + 0u), RvUbAt<float>(xCur + 0u), uNb, 1, 1, 1, 8, 64, 64);
    vmul(RvUb<float, UB_A_Q1>(), RvUbAt<float>(xCur + 512u), RvUbAt<float>(xCur + 512u), uNb, 1, 1, 1, 8, 64, 64);
    vmul(RvUb<float, UB_A_Q2>(), RvUbAt<float>(xCur + 1024u), RvUbAt<float>(xCur + 1024u), uNb, 1, 1, 1, 8, 64, 64);
    vmul(RvUb<float, UB_A_Q3>(), RvUbAt<float>(xCur + 1536u), RvUbAt<float>(xCur + 1536u), uNb, 1, 1, 1, 8, 64, 64);
    vmul(RvUb<float, UB_TQ0>(), RvUbAt<float>(xCur + 256u), RvUbAt<float>(xCur + 256u), uNb, 1, 1, 1, 8, 64, 64);
    vmul(RvUb<float, UB_TQ1>(), RvUbAt<float>(xCur + 768u), RvUbAt<float>(xCur + 768u), uNb, 1, 1, 1, 8, 64, 64);
    vmul(RvUb<float, UB_TQ2>(), RvUbAt<float>(xCur + 1280u), RvUbAt<float>(xCur + 1280u), uNb, 1, 1, 1, 8, 64, 64);
    vmul(RvUb<float, UB_TQ3>(), RvUbAt<float>(xCur + 1792u), RvUbAt<float>(xCur + 1792u), uNb, 1, 1, 1, 8, 64, 64);
    pipe_barrier(PIPE_V);

    vadd(RvUb<float, UB_A_Q0>(), RvUb<float, UB_A_Q0>(), RvUb<float, UB_TQ0>(), uNb, 1, 1, 1, 8, 8, 8);
    vadd(RvUb<float, UB_A_Q1>(), RvUb<float, UB_A_Q1>(), RvUb<float, UB_TQ1>(), uNb, 1, 1, 1, 8, 8, 8);
    vadd(RvUb<float, UB_A_Q2>(), RvUb<float, UB_A_Q2>(), RvUb<float, UB_TQ2>(), uNb, 1, 1, 1, 8, 8, 8);
    vadd(RvUb<float, UB_A_Q3>(), RvUb<float, UB_A_Q3>(), RvUb<float, UB_TQ3>(), uNb, 1, 1, 1, 8, 8, 8);
    vadd(RvUb<float, UB_A_S0>(), RvUb<float, UB_A_S0>(), RvUb<float, UB_A_S1>(), uNb, 1, 1, 1, 8, 8, 8);
    vadd(RvUb<float, UB_A_S2>(), RvUb<float, UB_A_S2>(), RvUb<float, UB_A_S3>(), uNb, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadd(RvUb<float, UB_A_Q0>(), RvUb<float, UB_A_Q0>(), RvUb<float, UB_A_Q1>(), uNb, 1, 1, 1, 8, 8, 8);
    vadd(RvUb<float, UB_A_Q2>(), RvUb<float, UB_A_Q2>(), RvUb<float, UB_A_Q3>(), uNb, 1, 1, 1, 8, 8, 8);
    vadd(RvUb<float, UB_A_S0>(), RvUb<float, UB_A_S0>(), RvUb<float, UB_A_S2>(), uNb, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadd(RvUb<float, UB_A_Q0>(), RvUb<float, UB_A_Q0>(), RvUb<float, UB_A_Q2>(), uNb, 1, 1, 1, 8, 8, 8);
    vcgadd(RvUb<float, UB_A_S1>(), RvUb<float, UB_A_S0>(), uNb, 1, 1, 8);
    pipe_barrier(PIPE_V);

    vcgadd(RvUb<float, UB_SUM>(), RvUb<float, UB_A_S1>(), nGrp, 1, 1, 8);
    vcgadd(RvUb<float, UB_A_Q1>(), RvUb<float, UB_A_Q0>(), uNb, 1, 1, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RvC1L512VecSub8(
    uint32_t dstBase, uint32_t srcBase, uint32_t bmuBase, uint8_t cnt) {
    vsub(RvUbAt<float>(dstBase + 0u), RvUbAt<float>(srcBase + 0u), RvUbAt<float>(bmuBase), cnt, 1, 1, 0, 64, 64, 1);
    vsub(RvUbAt<float>(dstBase + 256u), RvUbAt<float>(srcBase + 256u), RvUbAt<float>(bmuBase), cnt, 1, 1, 0, 64, 64, 1);
    vsub(RvUbAt<float>(dstBase + 512u), RvUbAt<float>(srcBase + 512u), RvUbAt<float>(bmuBase), cnt, 1, 1, 0, 64, 64, 1);
    vsub(RvUbAt<float>(dstBase + 768u), RvUbAt<float>(srcBase + 768u), RvUbAt<float>(bmuBase), cnt, 1, 1, 0, 64, 64, 1);
    vsub(RvUbAt<float>(dstBase + 1024u), RvUbAt<float>(srcBase + 1024u), RvUbAt<float>(bmuBase), cnt, 1, 1, 0, 64, 64, 1);
    vsub(RvUbAt<float>(dstBase + 1280u), RvUbAt<float>(srcBase + 1280u), RvUbAt<float>(bmuBase), cnt, 1, 1, 0, 64, 64, 1);
    vsub(RvUbAt<float>(dstBase + 1536u), RvUbAt<float>(srcBase + 1536u), RvUbAt<float>(bmuBase), cnt, 1, 1, 0, 64, 64, 1);
    vsub(RvUbAt<float>(dstBase + 1792u), RvUbAt<float>(srcBase + 1792u), RvUbAt<float>(bmuBase), cnt, 1, 1, 0, 64, 64, 1);
}

static __aicore__ __attribute__((always_inline)) inline void RvC1L512VecMul8(
    uint32_t dstBase, uint32_t srcBase, uint32_t binvBase, uint8_t cnt) {
    vmul(RvUbAt<float>(dstBase + 0u), RvUbAt<float>(srcBase + 0u), RvUbAt<float>(binvBase), cnt, 1, 1, 0, 64, 64, 1);
    vmul(RvUbAt<float>(dstBase + 256u), RvUbAt<float>(srcBase + 256u), RvUbAt<float>(binvBase), cnt, 1, 1, 0, 64, 64, 1);
    vmul(RvUbAt<float>(dstBase + 512u), RvUbAt<float>(srcBase + 512u), RvUbAt<float>(binvBase), cnt, 1, 1, 0, 64, 64, 1);
    vmul(RvUbAt<float>(dstBase + 768u), RvUbAt<float>(srcBase + 768u), RvUbAt<float>(binvBase), cnt, 1, 1, 0, 64, 64, 1);
    vmul(RvUbAt<float>(dstBase + 1024u), RvUbAt<float>(srcBase + 1024u), RvUbAt<float>(binvBase), cnt, 1, 1, 0, 64, 64, 1);
    vmul(RvUbAt<float>(dstBase + 1280u), RvUbAt<float>(srcBase + 1280u), RvUbAt<float>(binvBase), cnt, 1, 1, 0, 64, 64, 1);
    vmul(RvUbAt<float>(dstBase + 1536u), RvUbAt<float>(srcBase + 1536u), RvUbAt<float>(binvBase), cnt, 1, 1, 0, 64, 64, 1);
    vmul(RvUbAt<float>(dstBase + 1792u), RvUbAt<float>(srcBase + 1792u), RvUbAt<float>(binvBase), cnt, 1, 1, 0, 64, 64, 1);
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvC1L512PrepStats(
    uint32_t muCur, uint32_t sdCur, uint32_t nb, uint8_t nGrp, float eps, float gVal) {
    using namespace c1_l512_ub;
    float invL = 1.0f / 512.0f;
    vcgadd(RvUb<float, UB_SQ>(), RvUb<float, UB_A_Q1>(), nGrp, 1, 1, 8);
    vmuls(RvUbAt<float>(muCur), RvUb<float, UB_SUM>(), invL, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    uint64_t bMask = (1ULL << nb) - 1ULL;
    RvGuardAddrs ga = {UB_SUM, UB_SQ, muCur, UB_VAR, UB_DEN, UB_T0, UB_T1, UB_ONE, UB_ZERO, UB_CHK};
    RvEmitFastStatsGuard<false, false, EVENT_ID2>(ga, bMask, bMask, invL);
    RvResetMask();
    pipe_barrier(PIPE_V);

    vsqrt(RvUbAt<float>(sdCur), RvUb<float, UB_VAR>(), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(RvUb<float, UB_DEN>(), RvUbAt<float>(sdCur), eps, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(RvUb<float, UB_INV>(), RvUb<float, UB_ONE>(), RvUb<float, UB_DEN>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if constexpr (AFF) {
        vmuls(RvUb<float, UB_INV>(), RvUb<float, UB_INV>(), gVal, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        (void)gVal;
    }
    vbrcb(RvUb<uint32_t, UB_BMU>(), RvUbAt<uint32_t>(muCur), 1, 8, nGrp);
    vbrcb(RvUb<uint32_t, UB_BINV>(), RvUb<uint32_t, UB_INV>(), 1, 8, nGrp);
    pipe_barrier(PIPE_V);
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvC1L512FastStore(
    uint32_t xCur, __gm__ float* yGm, __gm__ float* mGm, __gm__ float* sGm,
    uint32_t muCur, uint32_t sdCur, uint32_t bOff, uint32_t nb, uint32_t nbA,
    bool splitEpi, event_t evCur, float bVal) {
    using namespace c1_l512_ub;
    pipe_barrier(PIPE_V);
    RvC1L512VecMul8(xCur, UB_TMP2, UB_BINV, static_cast<uint8_t>(nbA));
    if constexpr (AFF) {
        pipe_barrier(PIPE_V);
        vadds(RvUbAt<float>(xCur), RvUbAt<float>(xCur), bVal, static_cast<uint8_t>(nbA << 3), 1, 1, 8, 8);
    }
    if (splitEpi) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGm + static_cast<uint64_t>(bOff) * L),
                        reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(xCur)),
                        0, 1, static_cast<uint16_t>(nbA << 6), 0, 0);
        uint32_t nbB = nb - nbA;
        uint8_t uNbB = static_cast<uint8_t>(nbB);
        uint32_t xB = xCur + (nbA << 11);
        uint32_t tB = UB_TMP2 + (nbA << 11);
        RvC1L512VecSub8(tB, xB, UB_BMU + (nbA << 5), uNbB);
        pipe_barrier(PIPE_V);
        RvC1L512VecMul8(xB, tB, UB_BINV + (nbA << 5), uNbB);
        if constexpr (AFF) {
            pipe_barrier(PIPE_V);
            vadds(RvUbAt<float>(xB), RvUbAt<float>(xB), bVal, static_cast<uint8_t>(nbB << 3), 1, 1, 8, 8);
        }
        set_flag(PIPE_V, PIPE_MTE3, evCur);
        wait_flag(PIPE_V, PIPE_MTE3, evCur);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGm + static_cast<uint64_t>(bOff + nbA) * L),
                        reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(xB)),
                        0, 1, static_cast<uint16_t>(nbB << 6), 0, 0);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, evCur);
        wait_flag(PIPE_V, PIPE_MTE3, evCur);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGm + static_cast<uint64_t>(bOff) * L),
                        reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(xCur)),
                        0, 1, static_cast<uint16_t>(nb << 6), 0, 0);
    }
    RvStoreF32(mGm + bOff, muCur, nb);
    RvStoreF32(sGm + bOff, sdCur, nb);
}

static __aicore__ __attribute__((always_inline)) inline void RvC1L512PrefetchTile(
    uint32_t tile, uint32_t numTiles, uint32_t bOff, uint32_t nb, uint32_t myB,
    uint32_t btBody, uint32_t slot, event_t evNxt, __gm__ float* xGm) {
    using namespace c1_l512_ub;
    if (tile + 1u < numTiles) {
        if (tile >= 1u) wait_flag(PIPE_MTE3, PIPE_MTE2, evNxt);
        uint32_t nxtOff = bOff + nb;
        uint32_t nxtNb = (myB - nxtOff > btBody) ? btBody : (myB - nxtOff);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(slot ? UB_X0 : UB_X1)),
                        reinterpret_cast<__gm__ void*>(xGm + static_cast<uint64_t>(nxtOff) * L),
                        0, 1, static_cast<uint16_t>(nxtNb << 6), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, evNxt);
    }
}

static __aicore__ __attribute__((always_inline)) inline void RvC1L512ColdStore(
    uint32_t xCur, uint32_t muCur, uint32_t sdCur, uint32_t bOff, uint32_t nb, event_t evCur,
    __gm__ float* yGm, __gm__ float* mGm, __gm__ float* sGm, float eps, float gVal, float bVal, bool aff) {
    using namespace c1_l512_ub;
    pipe_barrier(PIPE_V);
    ColdC1L512Tile(xCur, muCur, sdCur, nb, eps, gVal, bVal, aff);
    set_flag(PIPE_V, PIPE_MTE3, evCur);
    wait_flag(PIPE_V, PIPE_MTE3, evCur);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGm + static_cast<uint64_t>(bOff) * L),
                    reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(xCur)),
                    0, 1, static_cast<uint16_t>(nb << 6), 0, 0);
    RvStoreF32(mGm + bOff, muCur, nb);
    RvStoreF32(sGm + bOff, sdCur, nb);
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvC1L512TileStep(
    uint32_t tile, uint32_t numTiles, uint32_t bOff, uint32_t nb, uint32_t myB, uint32_t btBody,
    __gm__ float* xGm, __gm__ float* yGm, __gm__ float* mGm, __gm__ float* sGm,
    float eps, float gVal, float bVal) {
    using namespace c1_l512_ub;
    uint32_t slot = tile & 1u;
    uint8_t nGrp = static_cast<uint8_t>((nb + 7u) >> 3);
    uint32_t xCur = slot ? UB_X1 : UB_X0;
    uint32_t muCur = slot ? UB_MU1 : UB_MU0;
    uint32_t sdCur = slot ? UB_SD1 : UB_SD0;
    event_t evCur = slot ? EVENT_ID1 : EVENT_ID0;

    RvC1L512PrefetchTile(tile, numTiles, bOff, nb, myB, btBody, slot, slot ? EVENT_ID0 : EVENT_ID1, xGm);
    wait_flag(PIPE_MTE2, PIPE_V, evCur);
    RvC1L512AccumMoments(xCur, static_cast<uint8_t>(nb), nGrp);
    if (tile >= 2u) wait_flag(PIPE_MTE3, PIPE_V, slot ? EVENT_ID3 : EVENT_ID2);
    RvC1L512PrepStats<AFF>(muCur, sdCur, nb, nGrp, eps, gVal);

    bool splitEpi = (tile + 1u == numTiles) && (nb >= 10u);
    uint32_t nbA = splitEpi ? (nb - 6u) : nb;
    RvC1L512VecSub8(UB_TMP2, xCur, UB_BMU, static_cast<uint8_t>(nbA));
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    if (__builtin_expect(RvReadFastGuard<true>(UB_CHK, eps), 1)) {
        RvC1L512FastStore<AFF>(xCur, yGm, mGm, sGm, muCur, sdCur, bOff, nb, nbA, splitEpi, evCur, bVal);
    } else {
        RvC1L512ColdStore(xCur, muCur, sdCur, bOff, nb, evCur, yGm, mGm, sGm, eps, gVal, bVal, AFF);
    }
    if (tile + 2u < numTiles) {
        set_flag(PIPE_MTE3, PIPE_MTE2, evCur);
        set_flag(PIPE_MTE3, PIPE_V, slot ? EVENT_ID3 : EVENT_ID2);
    }
}

template <bool AFF, bool NC>
__aicore__ inline void RunC1L512Raw(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                    GM_ADDR mean, GM_ADDR sdout, uint64_t partInfo, float eps,
                                    uint32_t cacheMode) {
    using namespace c1_l512_ub;
    RvResetMask();
    if constexpr (NC) {
        x = RvAlterReadNC(x, cacheMode);
        y = RvAlterWriteNC(y, cacheMode);
    } else {
        (void)cacheMode;
    }
    uint32_t blkIdx = static_cast<uint32_t>(get_block_idx());
    uint32_t bPer = static_cast<uint32_t>(partInfo & 0xFFFFFFFFu);
    uint32_t bRem = static_cast<uint32_t>(partInfo >> 32);
    uint32_t bStart = blkIdx * bPer + (blkIdx < bRem ? blkIdx : bRem);
    uint32_t myB = bPer + (blkIdx < bRem ? 1u : 0u);
    if (myB == 0u) return;

    uint32_t t0 = myB, btBody = 22u, numTiles = 1u;
    RvC1L512PlanTiles(myB, t0, btBody, numTiles);
    __gm__ float* xGm = reinterpret_cast<__gm__ float*>(x) + static_cast<uint64_t>(bStart) * L;
    __gm__ float* yGm = reinterpret_cast<__gm__ float*>(y) + static_cast<uint64_t>(bStart) * L;
    __gm__ float* mGm = reinterpret_cast<__gm__ float*>(mean) + static_cast<uint64_t>(bStart);
    __gm__ float* sGm = reinterpret_cast<__gm__ float*>(sdout) + static_cast<uint64_t>(bStart);
    float gVal = 1.0f, bVal = 0.0f;
    if constexpr (AFF) RvLoadScalarGB(UB_CHK, gamma, beta, gVal, bVal);
    else { (void)gamma; (void)beta; }

    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(UB_X0)),
                    reinterpret_cast<__gm__ void*>(xGm), 0, 1, static_cast<uint16_t>(t0 << 6), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vector_dup(RvUb<float, UB_ONE>(), 1.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<float, UB_ZERO>(), 0.0f, 1, 1, 1, 8, 8);

    uint32_t bOff = 0u;
    for (uint32_t tile = 0u; tile < numTiles; ++tile) {
        uint32_t nb = (tile == 0u) ? t0 : ((myB - bOff > btBody) ? btBody : (myB - bOff));
        RvC1L512TileStep<AFF>(tile, numTiles, bOff, nb, myB, btBody, xGm, yGm, mGm, sGm, eps, gVal, bVal);
        bOff += nb;
    }
}

}  // namespace revin_v9
