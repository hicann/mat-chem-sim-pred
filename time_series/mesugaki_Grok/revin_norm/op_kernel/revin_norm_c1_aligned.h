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

namespace c1_aligned_ub {
constexpr uint32_t UB_X0 = 0x00000u;
constexpr uint32_t UB_X1 = 0x04100u;
constexpr uint32_t UB_TMP = 0x08200u;
constexpr uint32_t UB_CNTL = 0x0C300u;
constexpr uint32_t UB_MK = 0x10400u;
constexpr uint32_t UB_CMP = 0x10600u;
constexpr uint32_t UB_S = 0x10700u;
constexpr uint32_t UB_N = 0x10F00u;
constexpr uint32_t UB_T0 = 0x11700u;
constexpr uint32_t UB_T1 = 0x11800u;
constexpr uint32_t UB_ONE = 0x11900u;
constexpr uint32_t UB_ZERO = 0x11A00u;
constexpr uint32_t UB_MU0 = 0x11B00u;
constexpr uint32_t UB_MU1 = 0x11C00u;
constexpr uint32_t UB_SD0 = 0x11D00u;
constexpr uint32_t UB_SD1 = 0x11E00u;
constexpr uint32_t UB_GB = 0x11F00u;
}  // namespace c1_aligned_ub

static __aicore__ __attribute__((always_inline)) inline void RvColdC1GenNormRow(
    uint32_t xOff, uint8_t reps, uint32_t gCnt, uint32_t muOutOff, uint32_t sdOutOff,
    float sum, float cnt, float eps, float gVal, float bVal, bool aff) {
    using namespace c1_aligned_ub;
    float mu = sum / cnt;
    vadds(RvUb<float, UB_TMP>(), RvUbAt<float>(xOff), -mu, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, UB_CNTL>(), RvUb<float, UB_TMP>(), RvUb<float, UB_ZERO>(), reps, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vcgadd(RvUb<float, UB_S>(), RvUb<float, UB_CNTL>(), reps, 1, 1, 8);
    pipe_barrier(PIPE_V);
    RvReduceC1Single(UB_S, UB_TMP, UB_T0, gCnt);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    mu += RvUb<float, UB_T0>()[0] / cnt;
    RvUbAt<float>(muOutOff)[0] = mu;

    vadds(RvUbAt<float>(xOff), RvUbAt<float>(xOff), -mu, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(RvUb<float, UB_TMP>(), RvUbAt<float>(xOff), RvUbAt<float>(xOff), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, UB_TMP>(), RvUb<float, UB_TMP>(), RvUb<float, UB_ZERO>(), reps, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vcgadd(RvUb<float, UB_S>(), RvUb<float, UB_TMP>(), reps, 1, 1, 8);
    pipe_barrier(PIPE_V);
    RvReduceC1Single(UB_S, UB_TMP, UB_T0, gCnt);
    pipe_barrier(PIPE_V);
    vmuls(RvUb<float, UB_T0>(), RvUb<float, UB_T0>(), 1.0f / cnt, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsqrt(RvUb<float, UB_T1>(), RvUb<float, UB_T0>(), 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);

    float sd = RvUb<float, UB_T1>()[0];
    RvUbAt<float>(sdOutOff)[0] = sd;
    float inv = (sd == 0.0f) ? 0.0f : (1.0f / (sd + eps));
    if (aff) inv *= gVal;
    vmuls(RvUbAt<float>(xOff), RvUbAt<float>(xOff), inv, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (aff) {
        vadds(RvUbAt<float>(xOff), RvUbAt<float>(xOff), bVal, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

static __attribute__((noinline))
__aicore__ void ColdC1GenRow(uint32_t xOff, uint32_t L, uint32_t muOutOff, uint32_t sdOutOff,
                             float eps, float gVal, float bVal, bool aff) {
#ifndef __DAV_C220_CUBE__
    using namespace c1_aligned_ub;
    RvResetMask();
    uint8_t reps = static_cast<uint8_t>(L >> 6);
    vector_dup(RvUb<uint32_t, UB_CMP>(), UB_MK, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_cmpmask(RvUb<uint32_t, UB_CMP>());
    pipe_barrier(PIPE_V);

    uint32_t gCnt = static_cast<uint32_t>(reps) << 3;
    RvZeroPadC1TailGroups(UB_S, UB_N, gCnt);
    vcmpv_eq(RvUb<uint8_t, UB_MK>(), RvUbAt<float>(xOff), RvUbAt<float>(xOff), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, UB_TMP>(), RvUbAt<float>(xOff), RvUb<float, UB_ZERO>(), reps, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
    vsel(RvUb<float, UB_CNTL>(), RvUb<float, UB_ONE>(), RvUb<float, UB_ZERO>(), reps, 1, 1, 1, 8, 0, 0, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vcgadd(RvUb<float, UB_S>(), RvUb<float, UB_TMP>(), reps, 1, 1, 8);
    vcgadd(RvUb<float, UB_N>(), RvUb<float, UB_CNTL>(), reps, 1, 1, 8);
    pipe_barrier(PIPE_V);
    RvReduceC1Pair(UB_S, UB_N, UB_TMP, UB_CNTL, UB_T0, UB_T1, gCnt);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);

    float sum = RvUb<float, UB_T0>()[0];
    float cnt = RvUb<float, UB_T1>()[0];
    if (cnt == 0.0f) {
        RvUbAt<uint32_t>(muOutOff)[0] = 0x7FC00000u;
        RvUbAt<uint32_t>(sdOutOff)[0] = 0x7FC00000u;
    } else {
        RvColdC1GenNormRow(xOff, reps, gCnt, muOutOff, sdOutOff, sum, cnt, eps, gVal, bVal, aff);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
#else
    (void)xOff; (void)L; (void)muOutOff; (void)sdOutOff; (void)eps; (void)gVal; (void)bVal; (void)aff;
#endif
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvC1AlignedFastNorm(
    uint32_t xCur, uint32_t muCur, uint32_t sdCur, uint8_t reps,
    float mu, float sq, float sm, float invL, float eps, float gVal, float bVal) {
    using namespace c1_aligned_ub;
    float var = (sq - sm) * invL;
    if (var < 0.0f) var = 0.0f;
    RvUb<float, UB_T0>()[0] = var;
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    vsqrt(RvUb<float, UB_T1>(), RvUb<float, UB_T0>(), 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    float sd = RvUb<float, UB_T1>()[0];
    RvUbAt<float>(muCur)[0] = mu;
    RvUbAt<float>(sdCur)[0] = sd;
    float inv = (sd == 0.0f) ? 0.0f : (1.0f / (sd + eps));
    if constexpr (AFF) inv *= gVal;
    vadds(RvUb<float, UB_TMP>(), RvUbAt<float>(xCur), -mu, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(RvUbAt<float>(xCur), RvUb<float, UB_TMP>(), inv, reps, 1, 1, 8, 8);
    if constexpr (AFF) {
        pipe_barrier(PIPE_V);
        vadds(RvUbAt<float>(xCur), RvUbAt<float>(xCur), bVal, reps, 1, 1, 8, 8);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
}

static __aicore__ __attribute__((always_inline)) inline void RvC1AlignedPrefetch(
    uint32_t i, uint32_t myB, uint32_t L, uint32_t slot, event_t evNxt, __gm__ float* xGm) {
    using namespace c1_aligned_ub;
    if (i + 1u < myB) {
        if (i >= 1u) wait_flag(PIPE_MTE3, PIPE_MTE2, evNxt);
        RvLoadF32Fast(slot ? UB_X0 : UB_X1, xGm + static_cast<uint64_t>(i + 1u) * L, L);
        set_flag(PIPE_MTE2, PIPE_V, evNxt);
    }
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvC1AlignedRowStep(
    uint32_t i, uint32_t myB, uint32_t L, uint8_t reps, uint32_t gCnt, float invL, float eps,
    float gVal, float bVal, __gm__ float* xGm, __gm__ float* yGm, __gm__ float* mGm, __gm__ float* sGm) {
    using namespace c1_aligned_ub;
    uint32_t slot = i & 1u;
    uint32_t xCur = slot ? UB_X1 : UB_X0;
    uint32_t muCur = slot ? UB_MU1 : UB_MU0;
    uint32_t sdCur = slot ? UB_SD1 : UB_SD0;
    event_t evCur = slot ? EVENT_ID1 : EVENT_ID0;
    RvC1AlignedPrefetch(i, myB, L, slot, slot ? EVENT_ID0 : EVENT_ID1, xGm);
    wait_flag(PIPE_MTE2, PIPE_V, evCur);
    vmul(RvUb<float, UB_TMP>(), RvUbAt<float>(xCur), RvUbAt<float>(xCur), reps, 1, 1, 1, 8, 8, 8);
    vcgadd(RvUb<float, UB_S>(), RvUbAt<float>(xCur), reps, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcgadd(RvUb<float, UB_N>(), RvUb<float, UB_TMP>(), reps, 1, 1, 8);
    pipe_barrier(PIPE_V);
    RvReduceC1Pair(UB_S, UB_N, UB_TMP, UB_TMP + 2048u, UB_T0, UB_T1, gCnt);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);

    float sum = RvUb<float, UB_T0>()[0], sq = RvUb<float, UB_T1>()[0];
    float mu = sum * invL, sm = sum * mu;
    bool fastOk = RvCheckScalarC1FastOk(RvUb<uint32_t, UB_T0>()[0], RvUb<uint32_t, UB_T1>()[0], sq, sm, eps);
    if (i >= 2u) wait_flag(PIPE_MTE3, PIPE_S, slot ? EVENT_ID3 : EVENT_ID2);
    if (__builtin_expect(fastOk, 1)) {
        RvC1AlignedFastNorm<AFF>(xCur, muCur, sdCur, reps, mu, sq, sm, invL, eps, gVal, bVal);
    } else {
        ColdC1GenRow(xCur, L, muCur, sdCur, eps, gVal, bVal, AFF);
    }
    set_flag(PIPE_V, PIPE_MTE3, evCur);
    wait_flag(PIPE_V, PIPE_MTE3, evCur);
    RvStoreF32Fast(yGm + static_cast<uint64_t>(i) * L, xCur, L);
    RvStoreF32(mGm + i, muCur, 1u);
    RvStoreF32(sGm + i, sdCur, 1u);
    if (i + 2u < myB) {
        set_flag(PIPE_MTE3, PIPE_MTE2, evCur);
        set_flag(PIPE_MTE3, PIPE_S, slot ? EVENT_ID3 : EVENT_ID2);
    }
}

template <bool AFF>
__aicore__ inline void RunC1AlignedRaw(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                       GM_ADDR mean, GM_ADDR sdout, uint64_t blc, float eps,
                                       uint32_t cacheMode) {
    using namespace c1_aligned_ub;
    RvResetMask();
    x = RvAlterReadNC(x, cacheMode);
    y = RvAlterWriteNC(y, cacheMode);

    uint32_t B = static_cast<uint32_t>(blc >> 32);
    uint32_t L = static_cast<uint32_t>((blc >> 16) & 0xFFFFu);
    uint32_t bStart = 0u, myB = 0u;
    if (!RvSplitBatchRange(B, bStart, myB)) {
        return;
    }

    uint8_t reps = static_cast<uint8_t>(L >> 6);
    float invL = 1.0f / static_cast<float>(static_cast<int32_t>(L));
    vector_dup(RvUb<float, UB_ONE>(), 1.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<float, UB_ZERO>(), 0.0f, 1, 1, 1, 8, 8);

    float gVal = 1.0f, bVal = 0.0f;
    if constexpr (AFF) {
        RvLoadScalarGB(UB_GB, gamma, beta, gVal, bVal);
    } else {
        (void)gamma;
        (void)beta;
    }

    __gm__ float* xGm = reinterpret_cast<__gm__ float*>(x) + static_cast<uint64_t>(bStart) * L;
    __gm__ float* yGm = reinterpret_cast<__gm__ float*>(y) + static_cast<uint64_t>(bStart) * L;
    __gm__ float* mGm = reinterpret_cast<__gm__ float*>(mean) + static_cast<uint64_t>(bStart);
    __gm__ float* sGm = reinterpret_cast<__gm__ float*>(sdout) + static_cast<uint64_t>(bStart);

    RvLoadF32Fast(UB_X0, xGm, L);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    uint32_t gCnt = static_cast<uint32_t>(reps) << 3;
    RvZeroPadC1TailGroups(UB_S, UB_N, gCnt);
    for (uint32_t i = 0u; i < myB; ++i) {
        RvC1AlignedRowStep<AFF>(i, myB, L, reps, gCnt, invL, eps, gVal, bVal, xGm, yGm, mGm, sGm);
    }
}

}  // namespace revin_v9
