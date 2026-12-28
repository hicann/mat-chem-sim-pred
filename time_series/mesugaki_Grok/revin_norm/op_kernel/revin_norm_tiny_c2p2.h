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

namespace tiny_c2p2_ub {
constexpr uint32_t UB_X = 0x0000u;
constexpr uint32_t UB_Y = 0x1100u;
constexpr uint32_t UB_Q = 0x2200u;
constexpr uint32_t UB_S0 = 0x3300u;
constexpr uint32_t UB_Q0 = 0x3C00u;
constexpr uint32_t UB_S1 = 0x4500u;
constexpr uint32_t UB_Q1 = 0x4A00u;
constexpr uint32_t UB_SUM = 0x4F00u;
constexpr uint32_t UB_SQ = 0x5000u;
constexpr uint32_t UB_MU = 0x5100u;
constexpr uint32_t UB_VAR = 0x5200u;
constexpr uint32_t UB_SD = 0x5300u;
constexpr uint32_t UB_INV = 0x5400u;
constexpr uint32_t UB_DEN = 0x5500u;
constexpr uint32_t UB_T0 = 0x5600u;
constexpr uint32_t UB_T1 = 0x5700u;
constexpr uint32_t UB_ONE = 0x5800u;
constexpr uint32_t UB_ZERO = 0x5900u;
constexpr uint32_t UB_MUPK = 0x5A00u;
constexpr uint32_t UB_SDPK = 0x5B00u;
constexpr uint32_t UB_G4 = 0x5C00u;
constexpr uint32_t UB_G2 = 0x5D00u;
constexpr uint32_t UB_GPK = 0x5E00u;
constexpr uint32_t UB_CHK = 0x5F00u;
constexpr uint32_t UB_G8 = 0x6000u;
constexpr uint32_t UB_B8 = 0x6100u;
}  // namespace tiny_c2p2_ub

static __aicore__ __attribute__((always_inline)) inline void RvColdC2Pow2LStats1Chan(
    __ubuf__ float* xp, uint32_t bBase, uint32_t c, uint32_t L,
    __ubuf__ float* mp, __ubuf__ float* vp, uint32_t idx) {
    float sum = 0.0f;
    uint32_t cnt = 0u;
    for (uint32_t t = 0u; t < L; ++t) {
        float v = xp[bBase + (t << 1) + c];
        if (v == v) {
            sum += v;
            ++cnt;
        }
    }
    if (cnt == 0u) {
        float nanV = xp[bBase + c];
        mp[idx] = nanV;
        vp[idx] = nanV;
        return;
    }
    float invC = 1.0f / static_cast<float>(static_cast<int32_t>(cnt));
    float mu = sum * invC;
    float ss = 0.0f;
    for (uint32_t t = 0u; t < L; ++t) {
        float v = xp[bBase + (t << 1) + c];
        if (v == v) {
            float d = v - mu;
            ss += d * d;
        }
    }
    mp[idx] = mu;
    vp[idx] = ss * invC;
}

static __aicore__ __attribute__((always_inline)) inline void RvColdC2Pow2LNorm1Chan(
    __ubuf__ float* xp, __ubuf__ float* yp, uint32_t bBase, uint32_t c, uint32_t L,
    float mu, float sd, float eps, float gVal, float bVal, bool aff) {
    if (!(mu == mu)) {
        for (uint32_t t = 0u; t < L; ++t) {
            yp[bBase + (t << 1) + c] = mu;
        }
        return;
    }
    if (sd == 0.0f) {
        float y0 = aff ? bVal : 0.0f;
        for (uint32_t t = 0u; t < L; ++t) {
            float v = xp[bBase + (t << 1) + c];
            yp[bBase + (t << 1) + c] = (v == v) ? y0 : v;
        }
        return;
    }
    float inv = (aff ? gVal : 1.0f) / (sd + eps);
    float bt = aff ? bVal : 0.0f;
    for (uint32_t t = 0u; t < L; ++t) {
        float v = xp[bBase + (t << 1) + c];
        float r = (v - mu) * inv;
        yp[bBase + (t << 1) + c] = aff ? (r + bt) : r;
    }
}

static __attribute__((noinline))
__aicore__ void ColdTinyC2Pow2LScalar(uint32_t B, uint32_t L, float eps, bool aff) {
#ifndef __DAV_C220_CUBE__
    using namespace tiny_c2p2_ub;
    uint32_t lc = L << 1;
    uint32_t bc = B << 1;
    __ubuf__ float* xp = RvUb<float, UB_X>();
    __ubuf__ float* yp = RvUb<float, UB_Y>();
    __ubuf__ float* mp = RvUb<float, UB_MUPK>();
    __ubuf__ float* vp = RvUb<float, UB_VAR>();
    __ubuf__ float* sp = RvUb<float, UB_SDPK>();
    __ubuf__ float* gp = RvUb<float, UB_G8>();
    __ubuf__ float* bp = RvUb<float, UB_B8>();
    for (uint32_t bi = 0u; bi < B; ++bi) {
        uint32_t bBase = bi * lc;
        RvColdC2Pow2LStats1Chan(xp, bBase, 0u, L, mp, vp, bi << 1);
        RvColdC2Pow2LStats1Chan(xp, bBase, 1u, L, mp, vp, (bi << 1) + 1u);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    set_vector_mask(0ULL, (1ULL << bc) - 1ULL);
    vsqrt(RvUb<float, UB_SDPK>(), RvUb<float, UB_VAR>(), 1, 1, 1, 8, 8);
    RvResetMask();
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    for (uint32_t bi = 0u; bi < B; ++bi) {
        uint32_t bBase = bi * lc;
        uint32_t i0 = bi << 1;
        uint32_t i1 = i0 + 1u;
        RvColdC2Pow2LNorm1Chan(xp, yp, bBase, 0u, L, mp[i0], sp[i0], eps, gp[0], bp[0], aff);
        RvColdC2Pow2LNorm1Chan(xp, yp, bBase, 1u, L, mp[i1], sp[i1], eps, gp[1], bp[1], aff);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
#else
    (void)B; (void)L; (void)eps; (void)aff;
#endif
}

static __aicore__ __attribute__((always_inline)) inline float RvTinyC2P2InvL(uint32_t L) {
    if (L == 8u) {
        return 1.0f / 8.0f;
    }
    if (L == 16u) {
        return 1.0f / 16.0f;
    }
    if (L == 32u) {
        return 1.0f / 32.0f;
    }
    return 1.0f / 64.0f;
}

static __aicore__ __attribute__((always_inline)) inline void RvTinyC2P2InitGather(uint32_t B) {
    using namespace tiny_c2p2_ub;
    __ubuf__ uint64_t* p4 = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uint64_t>(UB_G4));
    __ubuf__ uint64_t* p2 = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uint64_t>(UB_G2));
    __ubuf__ uint64_t* ppk = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uint64_t>(UB_GPK));
    for (uint32_t b = 0u; b < B; ++b) {
        uint64_t base = static_cast<uint64_t>(b) << 5;
        p4[b * 4u + 0u] = ((base + 20ULL) << 32) | (base + 16ULL);
        p4[b * 4u + 1u] = ((base + 28ULL) << 32) | (base + 24ULL);
        p4[b * 4u + 2u] = ((base + 4ULL) << 32) | (base + 0ULL);
        p4[b * 4u + 3u] = ((base + 12ULL) << 32) | (base + 8ULL);
        p2[b * 4u + 0u] = ((base + 12ULL) << 32) | (base + 8ULL);
        p2[b * 4u + 1u] = ((base + 4ULL) << 32) | (base + 0ULL);
        p2[b * 4u + 2u] = ((base + 12ULL) << 32) | (base + 8ULL);
        p2[b * 4u + 3u] = ((base + 4ULL) << 32) | (base + 0ULL);
        ppk[b] = ((base + 4ULL) << 32) | (base + 0ULL);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
}

static __aicore__ __attribute__((always_inline)) inline void RvTinyC2P2TreeFold(uint32_t L, uint8_t uB) {
    using namespace tiny_c2p2_ub;
    uint32_t srcS = UB_X;
    uint32_t srcQ = UB_Q;
    if (L == 64u) {
        vadd(RvUb<float, UB_S0>(), RvUb<float, UB_X>(), RvUb<float, UB_X + 256u>(), uB, 1, 1, 1, 8, 16, 16);
        vadd(RvUb<float, UB_Q0>(), RvUb<float, UB_Q>(), RvUb<float, UB_Q + 256u>(), uB, 1, 1, 1, 8, 16, 16);
        pipe_barrier(PIPE_V);
        srcS = UB_S0;
        srcQ = UB_Q0;
    }
    if (L >= 32u) {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadd(RvUb<float, UB_S1>(), RvUbAt<float>(srcS), RvUbAt<float>(srcS + 128u), uB, 1, 1, 1, 4, 8, 8);
        vadd(RvUb<float, UB_Q1>(), RvUbAt<float>(srcQ), RvUbAt<float>(srcQ + 128u), uB, 1, 1, 1, 4, 8, 8);
        pipe_barrier(PIPE_V);
        srcS = UB_S1;
        srcQ = UB_Q1;
    }
    if (L >= 16u) {
        set_vector_mask(0ULL, 0xFFFFULL);
        vadd(RvUb<float, UB_S0>(), RvUbAt<float>(srcS), RvUbAt<float>(srcS + 64u), uB, 1, 1, 1, 2, 4, 4);
        vadd(RvUb<float, UB_Q0>(), RvUbAt<float>(srcQ), RvUbAt<float>(srcQ + 64u), uB, 1, 1, 1, 2, 4, 4);
        pipe_barrier(PIPE_V);
        srcS = UB_S0;
        srcQ = UB_Q0;
    }
    set_vector_mask(0ULL, 0xFFULL);
    vadd(RvUb<float, UB_SUM>(), RvUbAt<float>(srcS), RvUbAt<float>(srcS + 32u), uB, 1, 1, 1, 1, 2, 2);
    vadd(RvUb<float, UB_SQ>(), RvUbAt<float>(srcQ), RvUbAt<float>(srcQ + 32u), uB, 1, 1, 1, 1, 2, 2);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RvTinyC2P2GatherAndStats(
    uint32_t B, uint32_t bc, uint64_t validMask, float invL, float eps) {
    using namespace tiny_c2p2_ub;
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    set_vector_mask(0ULL, validMask);
    RvGatherN(UB_T0, UB_G4, UB_SUM, B << 3);
    RvGatherN(UB_T1, UB_G4, UB_SQ, B << 3);
    pipe_barrier(PIPE_V);
    vadd(RvUb<float, UB_SUM>(), RvUb<float, UB_SUM>(), RvUb<float, UB_T0>(), 1, 1, 1, 1, 8, 8, 8);
    vadd(RvUb<float, UB_SQ>(), RvUb<float, UB_SQ>(), RvUb<float, UB_T1>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    RvGatherN(UB_T0, UB_G2, UB_SUM, B << 3);
    RvGatherN(UB_T1, UB_G2, UB_SQ, B << 3);
    pipe_barrier(PIPE_V);
    vadd(RvUb<float, UB_SUM>(), RvUb<float, UB_SUM>(), RvUb<float, UB_T0>(), 1, 1, 1, 1, 8, 8, 8);
    vadd(RvUb<float, UB_SQ>(), RvUb<float, UB_SQ>(), RvUb<float, UB_T1>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    RvGuardAddrs ga = {UB_SUM, UB_SQ, UB_MU, UB_VAR, UB_DEN, UB_T0, UB_T1, UB_ONE, UB_ZERO, UB_CHK};
    RvEmitFastStatsGuard<false, true, EVENT_ID1>(ga, validMask, validMask, invL);
    pipe_barrier(PIPE_V);
    vsqrt(RvUb<float, UB_SD>(), RvUb<float, UB_VAR>(), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(RvUb<float, UB_DEN>(), RvUb<float, UB_SD>(), eps, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(RvUb<float, UB_INV>(), RvUb<float, UB_ONE>(), RvUb<float, UB_DEN>(), 1, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, (1ULL << bc) - 1ULL);
    RvGatherN(UB_MUPK, UB_GPK, UB_MU, bc);
    RvGatherN(UB_SDPK, UB_GPK, UB_SD, bc);
    RvResetMask();
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RvTinyC2P2ApplySubY(uint32_t L, uint8_t uB) {
    using namespace tiny_c2p2_ub;
    if (L == 8u) {
        set_vector_mask(0ULL, 0xFFFFULL);
        vsub(RvUb<float, UB_Y>(), RvUb<float, UB_X>(), RvUb<float, UB_MU>(), uB, 1, 1, 0, 2, 2, 1);
        RvResetMask();
    } else if (L == 16u) {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vsub(RvUb<float, UB_Y>(), RvUb<float, UB_X>(), RvUb<float, UB_MU>(), uB, 1, 1, 0, 4, 4, 1);
        RvResetMask();
    } else if (L == 32u) {
        vsub(RvUb<float, UB_Y>(), RvUb<float, UB_X>(), RvUb<float, UB_MU>(), uB, 1, 1, 0, 8, 8, 1);
    } else {
        vsub(RvUb<float, UB_Y>(), RvUb<float, UB_X>(), RvUb<float, UB_MU>(), uB, 1, 1, 0, 16, 16, 1);
        vsub(RvUb<float, UB_Y + 256u>(), RvUb<float, UB_X + 256u>(), RvUb<float, UB_MU>(), uB, 1, 1, 0, 16, 16, 1);
    }
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvTinyC2P2FastFinish(
    GM_ADDR y, GM_ADDR mean, GM_ADDR sdout, uint32_t L, uint8_t uB, uint8_t totReps, uint32_t bc, uint32_t total) {
    using namespace tiny_c2p2_ub;
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    if constexpr (AFF) {
        wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
        vmul(RvUb<float, UB_INV>(), RvUb<float, UB_INV>(), RvUb<float, UB_G8>(), 1, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
    } else {
        pipe_barrier(PIPE_V);
    }
    if (L == 8u) {
        set_vector_mask(0ULL, 0xFFFFULL);
        vmul(RvUb<float, UB_Y>(), RvUb<float, UB_Y>(), RvUb<float, UB_INV>(), uB, 1, 1, 0, 2, 2, 1);
        RvResetMask();
    } else if (L == 16u) {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vmul(RvUb<float, UB_Y>(), RvUb<float, UB_Y>(), RvUb<float, UB_INV>(), uB, 1, 1, 0, 4, 4, 1);
        RvResetMask();
    } else if (L == 32u) {
        vmul(RvUb<float, UB_Y>(), RvUb<float, UB_Y>(), RvUb<float, UB_INV>(), uB, 1, 1, 0, 8, 8, 1);
    } else {
        vmul(RvUb<float, UB_Y>(), RvUb<float, UB_Y>(), RvUb<float, UB_INV>(), uB, 1, 1, 0, 16, 16, 1);
        vmul(RvUb<float, UB_Y + 256u>(), RvUb<float, UB_Y + 256u>(), RvUb<float, UB_INV>(), uB, 1, 1, 0, 16, 16, 1);
    }
    if constexpr (AFF) {
        pipe_barrier(PIPE_V);
        vadd(RvUb<float, UB_Y>(), RvUb<float, UB_Y>(), RvUb<float, UB_B8>(), totReps, 1, 1, 0, 8, 8, 0);
    }
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    RvStoreF32(reinterpret_cast<__gm__ float*>(mean), UB_MUPK, bc);
    RvStoreF32(reinterpret_cast<__gm__ float*>(sdout), UB_SDPK, bc);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    RvStoreF32(reinterpret_cast<__gm__ float*>(y), UB_Y, total);
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvTinyC2P2LoadAndSquare(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, uint32_t B, uint32_t total, uint8_t totReps) {
    using namespace tiny_c2p2_ub;
    RvLoadF32(UB_X, reinterpret_cast<__gm__ float*>(x), total);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if constexpr (AFF) {
        RvLoadF32(UB_G8, reinterpret_cast<__gm__ float*>(gamma), 2u);
        RvLoadF32(UB_B8, reinterpret_cast<__gm__ float*>(beta), 2u);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    } else {
        (void)gamma;
        (void)beta;
    }
    RvTinyC2P2InitGather(B);
    vector_dup(RvUb<float, UB_ONE>(), 1.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<float, UB_ZERO>(), 0.0f, 1, 1, 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vmul(RvUb<float, UB_Q>(), RvUb<float, UB_X>(), RvUb<float, UB_X>(), totReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <bool AFF>
__aicore__ inline void RunTinyC2Pow2LRaw(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                         GM_ADDR mean, GM_ADDR sdout, uint64_t blc, float eps) {
    using namespace tiny_c2p2_ub;
    RvResetMask();
    uint32_t B = static_cast<uint32_t>(blc >> 32);
    uint32_t L = static_cast<uint32_t>((blc >> 16) & 0xFFFFu);
    uint32_t total = B * (L << 1);
    uint32_t bc = B << 1;
    uint8_t uB = static_cast<uint8_t>(B);
    uint8_t totReps = static_cast<uint8_t>((total + 63u) >> 6);
    float invL = RvTinyC2P2InvL(L);
    uint64_t validMask = (B == 8u) ? static_cast<uint64_t>(-1) : ((1ULL << (B << 3)) - 1ULL);

    RvTinyC2P2LoadAndSquare<AFF>(x, gamma, beta, B, total, totReps);
    RvTinyC2P2TreeFold(L, uB);
    RvTinyC2P2GatherAndStats(B, bc, validMask, invL, eps);
    RvTinyC2P2ApplySubY(L, uB);
    if constexpr (AFF) {
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        RvReplicatePow2C8(UB_G8, 2u);
        RvReplicatePow2C8(UB_B8, 2u);
        set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    }

    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    if (__builtin_expect(RvReadFastGuard<true>(UB_CHK, eps), 1)) {
        RvTinyC2P2FastFinish<AFF>(y, mean, sdout, L, uB, totReps, bc, total);
        return;
    }
    if constexpr (AFF) wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    ColdTinyC2Pow2LScalar(B, L, eps, AFF);
    RvStoreF32(reinterpret_cast<__gm__ float*>(mean), UB_MUPK, bc);
    RvStoreF32(reinterpret_cast<__gm__ float*>(sdout), UB_SDPK, bc);
    RvStoreF32(reinterpret_cast<__gm__ float*>(y), UB_Y, total);
}

}  // namespace revin_v9
