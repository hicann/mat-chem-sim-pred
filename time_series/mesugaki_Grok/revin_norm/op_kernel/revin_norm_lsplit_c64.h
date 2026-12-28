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

#include "revin_norm_lsplit_c64_cold.h"

namespace revin_v9 {

static __aicore__ __attribute__((always_inline)) inline float RvPow2Recip(float fL) {
    union { float f; uint32_t u; } fLU;
    fLU.f = fL;
    fLU.u = 0x7F000000u - fLU.u;
    return fLU.f;
}

static __aicore__ __attribute__((always_inline)) inline void RvLSplitInitConst(float fL, float fLk) {
    using namespace lsplit_c64_ub;
    vector_dup(RvUb<float, UB_ONE>(), 1.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<float, UB_ZERO>(), 0.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<float, UB_FL>(), fL, 1, 1, 1, 8, 8);
    vector_dup(RvUb<float, UB_LN>(), fLk, 1, 1, 1, 8, 8);
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvLSplitLoadAff(GM_ADDR gamma, GM_ADDR beta) {
    using namespace lsplit_c64_ub;
    if constexpr (AFF) {
        RvLoadF32Fast(UB_GRAW, reinterpret_cast<__gm__ float*>(gamma), C);
        RvLoadF32Fast(UB_BRAW, reinterpret_cast<__gm__ float*>(beta), C);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    } else {
        (void)gamma;
        (void)beta;
    }
}

static __aicore__ __attribute__((always_inline)) inline void RvLSplitFold64Tree(
    uint32_t smCur, uint32_t smNxt, uint32_t sqCur, uint32_t sqNxt) {
    using namespace lsplit_c64_ub;
    vadd(RvUbAt<float>(smNxt), RvUbAt<float>(smCur), RvUbAt<float>(smCur + 256u), 32, 1, 1, 1, 8, 16, 16);
    vadd(RvUbAt<float>(sqNxt), RvUbAt<float>(sqCur), RvUbAt<float>(sqCur + 256u), 32, 1, 1, 1, 8, 16, 16);
    pipe_barrier(PIPE_V);
    vadd(RvUbAt<float>(smCur), RvUbAt<float>(smNxt), RvUbAt<float>(smNxt + 256u), 16, 1, 1, 1, 8, 16, 16);
    vadd(RvUbAt<float>(sqCur), RvUbAt<float>(sqNxt), RvUbAt<float>(sqNxt + 256u), 16, 1, 1, 1, 8, 16, 16);
    pipe_barrier(PIPE_V);
    vadd(RvUbAt<float>(smNxt), RvUbAt<float>(smCur), RvUbAt<float>(smCur + 256u), 8, 1, 1, 1, 8, 16, 16);
    vadd(RvUbAt<float>(sqNxt), RvUbAt<float>(sqCur), RvUbAt<float>(sqCur + 256u), 8, 1, 1, 1, 8, 16, 16);
    pipe_barrier(PIPE_V);
    vadd(RvUbAt<float>(smCur), RvUbAt<float>(smNxt), RvUbAt<float>(smNxt + 256u), 4, 1, 1, 1, 8, 16, 16);
    vadd(RvUbAt<float>(sqCur), RvUbAt<float>(sqNxt), RvUbAt<float>(sqNxt + 256u), 4, 1, 1, 1, 8, 16, 16);
    pipe_barrier(PIPE_V);
    vadd(RvUbAt<float>(smNxt), RvUbAt<float>(smCur), RvUbAt<float>(smCur + 256u), 2, 1, 1, 1, 8, 16, 16);
    vadd(RvUbAt<float>(sqNxt), RvUbAt<float>(sqCur), RvUbAt<float>(sqCur + 256u), 2, 1, 1, 1, 8, 16, 16);
    pipe_barrier(PIPE_V);
    vadd(RvUb<float, UB_LSUM>(), RvUbAt<float>(smNxt), RvUbAt<float>(smNxt + 256u), 1, 1, 1, 1, 8, 16, 16);
    vadd(RvUb<float, UB_LM2>(), RvUbAt<float>(sqNxt), RvUbAt<float>(sqNxt + 256u), 1, 1, 1, 1, 8, 16, 16);
}

static __aicore__ __attribute__((always_inline)) inline void RvLSplitPhase1TailLoop(
    uint32_t nCh, uint32_t myL, uint32_t& smCur, uint32_t& smNxt) {
    using namespace lsplit_c64_ub;
    for (uint32_t ci = 2u; ci < nCh; ++ci) {
        uint32_t ro = ci << 6;
        uint32_t cl = (myL - ro > 64u) ? 64u : (myL - ro);
        uint32_t off = UB_X + (ro << 8);
        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(ci + 1u));
        if (__builtin_expect(cl == 64u, 1)) {
            vadd(RvUbAt<float>(smNxt), RvUbAt<float>(smCur), RvUbAt<float>(off), 64, 1, 1, 1, 8, 8, 8);
            vmla(RvUb<float, UB_SQ0>(), RvUbAt<float>(off), RvUbAt<float>(off), 64, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            uint32_t ts = smCur; smCur = smNxt; smNxt = ts;
        } else {
            uint8_t uCl = static_cast<uint8_t>(cl);
            vadd(RvUbAt<float>(smCur), RvUbAt<float>(smCur), RvUbAt<float>(off), uCl, 1, 1, 1, 8, 8, 8);
            vmla(RvUb<float, UB_SQ0>(), RvUbAt<float>(off), RvUbAt<float>(off), uCl, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvLSplitPhase1Large(
    __gm__ float* xGm, uint64_t myGmOff, uint32_t myL, GM_ADDR gamma, GM_ADDR beta, float fL, float fLk) {
    using namespace lsplit_c64_ub;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(UB_X)),
                    reinterpret_cast<__gm__ void*>(xGm + myGmOff), 0, 1, 256u, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(UB_X + 8192u)),
                    reinterpret_cast<__gm__ void*>(xGm + myGmOff + 32u * C), 0, 1, 256u, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    uint32_t nCh = (myL + 63u) >> 6;
    for (uint32_t ci = 1u; ci < nCh; ++ci) {
        uint32_t ro = ci << 6;
        uint32_t cl = (myL - ro > 64u) ? 64u : (myL - ro);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(UB_X + (ro << 8))),
                        reinterpret_cast<__gm__ void*>(xGm + myGmOff + ro * C), 0, 1,
                        static_cast<uint16_t>(cl << 3), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(ci + 1u));
    }
    RvLSplitInitConst(fL, fLk);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RvLSplitLoadAff<AFF>(gamma, beta);
    vmul(RvUb<float, UB_SQ0>(), RvUb<float, UB_X>(), RvUb<float, UB_X>(), 32, 1, 1, 1, 8, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vmul(RvUb<float, UB_SQ0 + 8192u>(), RvUb<float, UB_X + 8192u>(), RvUb<float, UB_X + 8192u>(), 32, 1, 1, 1, 8, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    pipe_barrier(PIPE_V);
    vadd(RvUb<float, UB_SM0>(), RvUb<float, UB_X>(), RvUb<float, UB_X + 16384u>(), 64, 1, 1, 1, 8, 8, 8);
    vmla(RvUb<float, UB_SQ0>(), RvUb<float, UB_X + 16384u>(), RvUb<float, UB_X + 16384u>(), 64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    uint32_t smCur = UB_SM0, smNxt = UB_SM1;
    RvLSplitPhase1TailLoop(nCh, myL, smCur, smNxt);
    RvLSplitFold64Tree(smCur, smNxt, UB_SQ0, UB_SQ1);
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvLSplitPhase1Small(
    __gm__ float* xGm, uint64_t myGmOff, uint32_t myL, GM_ADDR gamma, GM_ADDR beta, float fL, float fLk) {
    using namespace lsplit_c64_ub;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(UB_X)),
                    reinterpret_cast<__gm__ void*>(xGm + myGmOff), 0, 1, static_cast<uint16_t>(myL << 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RvLSplitInitConst(fL, fLk);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RvLSplitLoadAff<AFF>(gamma, beta);
    uint8_t uL = static_cast<uint8_t>(myL);
    vadds(RvUb<float, UB_SM0>(), RvUb<float, UB_X>(), 0.0f, uL, 1, 1, 8, 8);
    vmul(RvUb<float, UB_SQ0>(), RvUb<float, UB_X>(), RvUb<float, UB_X>(), uL, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    uint32_t sOut = 0u, qOut = 0u;
    RvFold64PairEOPtr(sOut, qOut, UB_SM0, UB_SQ0, UB_TQ, UB_SQ1, myL);
    vadds(RvUb<float, UB_LSUM>(), RvUbAt<float>(sOut), 0.0f, 1, 1, 1, 8, 8);
    vadds(RvUb<float, UB_LM2>(), RvUbAt<float>(qOut), 0.0f, 1, 1, 1, 8, 8);
}

static __aicore__ __attribute__((always_inline)) inline bool RvLSplitCheckPhase1Guard(float fLk) {
    using namespace lsplit_c64_ub;
    pipe_barrier(PIPE_V);
    vmul(RvUb<float, UB_T0>(), RvUb<float, UB_LSUM>(), RvUb<float, UB_LSUM>(), 1, 1, 1, 1, 8, 8, 8);
    vmuls(RvUb<float, UB_T1>(), RvUb<float, UB_LM2>(), 0.98f * fLk, 1, 1, 1, 8, 8);
    vcadd(RvUb<float, UB_CHK>(), RvUb<float, UB_LM2>(), 1, 1, 1, 8, 0);
    vcadd(RvUb<float, UB_CHK + 96u>(), RvUb<float, UB_LSUM>(), 1, 1, 1, 8, 0);
    vcmp_eq(RvUb<float, UB_LM2>(), RvUb<float, UB_ZERO>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(RvUb<float, UB_T1>(), RvUb<float, UB_T0>(), RvUb<float, UB_T1>(), 1, 1, 1, 1, 8, 8, 8);
    vcadd(RvUb<float, UB_CHK + 128u>(), RvUb<float, UB_T0>(), 1, 1, 1, 8, 0);
    vsel(RvUb<float, UB_DEN>(), RvUb<float, UB_ONE>(), RvUb<float, UB_LM2>(), 1, 1, 1, 1, 8, 8, 8, REVIN_VSEL_SPR);
    pipe_barrier(PIPE_V);
    vcmax(RvUb<float, UB_CHK + 32u>(), RvUb<float, UB_T1>(), 1, 1, 1, 8, Order_t::ONLY_VALUE);
    vcmin(RvUb<float, UB_CHK + 64u>(), RvUb<float, UB_DEN>(), 1, 1, 1, 8, Order_t::ONLY_VALUE);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);

    uint32_t chkSq2B = RvUb<uint32_t, UB_CHK + 128u>()[0];
    return RvReadFastGuard<false>(UB_CHK, 0.0f) && ((chkSq2B & 0x7FFFFFFFu) < 0x7F800000u);
}

static __aicore__ __attribute__((always_inline)) inline void RvLSplitPhase3TreeMerge(
    uint32_t K, uint32_t& cA, uint32_t& cB, uint32_t& cC) {
    using namespace lsplit_c64_ub;
    uint32_t kA = UB_FA + 18432u, kB = UB_FA + 24576u, kC = UB_FA + 30720u;
    uint32_t kD = UB_FA + 36864u, kE = UB_FA + 43008u, kF = UB_FA + 49152u;
    uint32_t p0 = K >> 1;
    vadd(RvUbAt<float>(kA), RvUbAt<float>(UB_FA), RvUbAt<float>(UB_FA + 768u), static_cast<uint8_t>(p0), 1, 1, 1, 8, 48, 48);
    vadd(RvUbAt<float>(kB), RvUbAt<float>(UB_FA + 256u), RvUbAt<float>(UB_FA + 1024u), static_cast<uint8_t>(p0), 1, 1, 1, 8, 48, 48);
    vmin(RvUbAt<float>(kC), RvUbAt<float>(UB_FA + 512u), RvUbAt<float>(UB_FA + 1280u), static_cast<uint8_t>(p0), 1, 1, 1, 8, 48, 48);
    uint32_t cur = p0;
    if (K & 1u) {
        uint32_t lastOff = UB_FA + (p0 << 1) * 768u;
        vadds(RvUbAt<float>(kA + (p0 << 8)), RvUbAt<float>(lastOff), 0.0f, 1, 1, 1, 8, 8);
        vadds(RvUbAt<float>(kB + (p0 << 8)), RvUbAt<float>(lastOff + 256u), 0.0f, 1, 1, 1, 8, 8);
        vadds(RvUbAt<float>(kC + (p0 << 8)), RvUbAt<float>(lastOff + 512u), 0.0f, 1, 1, 1, 8, 8);
        cur = p0 + 1u;
    }
    pipe_barrier(PIPE_V);
    cA = kA; cB = kB; cC = kC;
    uint32_t nA = kD, nB = kE, nC = kF;
    while (cur > 1u) {
        uint32_t p = cur >> 1;
        vadd(RvUbAt<float>(nA), RvUbAt<float>(cA), RvUbAt<float>(cA + 256u), static_cast<uint8_t>(p), 1, 1, 1, 8, 16, 16);
        vadd(RvUbAt<float>(nB), RvUbAt<float>(cB), RvUbAt<float>(cB + 256u), static_cast<uint8_t>(p), 1, 1, 1, 8, 16, 16);
        vmin(RvUbAt<float>(nC), RvUbAt<float>(cC), RvUbAt<float>(cC + 256u), static_cast<uint8_t>(p), 1, 1, 1, 8, 16, 16);
        if (cur & 1u) {
            vadds(RvUbAt<float>(nA + (p << 8)), RvUbAt<float>(cA + (p << 9)), 0.0f, 1, 1, 1, 8, 8);
            vadds(RvUbAt<float>(nB + (p << 8)), RvUbAt<float>(cB + (p << 9)), 0.0f, 1, 1, 1, 8, 8);
            vadds(RvUbAt<float>(nC + (p << 8)), RvUbAt<float>(cC + (p << 9)), 0.0f, 1, 1, 1, 8, 8);
            cur = p + 1u;
        } else {
            cur = p;
        }
        pipe_barrier(PIPE_V);
        uint32_t t1 = cA; cA = nA; nA = t1;
        uint32_t t2 = cB; cB = nB; nB = t2;
        uint32_t t3 = cC; cC = nC; nC = t3;
    }
}

static __aicore__ __attribute__((always_inline)) inline void RvLSplitPhase3GlobalStats(
    uint32_t cA, uint32_t cB, uint32_t cC, bool pow2L, float invL, float eps) {
    using namespace lsplit_c64_ub;
    vcmin(RvUb<float, UB_CHK>(), RvUbAt<float>(cC), 1, 1, 1, 8, Order_t::ONLY_VALUE);
    if (pow2L) {
        vmuls(RvUb<float, UB_GMU>(), RvUbAt<float>(cA), invL, 1, 1, 1, 8, 8);
    } else {
        vdiv(RvUb<float, UB_GMU>(), RvUbAt<float>(cA), RvUb<float, UB_FL>(), 1, 1, 1, 1, 8, 8, 8);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    pipe_barrier(PIPE_V);
    vmul(RvUb<float, UB_T0>(), RvUbAt<float>(cA), RvUb<float, UB_GMU>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(RvUb<float, UB_GVAR>(), RvUbAt<float>(cB), RvUb<float, UB_T0>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (pow2L) {
        vmuls(RvUb<float, UB_GVAR>(), RvUb<float, UB_GVAR>(), invL, 1, 1, 1, 8, 8);
    } else {
        vdiv(RvUb<float, UB_GVAR>(), RvUb<float, UB_GVAR>(), RvUb<float, UB_FL>(), 1, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    RvComputeSdInv64(UB_GSD, UB_GINV, UB_GVAR, UB_DEN, UB_ONE, UB_ZERO, eps);
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvLSplitPhase4Body(
    __gm__ float* yGm, uint64_t myGmOff, uint32_t myL, uint32_t headSkip) {
    using namespace lsplit_c64_ub;
    uint32_t rCur = headSkip;
    uint32_t evIdx = 0u;
    while (rCur < myL) {
        uint32_t rem = myL - rCur;
        uint32_t fl = (rCur == headSkip && rem > 64u) ? 32u : (rem > 192u ? 160u : (rem > 64u ? (rem - 32u) : rem));
        uint32_t uOff = UB_X + (rCur << 8);
        uint8_t r = static_cast<uint8_t>(fl);
        vsub(RvUb<float, UB_FA>(), RvUbAt<float>(uOff), RvUb<float, UB_GMU>(), r, 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vmul(RvUbAt<float>(uOff), RvUb<float, UB_FA>(), RvUb<float, UB_GINV>(), r, 1, 1, 1, 8, 8, 0);
        if constexpr (AFF) {
            pipe_barrier(PIPE_V);
            vadd(RvUbAt<float>(uOff), RvUbAt<float>(uOff), RvUb<float, UB_BRAW>(), r, 1, 1, 1, 8, 8, 0);
        }
        event_t ev = static_cast<event_t>((evIdx & 3u) + 1u);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGm + myGmOff + rCur * C),
                        reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(uOff)),
                        0, 1, static_cast<uint16_t>(fl << 3), 0, 0);
        rCur += fl;
        ++evIdx;
    }
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvLSplitPhase4Finish(
    __gm__ float* yGm, uint64_t myGmOff, uint32_t k, uint32_t headSkip) {
    using namespace lsplit_c64_ub;
    if (k != 0u) {
        wait_flag_dev(5);
        return;
    }
    uint8_t hs = static_cast<uint8_t>(headSkip);
    vsub(RvUb<float, UB_FA>(), RvUb<float, UB_X>(), RvUb<float, UB_GMU>(), hs, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vmul(RvUb<float, UB_X>(), RvUb<float, UB_FA>(), RvUb<float, UB_GINV>(), hs, 1, 1, 1, 8, 8, 0);
    if constexpr (AFF) {
        pipe_barrier(PIPE_V);
        vadd(RvUb<float, UB_X>(), RvUb<float, UB_X>(), RvUb<float, UB_BRAW>(), hs, 1, 1, 1, 8, 8, 0);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag_dev(5);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGm + myGmOff),
                    reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(UB_X)),
                    0, 1, static_cast<uint16_t>(headSkip << 3), 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void RvLSplitPhase2CrossSync(
    __gm__ float* yGm, uint64_t batchBase, uint32_t k, uint32_t K, uint32_t myL, float fLk) {
    using namespace lsplit_c64_ub;
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGm + batchBase + static_cast<uint64_t>(k) * SLOT_FLOATS),
                    reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(UB_SLOT)),
                    0, 1, static_cast<uint16_t>(SLOT_FLOATS >> 3), 0, 0);
    if (__builtin_expect(!RvLSplitCheckPhase1Guard(fLk), 0)) {
        ColdLSplitC64Phase1Inline(myL);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGm + batchBase + static_cast<uint64_t>(k) * SLOT_FLOATS),
                        reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(UB_SLOT)),
                        0, 1, static_cast<uint16_t>(SLOT_FLOATS >> 3), 0, 0);
    }
    ffts_cross_core_sync(PIPE_MTE3, (4u << 8) | 1u);
    wait_flag_dev(4);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(UB_FA)),
                    reinterpret_cast<__gm__ void*>(yGm + batchBase),
                    0, 1, static_cast<uint16_t>((K * SLOT_FLOATS) >> 3), 0, 0);
    ffts_cross_core_sync(PIPE_MTE2, (5u << 8) | 1u);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvLSplitPublishAndScale(
    __gm__ float* mGm, __gm__ float* sGm, uint32_t b, uint32_t k, uint32_t K, float eps) {
    using namespace lsplit_c64_ub;
    if constexpr (AFF) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    if (__builtin_expect(!(RvUb<float, UB_CHK>()[0] > 0.0f), 0)) {
        ColdLSplitC64ChanMergeInline(K, eps);
    }
    if (k == 0u) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(mGm + static_cast<uint64_t>(b) * C),
                        reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(UB_GMU)), 0, 1, 8, 0, 0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(sGm + static_cast<uint64_t>(b) * C),
                        reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(UB_GSD)), 0, 1, 8, 0, 0);
    }
    if constexpr (AFF) {
        vmul(RvUb<float, UB_GINV>(), RvUb<float, UB_GINV>(), RvUb<float, UB_GRAW>(), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

template <bool AFF, bool IS_MIX>
__aicore__ inline void RunLSplitC64Raw(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                       GM_ADDR mean, GM_ADDR sdout, uint64_t blkInfo, float eps) {
    using namespace lsplit_c64_ub;
    AscendC::ICachePreLoad(4);
    RvResetMask();

    uint32_t L = static_cast<uint32_t>(blkInfo & 0xFFFFu);
    uint32_t K = static_cast<uint32_t>((blkInfo >> 16) & 0xFFu);
    uint32_t mK = static_cast<uint32_t>((blkInfo >> 24) & 0xFFFFu);
    uint32_t lPer = static_cast<uint32_t>((blkInfo >> 40) & 0xFFFFu);
    uint32_t lRem = static_cast<uint32_t>((blkInfo >> 56) & 0xFFu);
    uint32_t blkIdx = static_cast<uint32_t>(get_block_idx());
    if constexpr (IS_MIX) blkIdx = static_cast<uint32_t>(get_block_idx() * 2 + get_subblockid());
    uint32_t b = (blkIdx * mK) >> 15;
    uint32_t k = blkIdx - b * K;
    uint32_t rStart = k * lPer + (k < lRem ? k : lRem);
    uint32_t myL = lPer + (k < lRem ? 1u : 0u);
    uint64_t batchBase = static_cast<uint64_t>(b) * L * C;
    uint64_t myGmOff = batchBase + static_cast<uint64_t>(rStart) * C;

    __gm__ float* xGm = reinterpret_cast<__gm__ float*>(x);
    __gm__ float* yGm = reinterpret_cast<__gm__ float*>(y);
    __gm__ float* mGm = reinterpret_cast<__gm__ float*>(mean);
    __gm__ float* sGm = reinterpret_cast<__gm__ float*>(sdout);
    float fLk = static_cast<float>(static_cast<int32_t>(myL));
    float fL = static_cast<float>(static_cast<int32_t>(L));
    bool pow2L = RvIsPow2(L);
    float invL = pow2L ? RvPow2Recip(fL) : 0.0f;

    if (__builtin_expect(myL >= 128u, 1)) {
        RvLSplitPhase1Large<AFF>(xGm, myGmOff, myL, gamma, beta, fL, fLk);
    } else {
        RvLSplitPhase1Small<AFF>(xGm, myGmOff, myL, gamma, beta, fL, fLk);
    }
    RvLSplitPhase2CrossSync(yGm, batchBase, k, K, myL, fLk);

    uint32_t cA = 0u, cB = 0u, cC = 0u;
    RvLSplitPhase3TreeMerge(K, cA, cB, cC);
    RvLSplitPhase3GlobalStats(cA, cB, cC, pow2L, invL, eps);
    RvLSplitPublishAndScale<AFF>(mGm, sGm, b, k, K, eps);

    uint32_t headSkip = (k == 0u) ? (K * 3u) : 0u;
    RvLSplitPhase4Body<AFF>(yGm, myGmOff, myL, headSkip);
    RvLSplitPhase4Finish<AFF>(yGm, myGmOff, k, headSkip);
}

}  // namespace revin_v9
