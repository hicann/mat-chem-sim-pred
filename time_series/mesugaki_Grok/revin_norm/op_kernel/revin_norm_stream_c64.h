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

#include "revin_norm_stream_c1.h"

namespace revin_v9 {

namespace stream_c64_ub {
constexpr uint32_t LT = 128u;
constexpr uint32_t UB_X0 = 0x00000u;
constexpr uint32_t UB_X1 = 0x08100u;
constexpr uint32_t UB_TMP = 0x10200u;
constexpr uint32_t UB_SM0 = 0x18300u;
constexpr uint32_t UB_SQ0 = 0x1C400u;
constexpr uint32_t UB_SUM = 0x20500u;
constexpr uint32_t UB_SQS = 0x20600u;
constexpr uint32_t UB_M2 = 0x20700u;
constexpr uint32_t UB_DSUM = 0x20800u;
constexpr uint32_t UB_MU = 0x20900u;
constexpr uint32_t UB_VAR = 0x20A00u;
constexpr uint32_t UB_SD = 0x20B00u;
constexpr uint32_t UB_INV = 0x20C00u;
constexpr uint32_t UB_DEN = 0x20D00u;
constexpr uint32_t UB_ICNT = 0x20E00u;
constexpr uint32_t UB_ONE = 0x20F00u;
constexpr uint32_t UB_ZERO = 0x21000u;
constexpr uint32_t UB_NAN = 0x21100u;
constexpr uint32_t UB_CMP = 0x21200u;
constexpr uint32_t UB_MK = 0x21300u;
constexpr uint32_t UB_T0 = 0x21700u;
constexpr uint32_t UB_T1 = 0x21800u;
constexpr uint32_t UB_CHK = 0x21900u;
constexpr uint32_t UB_G = 0x21B00u;
constexpr uint32_t UB_B = 0x21C00u;
}  // namespace stream_c64_ub

struct RvStreamC64Task {
    __gm__ float* xB;
    __gm__ float* yB;
    uint32_t L;
    uint32_t width;
    uint32_t C;
    uint32_t dstGap;
    bool contig64;
};

static __aicore__ __attribute__((always_inline)) inline uint8_t RvColdC64LoadMark(
    __gm__ float* xBase, uint32_t r, uint32_t L, uint32_t width, uint32_t C,
    uint32_t dstGap, bool contig64, uint32_t& nr) {
    using namespace stream_c64_ub;
    nr = (L - r > LT) ? LT : (L - r);
    uint8_t uNr = static_cast<uint8_t>(nr);
    RvLoadRows64(UB_X0, xBase + static_cast<uint64_t>(r) * C, nr, width, C, dstGap, contig64);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vcmpv_eq(RvUb<uint8_t, UB_MK>(), RvUb<float, UB_X0>(), RvUb<float, UB_X0>(), uNr, 1, 1, 1, 8, 8, 8);
    return uNr;
}

static __aicore__ __attribute__((always_inline)) inline void RvColdC64Pass1(
    __gm__ float* xBase, uint32_t L, uint32_t width, uint32_t C, uint32_t dstGap, bool contig64) {
    using namespace stream_c64_ub;
    for (uint32_t r = 0u; r < L; r += LT) {
        uint32_t nr = 0u;
        uint8_t uNr = RvColdC64LoadMark(xBase, r, L, width, C, dstGap, contig64, nr);
        pipe_barrier(PIPE_V);
        vsel(RvUb<float, UB_X1>(), RvUb<float, UB_X0>(), RvUb<float, UB_ZERO>(), uNr, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
        vsel(RvUb<float, UB_TMP>(), RvUb<float, UB_ONE>(), RvUb<float, UB_ZERO>(), uNr, 1, 1, 1, 8, 0, 0, REVIN_VSEL_TENSOR);
        pipe_barrier(PIPE_V);
        uint32_t sOff = RvFold64EO(UB_SM0, UB_SQ0, UB_X1, nr);
        vadd(RvUb<float, UB_SUM>(), RvUb<float, UB_SUM>(), RvUbAt<float>(sOff), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        uint32_t cOff = RvFold64EO(UB_SM0, UB_SQ0, UB_TMP, nr);
        vadd(RvUb<float, UB_SQS>(), RvUb<float, UB_SQS>(), RvUbAt<float>(cOff), 1, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        pipe_barrier(PIPE_V);
    }
    vcmp_eq(RvUb<float, UB_SQS>(), RvUb<float, UB_ZERO>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, UB_DEN>(), RvUb<float, UB_ONE>(), RvUb<float, UB_SQS>(), 1, 1, 1, 1, 8, 8, 8, REVIN_VSEL_SPR);
    pipe_barrier(PIPE_V);
    vdiv(RvUb<float, UB_ICNT>(), RvUb<float, UB_ONE>(), RvUb<float, UB_DEN>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(RvUb<float, UB_MU>(), RvUb<float, UB_SUM>(), RvUb<float, UB_ICNT>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, UB_MU>(), RvUb<float, UB_ZERO>(), RvUb<float, UB_MU>(), 1, 1, 1, 1, 8, 8, 8, REVIN_VSEL_SPR);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RvColdC64Pass2(
    __gm__ float* xBase, uint32_t L, uint32_t width, uint32_t C, uint32_t dstGap, bool contig64) {
    using namespace stream_c64_ub;
    set_cmpmask(RvUb<uint32_t, UB_CMP>());
    for (uint32_t r = 0u; r < L; r += LT) {
        uint32_t nr = 0u;
        uint8_t uNr = RvColdC64LoadMark(xBase, r, L, width, C, dstGap, contig64, nr);
        vsub(RvUb<float, UB_X1>(), RvUb<float, UB_X0>(), RvUb<float, UB_MU>(), uNr, 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vsel(RvUb<float, UB_X1>(), RvUb<float, UB_X1>(), RvUb<float, UB_ZERO>(), uNr, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
        pipe_barrier(PIPE_V);
        vmul(RvUb<float, UB_TMP>(), RvUb<float, UB_X1>(), RvUb<float, UB_X1>(), uNr, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        uint32_t dOff = RvFold64EO(UB_SM0, UB_SQ0, UB_X1, nr);
        vadd(RvUb<float, UB_DSUM>(), RvUb<float, UB_DSUM>(), RvUbAt<float>(dOff), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        uint32_t mOff = RvFold64EO(UB_SM0, UB_SQ0, UB_TMP, nr);
        vadd(RvUb<float, UB_M2>(), RvUb<float, UB_M2>(), RvUbAt<float>(mOff), 1, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        pipe_barrier(PIPE_V);
    }
}

static __attribute__((noinline))
__aicore__ void ColdStreamC64Stats(__gm__ float* xBase, uint32_t L, uint32_t width, uint32_t C,
                                   uint32_t dstGap, bool contig64, float eps) {
#ifndef __DAV_C220_CUBE__
    using namespace stream_c64_ub;
    RvResetMask();
    vector_dup(RvUb<float, UB_SUM>(), 0.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<float, UB_SQS>(), 0.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<float, UB_M2>(), 0.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<float, UB_DSUM>(), 0.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<uint32_t, UB_NAN>(), 0x7FC00000u, 1, 1, 1, 8, 8);
    vector_dup(RvUb<uint32_t, UB_CMP>(), UB_MK, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_cmpmask(RvUb<uint32_t, UB_CMP>());

    RvColdC64Pass1(xBase, L, width, C, dstGap, contig64);
    RvColdC64Pass2(xBase, L, width, C, dstGap, contig64);

    vmul(RvUb<float, UB_DEN>(), RvUb<float, UB_DSUM>(), RvUb<float, UB_ICNT>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(RvUb<float, UB_MU>(), RvUb<float, UB_MU>(), RvUb<float, UB_DEN>(), 1, 1, 1, 1, 8, 8, 8);
    vmul(RvUb<float, UB_VAR>(), RvUb<float, UB_DSUM>(), RvUb<float, UB_DEN>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(RvUb<float, UB_VAR>(), RvUb<float, UB_M2>(), RvUb<float, UB_VAR>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(RvUb<float, UB_VAR>(), RvUb<float, UB_VAR>(), RvUb<float, UB_ICNT>(), 1, 1, 1, 1, 8, 8, 8);
    vcmp_eq(RvUb<float, UB_SQS>(), RvUb<float, UB_ZERO>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, UB_MU>(), RvUb<float, UB_NAN>(), RvUb<float, UB_MU>(), 1, 1, 1, 1, 8, 8, 8, REVIN_VSEL_SPR);
    vsel(RvUb<float, UB_VAR>(), RvUb<float, UB_NAN>(), RvUb<float, UB_VAR>(), 1, 1, 1, 1, 8, 8, 8, REVIN_VSEL_SPR);
    pipe_barrier(PIPE_V);
    RvComputeSdInv64(UB_SD, UB_INV, UB_VAR, UB_DEN, UB_ONE, UB_ZERO, eps);
#else
    (void)xBase; (void)L; (void)width; (void)C; (void)dstGap; (void)contig64; (void)eps;
#endif
}

template <bool WAIT_MTE3>
static __aicore__ __attribute__((always_inline)) inline void RvStreamC64PrefetchNext(
    const RvStreamC64Task& t, uint32_t ti, uint32_t rNext, uint32_t slot, event_t evNxt) {
    using namespace stream_c64_ub;
    if (ti >= 1u) {
        if constexpr (WAIT_MTE3) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, evNxt);
        } else {
            wait_flag(PIPE_V, PIPE_MTE2, evNxt);
        }
    }
    uint32_t nxtNr = (t.L - rNext > LT) ? LT : (t.L - rNext);
    RvLoadRows64(slot ? UB_X0 : UB_X1, t.xB + static_cast<uint64_t>(rNext) * t.C,
                 nxtNr, t.width, t.C, t.dstGap, t.contig64);
    set_flag(PIPE_MTE2, PIPE_V, evNxt);
}

static __aicore__ __attribute__((always_inline)) inline void RvStreamC64AccumTile(
    uint32_t xCur, uint32_t nr, uint32_t ti, uint32_t nTiles, event_t evCur) {
    using namespace stream_c64_ub;
    uint32_t foldCnt = nr;
    if (nr >= 64u) {
        uint32_t h2 = nr - 64u;
        vmul(RvUb<float, UB_SQ0>(), RvUbAt<float>(xCur), RvUbAt<float>(xCur), 64, 1, 1, 1, 8, 8, 8);
        if (h2 > 0u) {
            vadd(RvUb<float, UB_SM0>(), RvUbAt<float>(xCur), RvUbAt<float>(xCur + 16384u),
                 static_cast<uint8_t>(h2), 1, 1, 1, 8, 8, 8);
            if (h2 < 64u) {
                vadds(RvUbAt<float>(UB_SM0 + (h2 << 8)), RvUbAt<float>(xCur + (h2 << 8)),
                      0.0f, static_cast<uint8_t>(64u - h2), 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
            vmla(RvUb<float, UB_SQ0>(), RvUbAt<float>(xCur + 16384u), RvUbAt<float>(xCur + 16384u),
                 static_cast<uint8_t>(h2), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        } else {
            vadds(RvUb<float, UB_SM0>(), RvUbAt<float>(xCur), 0.0f, 64, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        foldCnt = 64u;
    } else {
        uint8_t uNr = static_cast<uint8_t>(nr);
        vadds(RvUb<float, UB_SM0>(), RvUbAt<float>(xCur), 0.0f, uNr, 1, 1, 8, 8);
        vmul(RvUb<float, UB_SQ0>(), RvUbAt<float>(xCur), RvUbAt<float>(xCur), uNr, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (ti + 2u < nTiles) set_flag(PIPE_V, PIPE_MTE2, evCur);
    uint32_t sOff = 0u, qOff = 0u;
    RvFold64PairEOPtr(sOff, qOff, UB_SM0, UB_SQ0, UB_TMP, UB_TMP + 16384u, foldCnt);
    vadd(RvUb<float, UB_SUM>(), RvUb<float, UB_SUM>(), RvUbAt<float>(sOff), 1, 1, 1, 1, 8, 8, 8);
    vadd(RvUb<float, UB_SQS>(), RvUb<float, UB_SQS>(), RvUbAt<float>(qOff), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RvStreamC64Pass1(
    const RvStreamC64Task& t, uint32_t nTiles, uint32_t nr0) {
    using namespace stream_c64_ub;
    vector_dup(RvUb<float, UB_SUM>(), 0.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<float, UB_SQS>(), 0.0f, 1, 1, 1, 8, 8);
    RvLoadRows64(UB_X0, t.xB, nr0, t.width, t.C, t.dstGap, t.contig64);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    for (uint32_t ti = 0u; ti < nTiles; ++ti) {
        uint32_t r = ti * LT;
        uint32_t nr = (t.L - r > LT) ? LT : (t.L - r);
        uint32_t slot = ti & 1u;
        event_t evCur = slot ? EVENT_ID1 : EVENT_ID0;
        if (ti + 1u < nTiles) {
            RvStreamC64PrefetchNext<false>(t, ti, r + nr, slot, slot ? EVENT_ID0 : EVENT_ID1);
        }
        wait_flag(PIPE_MTE2, PIPE_V, evCur);
        RvStreamC64AccumTile(slot ? UB_X1 : UB_X0, nr, ti, nTiles, evCur);
    }
}

static __aicore__ __attribute__((always_inline)) inline void RvStreamC64Pass2Norm(
    const RvStreamC64Task& t, uint32_t nTiles, uint32_t nr0, uint32_t affine) {
    using namespace stream_c64_ub;
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    RvLoadRows64(UB_X0, t.xB, nr0, t.width, t.C, t.dstGap, t.contig64);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    for (uint32_t ti = 0u; ti < nTiles; ++ti) {
        uint32_t r = ti * LT;
        uint32_t nr = (t.L - r > LT) ? LT : (t.L - r);
        uint32_t slot = ti & 1u;
        uint32_t xCur = slot ? UB_X1 : UB_X0;
        event_t evCur = slot ? EVENT_ID1 : EVENT_ID0;
        if (ti + 1u < nTiles) {
            RvStreamC64PrefetchNext<true>(t, ti, r + nr, slot, slot ? EVENT_ID0 : EVENT_ID1);
        }
        wait_flag(PIPE_MTE2, PIPE_V, evCur);
        uint8_t uNr = static_cast<uint8_t>(nr);
        vsub(RvUb<float, UB_TMP>(), RvUbAt<float>(xCur), RvUb<float, UB_MU>(), uNr, 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vmul(RvUbAt<float>(xCur), RvUb<float, UB_TMP>(), RvUb<float, UB_INV>(), uNr, 1, 1, 1, 8, 8, 0);
        if (affine) {
            pipe_barrier(PIPE_V);
            vadd(RvUbAt<float>(xCur), RvUbAt<float>(xCur), RvUb<float, UB_B>(), uNr, 1, 1, 1, 8, 8, 0);
        }
        set_flag(PIPE_V, PIPE_MTE3, evCur);
        wait_flag(PIPE_V, PIPE_MTE3, evCur);
        RvStoreRows64(t.yB + static_cast<uint64_t>(r) * t.C, xCur, nr, t.width, t.C, t.dstGap, t.contig64);
        if (ti + 2u < nTiles) set_flag(PIPE_MTE3, PIPE_MTE2, evCur);
    }
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
}

static __aicore__ __attribute__((always_inline)) inline void RvStreamC64RunTask(
    const RvStreamC64Task& t, uint32_t b, uint32_t cStart, float invL, float eps, uint32_t affine,
    __gm__ float* mGm, __gm__ float* sGm, __gm__ float* gGm, __gm__ float* bGm) {
    using namespace stream_c64_ub;
    uint64_t cMask = (t.width == 64u) ? static_cast<uint64_t>(-1) : ((1ULL << t.width) - 1ULL);
    if (affine) {
        RvLoadF32Fast(UB_G, gGm + cStart, t.width);
        RvLoadF32Fast(UB_B, bGm + cStart, t.width);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    }
    uint32_t nTiles = (t.L + LT - 1u) / LT;
    uint32_t nr0 = (t.L > LT) ? LT : t.L;
    RvStreamC64Pass1(t, nTiles, nr0);

    RvGuardAddrs ga = {UB_SUM, UB_SQS, UB_MU, UB_VAR, UB_DEN, UB_T0, UB_T1, UB_ONE, UB_ZERO, UB_CHK};
    RvEmitFastStatsGuard<false, true, EVENT_ID2>(ga, cMask, cMask, invL);
    RvResetMask();
    pipe_barrier(PIPE_V);
    RvComputeSdInv64(UB_SD, UB_INV, UB_VAR, UB_DEN, UB_ONE, UB_ZERO, eps);

    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    if (__builtin_expect(!RvReadFastGuard<false>(UB_CHK, eps), 0)) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        ColdStreamC64Stats(t.xB, t.L, t.width, t.C, t.dstGap, t.contig64, eps);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    RvStoreF32Fast(mGm + static_cast<uint64_t>(b) * t.C + cStart, UB_MU, t.width);
    RvStoreF32Fast(sGm + static_cast<uint64_t>(b) * t.C + cStart, UB_SD, t.width);
    if (affine) {
        vmul(RvUb<float, UB_INV>(), RvUb<float, UB_INV>(), RvUb<float, UB_G>(), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    RvStreamC64Pass2Norm(t, nTiles, nr0, affine);
}

static __aicore__ __attribute__((always_inline)) inline void RunStream2PassC64(
    __gm__ float* xGm, __gm__ float* yGm, __gm__ float* mGm, __gm__ float* sGm,
    __gm__ float* gGm, __gm__ float* bGm, uint32_t B, uint32_t L, uint32_t C,
    float eps, uint32_t affine, uint32_t blkIdx, uint32_t blkNum) {
    using namespace stream_c64_ub;
    uint32_t cTile = (C >= 64u) ? 64u : C;
    uint32_t nC = (C + cTile - 1u) / cTile;
    uint32_t totalTasks = B * nC;
    vector_dup(RvUb<float, UB_ONE>(), 1.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<float, UB_ZERO>(), 0.0f, 1, 1, 1, 8, 8);
    float invL = 1.0f / static_cast<float>(static_cast<int32_t>(L));

    for (uint32_t task = blkIdx; task < totalTasks; task += blkNum) {
        uint32_t b = task / nC;
        uint32_t cStart = (task - b * nC) * cTile;
        uint32_t width = (C - cStart > cTile) ? cTile : (C - cStart);
        __gm__ float* xB = xGm + static_cast<uint64_t>(b) * L * C + cStart;
        __gm__ float* yB = yGm + static_cast<uint64_t>(b) * L * C + cStart;
        bool contig64 = (C == 64u && width == 64u &&
                         ((reinterpret_cast<uint64_t>(xB) | reinterpret_cast<uint64_t>(yB)) & 31ULL) == 0ULL);
        RvStreamC64Task t = {xB, yB, L, width, C, 8u - ((width + 7u) >> 3), contig64};
        RvStreamC64RunTask(t, b, cStart, invL, eps, affine, mGm, sGm, gGm, bGm);
    }
}

__aicore__ inline void RunStream2PassRaw(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                         GM_ADDR mean, GM_ADDR sdout, uint32_t B, uint32_t L,
                                         uint32_t C, float eps, uint32_t affine, uint32_t cacheMode) {
    RvResetMask();
    y = RvAlterWriteNC(y, cacheMode);
    uint32_t blkIdx = static_cast<uint32_t>(get_block_idx());
    uint32_t blkNum = static_cast<uint32_t>(get_block_num());
    __gm__ float* xGm = reinterpret_cast<__gm__ float*>(x);
    __gm__ float* yGm = reinterpret_cast<__gm__ float*>(y);
    __gm__ float* mGm = reinterpret_cast<__gm__ float*>(mean);
    __gm__ float* sGm = reinterpret_cast<__gm__ float*>(sdout);
    if (C == 1u) {
        RunStream2PassC1(xGm, yGm, mGm, sGm, gamma, beta, B, L, eps, affine, blkIdx, blkNum);
        return;
    }
    RunStream2PassC64(xGm, yGm, mGm, sGm, reinterpret_cast<__gm__ float*>(gamma),
                      reinterpret_cast<__gm__ float*>(beta), B, L, C, eps, affine, blkIdx, blkNum);
}

}  // namespace revin_v9
