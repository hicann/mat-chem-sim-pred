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

#include "cgtp_small_33_common.h"

namespace cg_v19 {

#if !defined(__DAV_C220_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

constexpr uint32_t W4_WRAW_ADDR = 0x01400U;

struct Small4WayParseState {
    uint32_t g0;
    uint32_t g1;
    uint32_t g2;
    uint32_t rec0;
    uint32_t rec1;
    uint32_t rec2;
    uint32_t seenMask;
    uint32_t maxlo;
    uint32_t off0;
    uint32_t off1;
    uint32_t off2;
    uint64_t gMask0;
    uint64_t gMask1;
    uint64_t gMask2;
};

static __attribute__((always_inline)) __aicore__ inline Small33VecUb MakeSmall4WayVecUb() {
    Small33VecUb u;
    u.a0 = UbAt<float>(0x00900U); u.a1 = UbAt<float>(0x00B00U); u.a2 = UbAt<float>(0x00D00U);
    u.b0 = UbAt<float>(0x00E00U); u.b1 = UbAt<float>(0x01000U); u.b2 = UbAt<float>(0x01200U);
    u.t0 = UbAt<float>(0x15200U); u.t1 = UbAt<float>(0x16A00U); u.t2 = UbAt<float>(0x18200U);
    u.p1 = UbAt<float>(0x19B00U); u.p2 = UbAt<float>(0x1B300U); u.p3 = UbAt<float>(0x1CB00U);
    u.p4 = UbAt<float>(0x1E300U); u.p5 = UbAt<float>(0x1FB00U); u.p6 = UbAt<float>(0x21300U);
    u.q1 = UbAt<float>(0x22C00U); u.q2 = UbAt<float>(0x24400U);
    return u;
}

static __attribute__((always_inline)) __aicore__ inline void Small4WayStoreOff64(
    __ubuf__ uint64_t* wOff64, uint32_t baseS, uint32_t baseB, uint32_t moCnt) {
    for (uint32_t mo = 0U; mo < moCnt; ++mo) {
        uint32_t bm = baseB + mo * 36U;
        wOff64[baseS + mo] = static_cast<uint64_t>(bm) | (static_cast<uint64_t>(bm) << 32);
    }
}

static __attribute__((always_inline)) __aicore__ inline void Small4WayFillTailGroup(
    __ubuf__ uint64_t* wOff64, uint32_t cL, uint32_t colsPad, uint32_t offG,
    uint32_t moCnt, uint32_t nw4, uint64_t& gMask) {
    for (uint32_t L = 0U; L < cL && gMask; ++L) {
        uint32_t pid = static_cast<uint32_t>(__builtin_ctzll(gMask));
        gMask &= (gMask - 1ULL);
        Small4WayStoreOff64(wOff64, L * colsPad + offG, pid * nw4, moCnt);
    }
}

static __attribute__((always_inline)) __aicore__ inline void Small4WayGatherAndContract(
    const Small33VecUb& u, __ubuf__ uint32_t* wOff, __ubuf__ float* wT, __ubuf__ float* wBrcb,
    uint8_t gReps, uint32_t wPlaneS, uint8_t vR) {
    VecMask64();
    #pragma unroll
    for (uint32_t k = 1U; k < 9U; ++k) {
        vadds(reinterpret_cast<__ubuf__ int32_t*>(wOff + k * wPlaneS),
              reinterpret_cast<__ubuf__ int32_t*>(wOff), static_cast<int32_t>(k * 4U), gReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(wT), wOff, W4_WRAW_ADDR, 8, static_cast<uint8_t>(9U * gReps));
    pipe_barrier(PIPE_V);
    #pragma unroll
    for (uint32_t k = 0U; k < 9U; ++k) {
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(wBrcb + k * 1536U),
              reinterpret_cast<__ubuf__ uint32_t*>(wT + k * wPlaneS), 1, 8, vR);
    }
    pipe_barrier(PIPE_V);
    Small33ContractVec<1536U, 1, 8, true>(u, wBrcb, vR);
}

static __attribute__((noinline)) __aicore__ void RunSmall4WayMultiChunkTail(
    const Params& p, uint32_t colsPad, uint32_t nVecL, uint32_t chunkMax,
    uint32_t maxLayers, uint32_t sentOff, uint32_t nw4,
    uint32_t off0, uint32_t off1, uint32_t off2,
    uint64_t gMask0, uint64_t gMask1, uint64_t gMask2) {
    (void)p;
    Small33VecUb u = MakeSmall4WayVecUb();
    __ubuf__ uint32_t* wOff  = UbAt<uint32_t>(0x04000U);
    __ubuf__ uint64_t* wOff64 = reinterpret_cast<__ubuf__ uint64_t*>(wOff);
    __ubuf__ float*    wT    = UbAt<float>(0x05C00U);
    __ubuf__ float*    wBrcb = UbAt<float>(0x07900U);
    __ubuf__ float*    acc_e = UbAt<float>(0x25E00U);

    uint8_t lR = static_cast<uint8_t>(nVecL);
    uint32_t lFloats = nVecL << 6;
    VecMask64();
    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(acc_e), reinterpret_cast<__ubuf__ uint32_t*>(u.p1), lR, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    for (uint32_t l0 = chunkMax; l0 < maxLayers; l0 += chunkMax) {
        uint32_t cL = (maxLayers - l0 > chunkMax) ? chunkMax : (maxLayers - l0);
        uint8_t gReps = static_cast<uint8_t>((((cL * colsPad) << 1) + 63U) >> 6);
        uint32_t wPlaneS = static_cast<uint32_t>(gReps) << 6;
        uint8_t vR = static_cast<uint8_t>(cL * nVecL);
        VecMask64();
        vector_dup(reinterpret_cast<__ubuf__ int32_t*>(wOff), static_cast<int32_t>(sentOff), gReps, 1, 1, 8, 0);
        set_flag(PIPE_V, PIPE_S, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
        Small4WayFillTailGroup(wOff64, cL, colsPad, off0, 1U, nw4, gMask0);
        Small4WayFillTailGroup(wOff64, cL, colsPad, off1, 3U, nw4, gMask1);
        Small4WayFillTailGroup(wOff64, cL, colsPad, off2, 5U, nw4, gMask2);
        set_flag(PIPE_S, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
        Small4WayGatherAndContract(u, wOff, wT, wBrcb, gReps, wPlaneS, vR);
        for (uint32_t L = 0U; L < cL; ++L) {
            vadd(acc_e, acc_e, u.p1 + L * lFloats, lR, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }
    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.p1), reinterpret_cast<__ubuf__ uint32_t*>(acc_e), lR, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void Small4WayDeintAndReplicateAB(
    const Small33VecUb& u, __ubuf__ float* ain_p, __ubuf__ float* bin_p,
    __ubuf__ uint64_t* m0, __ubuf__ uint64_t* m1, __ubuf__ uint64_t* m2, uint32_t nr) {
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    Deint3PairUb(u.a0, u.a1, u.a2, u.b0, u.b1, u.b2, ain_p, bin_p, nr, m0, m1, m2);
    pipe_barrier(PIPE_V);
    VecMaskN(16U);
    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.a0 + 16U), reinterpret_cast<__ubuf__ uint32_t*>(u.a0), 3, 1, 1, 2, 0);
    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.a1 + 16U), reinterpret_cast<__ubuf__ uint32_t*>(u.a1), 3, 1, 1, 2, 0);
    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.a2 + 16U), reinterpret_cast<__ubuf__ uint32_t*>(u.a2), 3, 1, 1, 2, 0);
    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.b0 + 16U), reinterpret_cast<__ubuf__ uint32_t*>(u.b0), 3, 1, 1, 2, 0);
    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.b1 + 16U), reinterpret_cast<__ubuf__ uint32_t*>(u.b1), 3, 1, 1, 2, 0);
    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.b2 + 16U), reinterpret_cast<__ubuf__ uint32_t*>(u.b2), 3, 1, 1, 2, 0);
}

static __attribute__((always_inline)) __aicore__ inline bool Small4WayRecordGroupPath(
    uint32_t j, uint32_t oo, uint32_t moCnt, uint32_t colsPad, uint32_t chunkMax, uint32_t nw4,
    __ubuf__ uint64_t* wOff64, uint32_t& rec, uint32_t& gCnt, uint64_t& gMask) {
    if (rec == 0xFFFFFFFFU) rec = oo;
    else if (rec != oo) return false;
    uint32_t L = gCnt++;
    if (L < chunkMax) {
        if (oo + moCnt <= colsPad) Small4WayStoreOff64(wOff64, L * colsPad + oo, j * nw4, moCnt);
    } else {
        gMask |= (1ULL << j);
    }
    return true;
}

static __attribute__((always_inline)) __aicore__ inline bool Small4WayCheckFinalOffsets(
    Small4WayParseState& st, const Params& p) {
    st.off0 = 0U;
    st.off1 = (st.seenMask & 1U) ? 1U : 0U;
    st.off2 = st.off1 + ((st.seenMask & 2U) ? 3U : 0U);
    uint32_t expW = st.off2 + ((st.seenMask & 4U) ? 5U : 0U);
    if (expW != p.width || (2U * st.maxlo + 1U) > p.wm) return false;
    bool ok0 = ((st.seenMask & 1U) == 0U) || (st.rec0 == st.off0);
    bool ok1 = ((st.seenMask & 2U) == 0U) || (st.rec1 == st.off1);
    bool ok2 = ((st.seenMask & 4U) == 0U) || (st.rec2 == st.off2);
    return ok0 && ok1 && ok2;
}

static __attribute__((always_inline)) __aicore__ inline bool Small4WayParsePaths(
    const __ubuf__ uint64_t* ploc64, __ubuf__ uint64_t* wOff64, const Params& p,
    uint32_t colsPad, uint32_t chunkMax, uint32_t nw4, Small4WayParseState& st) {
    st = {0U, 0U, 0U, 0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU, 0U, 0U, 0U, 0U, 0U, 0ULL, 0ULL, 0ULL};
    for (uint32_t j = 0U; j < p.paths; ++j) {
        uint64_t q0 = ploc64[j * 2U], q1 = ploc64[j * 2U + 1U];
        uint32_t uLo = static_cast<uint32_t>(q0), oo = static_cast<uint32_t>(q1 >> 32);
        if (uLo > 2U || ((q0 >> 32) | (q1 & 0xFFFFFFFFULL)) != 0ULL || oo >= 16U) return false;
        st.seenMask |= (1U << uLo);
        if (uLo > st.maxlo) st.maxlo = uLo;
        bool stepOk = (uLo == 0U) ? Small4WayRecordGroupPath(j, oo, 1U, colsPad, chunkMax, nw4, wOff64, st.rec0, st.g0, st.gMask0)
                    : ((uLo == 1U) ? Small4WayRecordGroupPath(j, oo, 3U, colsPad, chunkMax, nw4, wOff64, st.rec1, st.g1, st.gMask1)
                                   : Small4WayRecordGroupPath(j, oo, 5U, colsPad, chunkMax, nw4, wOff64, st.rec2, st.g2, st.gMask2));
        if (!stepOk) return false;
    }
    return Small4WayCheckFinalOffsets(st, p);
}

static __attribute__((always_inline)) __aicore__ inline void Small4WayIssueDmaAndSetup(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, const Params& p,
    uint32_t row0, uint32_t nr, uint32_t rawElems, uint32_t sentOff) {
    Load32B(UbAt<uint64_t>(0x00000U), path, p.paths * 16U);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    LoadBytesB32(UbAt<float>(0x00600U), reinterpret_cast<const __gm__ float*>(a) + static_cast<uint64_t>(row0) * 3U, nr * 12U);
    LoadBytesB32(UbAt<float>(0x00700U), reinterpret_cast<const __gm__ float*>(b) + static_cast<uint64_t>(row0) * 3U, nr * 12U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    Load32B(UbAt<float>(W4_WRAW_ADDR), w, rawElems * 4U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    WriteDeint3Masks(UbAt<uint64_t>(0x00400U), UbAt<uint64_t>(0x00420U), UbAt<uint64_t>(0x00440U));
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    VecMask64();
    vector_dup(UbAt<int32_t>(0x04000U), static_cast<int32_t>(sentOff), 3, 1, 1, 8, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    uint32_t m16 = (1U << p.width) - 1U;
    vector_dup(UbAt<uint32_t>(0x00500U), m16 | (m16 << 16), 1, 1, 1, 8, 0);
}

static __attribute__((always_inline)) __aicore__ inline void Small4WayExecuteChunks(
    const Small33VecUb& u, __ubuf__ uint32_t* wOff, const Params& p,
    const Small4WayParseState& st, uint32_t colsPad, uint32_t nVecL, uint32_t chunkMax,
    uint32_t sentIdx, uint32_t sentOff, uint32_t nw4) {
    uint32_t maxLayers = (st.g0 > st.g1) ? st.g0 : st.g1;
    if (st.g2 > maxLayers) maxLayers = st.g2;
    uint32_t cL0 = (maxLayers < chunkMax) ? maxLayers : chunkMax;
    uint8_t gReps0 = static_cast<uint8_t>((((cL0 * colsPad) << 1) + 63U) >> 6);
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    VecMaskN(16U); vector_dup(UbAt<float>(W4_WRAW_ADDR) + sentIdx, 0.0f, 1, 1, 1, 8, 0);
    Small4WayGatherAndContract(u, wOff, UbAt<float>(0x05C00U), UbAt<float>(0x07900U),
                               gReps0, static_cast<uint32_t>(gReps0) << 6, static_cast<uint8_t>(cL0 * nVecL));
    uint8_t lR = static_cast<uint8_t>(nVecL);
    for (uint32_t L = 1U; L < cL0; ++L) {
        vadd(u.p1, u.p1, u.p1 + L * (nVecL << 6), lR, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (maxLayers > chunkMax) {
        RunSmall4WayMultiChunkTail(p, colsPad, nVecL, chunkMax, maxLayers, sentOff, nw4,
                                   st.off0, st.off1, st.off2, st.gMask0, st.gMask1, st.gMask2);
    }
}

static __attribute__((always_inline)) __aicore__ inline void RunSmall4WayCleanV12(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out,
    const Params& p, uint32_t baseRows, uint32_t rem) {
    uint32_t bid = static_cast<uint32_t>(get_block_idx());
    uint32_t row0 = bid * baseRows + (bid < rem ? bid : rem);
    uint32_t nr = baseRows + (bid < rem ? 1U : 0U);
    if (nr == 0U) return;

    uint32_t nw = p.wm * 9U, nw4 = nw * 4U, rawElems = p.paths * nw;
    uint32_t sentIdx = (rawElems + 7U) & ~7U, sentOff = sentIdx * 4U;
    Small33VecUb u = MakeSmall4WayVecUb();
    __ubuf__ uint64_t* ploc64 = UbAt<uint64_t>(0x00000U);
    __ubuf__ uint32_t* wOff   = UbAt<uint32_t>(0x04000U);

    Small4WayIssueDmaAndSetup(a, b, w, path, p, row0, nr, rawElems, sentOff);
    Small4WayDeintAndReplicateAB(u, UbAt<float>(0x00600U), UbAt<float>(0x00700U),
                                 UbAt<uint64_t>(0x00400U), UbAt<uint64_t>(0x00420U), UbAt<uint64_t>(0x00440U), nr);

    uint32_t colsPad = (p.width <= 4U) ? 4U : ((p.width <= 8U) ? 8U : 12U);
    uint32_t nVecL = colsPad >> 2, chunkMax = 24U / nVecL;
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    Small4WayParseState st;
    if (!Small4WayParsePaths(ploc64, reinterpret_cast<__ubuf__ uint64_t*>(wOff), p, colsPad, chunkMax, nw4, st)) {
        RunSmall33ScalarFallback(out, ploc64, UbAt<float>(0x00600U), UbAt<float>(0x00700U),
                                 UbAt<float>(W4_WRAW_ADDR), UbAt<float>(0x26700U), p, row0, nr, nw);
        return;
    }
    Small4WayExecuteChunks(u, wOff, p, st, colsPad, nVecL, chunkMax, sentIdx, sentOff, nw4);
    Small33PackOut16AndStore(u.p1, 16U, UbAt<float>(0x26200U), UbAt<float>(0x26700U),
                             UbAt<uint32_t>(0x00500U), out, row0, nr, p.width);
}

#endif  // !__DAV_C220_CUBE__ && !ASCENDC_CPU_DEBUG

}  // namespace cg_v19
