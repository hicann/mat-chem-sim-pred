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

constexpr uint32_t W64C_ADDR = 0x01800U;

static __attribute__((always_inline)) __aicore__ inline Small33VecUb MakeCompact64VecUb() {
    Small33VecUb u;
    u.a0 = UbAt<float>(0x00D00U); u.a1 = UbAt<float>(0x00F00U); u.a2 = UbAt<float>(0x01100U);
    u.b0 = UbAt<float>(0x01200U); u.b1 = UbAt<float>(0x01400U); u.b2 = UbAt<float>(0x01600U);
    u.t0 = UbAt<float>(0x08800U); u.t1 = UbAt<float>(0x0B800U); u.t2 = UbAt<float>(0x0E800U);
    u.p1 = UbAt<float>(0x11900U); u.p2 = UbAt<float>(0x14900U); u.p3 = UbAt<float>(0x17900U);
    u.p4 = UbAt<float>(0x1A900U); u.p5 = UbAt<float>(0x1D900U); u.p6 = UbAt<float>(0x20900U);
    u.q1 = UbAt<float>(0x23A00U); u.q2 = UbAt<float>(0x26A00U);
    return u;
}

static __attribute__((always_inline)) __aicore__ inline void Compact64WriteOffs(
    __ubuf__ uint32_t* wOff, uint32_t pos, uint32_t baseB, uint32_t moCnt) {
    for (uint32_t mo = 0U; mo < moCnt; ++mo) wOff[pos + mo] = baseB + mo * 36U;
}

static __attribute__((always_inline)) __aicore__ inline uint32_t Compact64PackGroupMask(
    __ubuf__ uint32_t* wOff, uint32_t& pos, uint64_t& gMask, uint32_t moCnt, uint32_t nw4, uint32_t cap) {
    uint32_t cnt = 0U;
    while (gMask && pos + moCnt <= cap) {
        uint32_t pid = static_cast<uint32_t>(sff1(gMask));
        gMask &= (gMask - 1ULL);
        Compact64WriteOffs(wOff, pos, pid * nw4, moCnt);
        pos += moCnt;
        ++cnt;
    }
    return cnt;
}

static __attribute__((always_inline)) __aicore__ inline void Compact64GatherAndContract(
    const Small33VecUb& u, __ubuf__ uint32_t* wOff, __ubuf__ float* wT, __ubuf__ float* wBrcb, uint32_t pos) {
    VecMask64();
    #pragma unroll
    for (uint32_t k = 1U; k < 9U; ++k) {
        vadds(reinterpret_cast<__ubuf__ int32_t*>(wOff + k * 64U),
              reinterpret_cast<__ubuf__ int32_t*>(wOff), static_cast<int32_t>(k * 4U), 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(wT), wOff, W64C_ADDR, 8, 9);
    pipe_barrier(PIPE_V);
    uint8_t bR = static_cast<uint8_t>((pos + 7U) >> 3);
    #pragma unroll
    for (uint32_t k = 0U; k < 9U; ++k) {
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(wBrcb + k * 384U),
              reinterpret_cast<__ubuf__ uint32_t*>(wT + k * 64U), 1, 8, bR);
    }
    pipe_barrier(PIPE_V);
    Small33ContractVec<384U, 0, 1, true>(u, wBrcb, static_cast<uint8_t>(pos));
}

static __attribute__((noinline)) __aicore__ void RunCompact64MultiChunk(
    const Params& p, uint32_t nw4, uint32_t off0, uint32_t off1, uint32_t off2,
    uint64_t gMask0, uint64_t gMask1, uint64_t gMask2) {
    Small33VecUb u = MakeCompact64VecUb();
    __ubuf__ uint32_t* wOff  = UbAt<uint32_t>(0x03A00U);
    __ubuf__ float*    wT    = UbAt<float>(0x04400U);
    __ubuf__ float*    wBrcb = UbAt<float>(0x05100U);
    __ubuf__ float*    acc_e = UbAt<float>(0x29A00U);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    VecMask64();
    vector_dup(acc_e, 0.0f, static_cast<uint8_t>(p.width), 1, 1, 8, 0);
    pipe_barrier(PIPE_V);

    bool firstChunk = true;
    while (gMask0 || gMask1 || gMask2) {
        if (!firstChunk) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        }
        firstChunk = false;
        uint32_t pos = 0U;
        uint32_t b0Idx = 0U;
        uint32_t c0 = Compact64PackGroupMask(wOff, pos, gMask0, 1U, nw4, 48U);
        uint32_t b1Idx = pos;
        uint32_t c1 = Compact64PackGroupMask(wOff, pos, gMask1, 3U, nw4, 48U);
        uint32_t b2Idx = pos;
        uint32_t c2 = Compact64PackGroupMask(wOff, pos, gMask2, 5U, nw4, 48U);
        for (uint32_t q = pos; q < 64U; ++q) wOff[q] = 0U;
        set_flag(PIPE_S, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
        Compact64GatherAndContract(u, wOff, wT, wBrcb, pos);
        uint32_t maxC = (c0 > c1) ? c0 : c1;
        if (c2 > maxC) maxC = c2;
        for (uint32_t L = 0U; L < maxC; ++L) {
            if (L < c0) vadd(acc_e + off0 * 64U, acc_e + off0 * 64U, u.p1 + (b0Idx + L) * 64U, 1, 1, 1, 1, 8, 8, 8);
            if (L < c1) vadd(acc_e + off1 * 64U, acc_e + off1 * 64U, u.p1 + (b1Idx + L * 3U) * 64U, 3, 1, 1, 1, 8, 8, 8);
            if (L < c2) vadd(acc_e + off2 * 64U, acc_e + off2 * 64U, u.p1 + (b2Idx + L * 5U) * 64U, 5, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }
}

static __attribute__((always_inline)) __aicore__ inline void Compact64VecCmpPloc(
    __ubuf__ float* loF, __ubuf__ float* oaF, __ubuf__ float* obF, __ubuf__ float* ooF,
    __ubuf__ float* cVec, __ubuf__ uint8_t* vMsk) {
    vcmpv_eq(vMsk + 0U * 32U, oaF, cVec + 0U * 64U, 1, 1, 1, 1, 8, 8, 0);
    vcmpv_eq(vMsk + 1U * 32U, obF, cVec + 0U * 64U, 1, 1, 1, 1, 8, 8, 0);
    vcmpv_eq(vMsk + 2U * 32U, loF, cVec + 0U * 64U, 1, 1, 1, 1, 8, 8, 0);
    vcmpv_eq(vMsk + 3U * 32U, loF, cVec + 1U * 64U, 1, 1, 1, 1, 8, 8, 0);
    vcmpv_eq(vMsk + 4U * 32U, loF, cVec + 2U * 64U, 1, 1, 1, 1, 8, 8, 0);
    vcmpv_eq(vMsk + 5U * 32U, ooF, cVec + 0U * 64U, 1, 1, 1, 1, 8, 8, 0);
    vcmpv_eq(vMsk + 6U * 32U, ooF, cVec + 1U * 64U, 1, 1, 1, 1, 8, 8, 0);
    vcmpv_eq(vMsk + 7U * 32U, ooF, cVec + 3U * 64U, 1, 1, 1, 1, 8, 8, 0);
    vcmpv_eq(vMsk + 8U * 32U, ooF, cVec + 4U * 64U, 1, 1, 1, 1, 8, 8, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
}

static __attribute__((always_inline)) __aicore__ inline void Compact64VecValidatePloc(
    __ubuf__ uint64_t* ploc64, __ubuf__ uint32_t* wOff, __ubuf__ uint32_t* compMsk, const Params& p) {
    __ubuf__ uint32_t* pm0 = UbAt<uint32_t>(0x26A00U), *pm1 = UbAt<uint32_t>(0x26B00U);
    __ubuf__ uint32_t* pm2 = UbAt<uint32_t>(0x26C00U), *pm3 = UbAt<uint32_t>(0x26D00U);
    __ubuf__ int32_t*  loI = UbAt<int32_t>(0x26E00U),  *oaI = UbAt<int32_t>(0x26F00U);
    __ubuf__ int32_t*  obI = UbAt<int32_t>(0x27000U),  *ooI = UbAt<int32_t>(0x27100U);
    __ubuf__ float*    loF = UbAt<float>(0x27200U),    *oaF = UbAt<float>(0x27300U);
    __ubuf__ float*    obF = UbAt<float>(0x27400U),    *ooF = UbAt<float>(0x27500U);
    __ubuf__ float*    cVec = UbAt<float>(0x27600U);

    uint32_t m16 = (1U << p.width) - 1U;
    VecMask64();
    vector_dup(wOff, 0U, 1, 1, 1, 8, 0);
    vector_dup(compMsk, m16 | (m16 << 16), 1, 1, 1, 8, 0);
    vector_dup(pm0, 0x11111111U, 1, 1, 1, 8, 0); vector_dup(pm1, 0x22222222U, 1, 1, 1, 8, 0);
    vector_dup(pm2, 0x44444444U, 1, 1, 1, 8, 0); vector_dup(pm3, 0x88888888U, 1, 1, 1, 8, 0);
    vector_dup(cVec + 0U * 64U, 0.0f, 1, 1, 1, 8, 0);
    vector_dup(cVec + 1U * 64U, 1.0f, 1, 1, 1, 8, 0);
    vector_dup(cVec + 2U * 64U, 2.0f, 1, 1, 1, 8, 0);
    vector_dup(cVec + 3U * 64U, 3.0f, 1, 1, 1, 8, 0);
    vector_dup(cVec + 4U * 64U, 4.0f, 1, 1, 1, 8, 0);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(p.paths * 4U));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(loI), reinterpret_cast<__ubuf__ uint32_t*>(ploc64), pm0, 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(oaI), reinterpret_cast<__ubuf__ uint32_t*>(ploc64), pm1, 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(obI), reinterpret_cast<__ubuf__ uint32_t*>(ploc64), pm2, 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ooI), reinterpret_cast<__ubuf__ uint32_t*>(ploc64), pm3, 1, 1, 0, 8, 0);
    VecMask64();
    pipe_barrier(PIPE_V);
    vconv_s322f32(loF, loI, 1, 1, 1, 8, 8); vconv_s322f32(oaF, oaI, 1, 1, 1, 8, 8);
    vconv_s322f32(obF, obI, 1, 1, 1, 8, 8); vconv_s322f32(ooF, ooI, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    Compact64VecCmpPloc(loF, oaF, obF, ooF, cVec, UbAt<uint8_t>(0x27B00U));
}

static __attribute__((always_inline)) __aicore__ inline bool Compact64VerifyOoMasks(
    const __ubuf__ uint64_t* vm64, const Small33GroupMasks& st) {
    uint64_t mOo0 = vm64[20U], mOo1 = vm64[24U], mOo3 = vm64[28U], mOo4 = vm64[32U];
    uint64_t expOo1 = (st.off1 == 0U) ? mOo0 : mOo1;
    uint64_t expOo2 = (st.off2 == 0U) ? mOo0 : ((st.off2 == 1U) ? mOo1 : ((st.off2 == 3U) ? mOo3 : mOo4));
    return ((st.gMask0 & mOo0) == st.gMask0) && ((st.gMask1 & expOo1) == st.gMask1) &&
           ((st.gMask2 & expOo2) == st.gMask2);
}

static __attribute__((always_inline)) __aicore__ inline bool Compact64DecodeMasks(
    const Params& p, Small33GroupMasks& st) {
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    const __ubuf__ uint64_t* vm64 = UbAt<uint64_t>(0x27B00U);
    uint64_t vM = (p.paths >= 64U) ? ~0ULL : ((1ULL << p.paths) - 1ULL);
    st.gMask0 = vm64[8U]  & vM;
    st.gMask1 = vm64[12U] & vM;
    st.gMask2 = vm64[16U] & vM;
    st.gCnt0  = static_cast<uint32_t>(__builtin_popcountll(st.gMask0));
    st.gCnt1  = static_cast<uint32_t>(__builtin_popcountll(st.gMask1));
    st.gCnt2  = static_cast<uint32_t>(__builtin_popcountll(st.gMask2));
    uint32_t seenMask = (st.gMask0 ? 1U : 0U) | (st.gMask1 ? 2U : 0U) | (st.gMask2 ? 4U : 0U);
    st.off0 = 0U;
    st.off1 = (seenMask & 1U) ? 1U : 0U;
    st.off2 = st.off1 + ((seenMask & 2U) ? 3U : 0U);
    uint32_t expW = st.off2 + ((seenMask & 4U) ? 5U : 0U);
    uint32_t maxlo = (seenMask & 4U) ? 2U : ((seenMask & 2U) ? 1U : 0U);
    bool baseOk = (((vm64[0U] & vm64[4U] & (st.gMask0 | st.gMask1 | st.gMask2)) & vM) == vM) &&
                  (expW == p.width) && ((2U * maxlo + 1U) <= p.wm);
    return baseOk && Compact64VerifyOoMasks(vm64, st);
}

static __attribute__((always_inline)) __aicore__ inline void Compact64PopFirst(
    __ubuf__ uint32_t* wOff, uint32_t dstOff, uint64_t& gMask, uint32_t moCnt, uint32_t nw4) {
    if (!gMask) return;
    uint32_t pid = static_cast<uint32_t>(sff1(gMask));
    gMask &= (gMask - 1ULL);
    Compact64WriteOffs(wOff, dstOff, pid * nw4, moCnt);
}

static __attribute__((always_inline)) __aicore__ inline void Compact64RunSingleChunk(
    const Small33VecUb& u, __ubuf__ uint32_t* wOff, const Params& p, uint32_t nw4, Small33GroupMasks& st) {
    uint32_t pos = p.width;
    Compact64PopFirst(wOff, st.off0, st.gMask0, 1U, nw4);
    Compact64PopFirst(wOff, st.off1, st.gMask1, 3U, nw4);
    Compact64PopFirst(wOff, st.off2, st.gMask2, 5U, nw4);
    uint32_t base0 = pos; (void)Compact64PackGroupMask(wOff, pos, st.gMask0, 1U, nw4, 64U);
    uint32_t base1 = pos; (void)Compact64PackGroupMask(wOff, pos, st.gMask1, 3U, nw4, 64U);
    uint32_t base2 = pos; (void)Compact64PackGroupMask(wOff, pos, st.gMask2, 5U, nw4, 64U);
    uint32_t maxLayers = (st.gCnt0 > st.gCnt1) ? st.gCnt0 : st.gCnt1;
    if (st.gCnt2 > maxLayers) maxLayers = st.gCnt2;

    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    Compact64GatherAndContract(u, wOff, UbAt<float>(0x04400U), UbAt<float>(0x05100U), pos);
    for (uint32_t L = 1U; L < maxLayers; ++L) {
        if (L < st.gCnt0) vadd(u.p1 + st.off0 * 64U, u.p1 + st.off0 * 64U, u.p1 + (base0 + (L - 1U)) * 64U, 1, 1, 1, 1, 8, 8, 8);
        if (L < st.gCnt1) vadd(u.p1 + st.off1 * 64U, u.p1 + st.off1 * 64U, u.p1 + (base1 + (L - 1U) * 3U) * 64U, 3, 1, 1, 1, 8, 8, 8);
        if (L < st.gCnt2) vadd(u.p1 + st.off2 * 64U, u.p1 + st.off2 * 64U, u.p1 + (base2 + (L - 1U) * 5U) * 64U, 5, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

static __attribute__((always_inline)) __aicore__ inline void Compact64IssueDma(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, const Params& p, uint32_t row0, uint32_t nr, uint32_t nw) {
    Load32B(UbAt<uint64_t>(0x00000U), path, p.paths * 16U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    LoadBytesB32(UbAt<float>(0x00500U), reinterpret_cast<const __gm__ float*>(a) + static_cast<uint64_t>(row0) * 3U, nr * 12U);
    LoadBytesB32(UbAt<float>(0x00800U), reinterpret_cast<const __gm__ float*>(b) + static_cast<uint64_t>(row0) * 3U, nr * 12U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    Load32B(UbAt<float>(W64C_ADDR), w, p.paths * nw * 4U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    WriteDeint3Masks(UbAt<uint64_t>(0x00300U), UbAt<uint64_t>(0x00320U), UbAt<uint64_t>(0x00340U));
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
}

static __attribute__((always_inline)) __aicore__ inline void RunSmallCompact64CleanV12(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out, const Params& p, uint32_t rowStep) {
    uint32_t bid = static_cast<uint32_t>(get_block_idx());
    uint32_t row0 = bid * rowStep;
    if (row0 >= p.rows) return;
    uint32_t nr = (p.rows - row0 > rowStep) ? rowStep : (p.rows - row0);
    uint32_t nw = p.wm * 9U, nw4 = nw * 4U;

    Small33VecUb u = MakeCompact64VecUb();
    __ubuf__ uint64_t* ploc64  = UbAt<uint64_t>(0x00000U);
    __ubuf__ uint32_t* compMsk = UbAt<uint32_t>(0x00380U);
    __ubuf__ uint32_t* wOff    = UbAt<uint32_t>(0x03A00U);
    Compact64IssueDma(a, b, w, path, p, row0, nr, nw);
    Compact64VecValidatePloc(ploc64, wOff, compMsk, p);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    Deint3PairUb(u.a0, u.a1, u.a2, u.b0, u.b1, u.b2, UbAt<float>(0x00500U), UbAt<float>(0x00800U), nr,
                 UbAt<uint64_t>(0x00300U), UbAt<uint64_t>(0x00320U), UbAt<uint64_t>(0x00340U));
    VecMask64();

    Small33GroupMasks st;
    if (!Compact64DecodeMasks(p, st)) {
        RunSmall33ScalarFallback(out, ploc64, UbAt<float>(0x00500U), UbAt<float>(0x00800U),
                                 UbAt<float>(W64C_ADDR), UbAt<float>(0x2BA00U), p, row0, nr, nw);
        return;
    }
    __ubuf__ float* finalSoa = u.p1;
    if (st.gCnt0 + st.gCnt1 * 3U + st.gCnt2 * 5U <= 48U) {
        Compact64RunSingleChunk(u, wOff, p, nw4, st);
    } else {
        RunCompact64MultiChunk(p, nw4, st.off0, st.off1, st.off2, st.gMask0, st.gMask1, st.gMask2);
        finalSoa = UbAt<float>(0x29A00U);
    }
    Small33PackOut16AndStore(finalSoa, 64U, UbAt<float>(0x2AA00U), UbAt<float>(0x2BA00U),
                             compMsk, out, row0, nr, p.width);
}

#endif  // !__DAV_C220_CUBE__ && !ASCENDC_CPU_DEBUG

}  // namespace cg_v19
