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

#include "sgemm_fp16_cube_l0_ops.h"
#include "sgemm_fp16_cube_reduce_ops.h"

namespace sgemm_v10 {

static __aicore__ __attribute__((always_inline)) inline void PrivK64LoadSliceAiv(
    __ubuf__ float* ubXS, const __gm__ float* aBase, const __gm__ float* bBase,
    uint32_t mr, uint32_t nr, uint32_t N, uint32_t kOff, uint32_t elems,
    uint16_t aGap, uint16_t bGap, bool bContig, uint32_t sub, event_t ev)
{
    if (sub == 0u) {
        copy_gm_to_ubuf(ubXS, const_cast<__gm__ float*>(aBase + kOff), 0, static_cast<uint16_t>(mr), 8u, aGap, 0);
    } else {
        const __gm__ float* bPtr = bBase + static_cast<uint64_t>(kOff) * N;
        if (bContig) {
            copy_gm_to_ubuf(ubXS, const_cast<__gm__ float*>(bPtr), 0, 1, static_cast<uint16_t>(elems >> 3), 0, 0);
        } else {
            copy_gm_to_ubuf(ubXS, const_cast<__gm__ float*>(bPtr), 0, 64u, static_cast<uint16_t>(nr >> 3), bGap, 0);
        }
    }
    set_flag(PIPE_MTE2, PIPE_V, ev);
}

static __aicore__ __attribute__((always_inline)) inline void PrivK64EmitSliceAiv(
    __ubuf__ float* ubXS, __ubuf__ half* ubHS, __ubuf__ half* ubLS, __ubuf__ float* ubY,
    __gm__ uint8_t* sp, uint64_t aPl, uint64_t bPl, uint32_t sub,
    uint8_t reps, uint16_t halfBlks, float sv, bool needS, uint32_t sl, uint32_t nSl,
    event_t evInC, event_t evHC, event_t evLC)
{
    wait_flag(PIPE_MTE2, PIPE_V, evInC);
    if (needS) {
        vmuls(ubXS, ubXS, sv, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (sl >= 2u) { wait_flag(PIPE_MTE3, PIPE_V, evHC); }
    vconv_f322f16(ubHS, ubXS, reps, 1, 1, 4, 8);
    set_flag(PIPE_V, PIPE_MTE3, evHC);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_MTE3, evHC);
    __gm__ half* dstH = (sub == 0u) ? reinterpret_cast<__gm__ half*>(sp) : reinterpret_cast<__gm__ half*>(sp + 2ULL * aPl);
    __gm__ half* dstL = (sub == 0u) ? reinterpret_cast<__gm__ half*>(sp + aPl) : reinterpret_cast<__gm__ half*>(sp + 2ULL * aPl + bPl);
    copy_ubuf_to_gm(dstH, ubHS, 0, 1, halfBlks, 0, 0);
    if (sl + 2u < nSl) { set_flag(PIPE_MTE3, PIPE_V, evHC); }
    if (sl == 0u) { AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(0u); }
    vconv_f162f32(ubY, ubHS, reps, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vsub(ubY, ubXS, ubY, reps, 1, 1, 1, 8, 8, 8);
    if (sl + 2u < nSl) { set_flag(PIPE_V, PIPE_MTE2, evInC); }
    pipe_barrier(PIPE_V);
    if (sl >= 2u) { wait_flag(PIPE_MTE3, PIPE_V, evLC); }
    vconv_f322f16(ubLS, ubY, reps, 1, 1, 4, 8);
    SyncVToMte3(evLC);
    copy_ubuf_to_gm(dstL, ubLS, 0, 1, halfBlks, 0, 0);
    if (sl + 2u < nSl) { set_flag(PIPE_MTE3, PIPE_V, evLC); }
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(1u + sl);
}

__aicore__ __attribute__((always_inline)) inline void RunPrivK64DbAiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    __gm__ uint8_t* wsBase, const PrivFastArgs& t)
{
    PreloadIcache(6);
    ResetMaskNormFull();
    uint32_t cid = static_cast<uint32_t>(get_block_idx()), sub = static_cast<uint32_t>(get_subblockid());
    PrivTileCoord c = DecodePrivTile(cid, t);
    uint32_t nSl = t.K >> 6;
    uint64_t aPl = Align512(static_cast<uint64_t>(c.mr) * 64ULL * 2ULL);
    uint64_t bPl = Align512(64ULL * static_cast<uint64_t>(c.nr) * 2ULL);
    uint64_t slotB = 2ULL * (aPl + bPl);
    __gm__ uint8_t* myWs = wsBase + static_cast<uint64_t>(cid) * t.wsClusterBytes;
    const __gm__ float* aBase = aGm + (static_cast<uint64_t>(c.b) * t.M + c.m0) * t.K;
    const __gm__ float* bBase = bGm + static_cast<uint64_t>(c.b) * t.K * t.N + c.n0;
    __ubuf__ float* ubX[2] = {reinterpret_cast<__ubuf__ float*>(0x00000u), reinterpret_cast<__ubuf__ float*>(0x08000u)};
    __ubuf__ half* ubH[2] = {reinterpret_cast<__ubuf__ half*>(0x10000u), reinterpret_cast<__ubuf__ half*>(0x14000u)};
    __ubuf__ half* ubL[2] = {reinterpret_cast<__ubuf__ half*>(0x18000u), reinterpret_cast<__ubuf__ half*>(0x1C000u)};
    __ubuf__ float* ubY = reinterpret_cast<__ubuf__ float*>(0x20000u);
    uint32_t elems = (sub == 0u) ? (c.mr << 6) : (c.nr << 6);
    uint8_t reps = static_cast<uint8_t>(elems >> 6);
    uint16_t halfBlks = static_cast<uint16_t>(elems >> 4);
    bool needS = (sub == 0u) ? ((t.flags & 4u) != 0u) : ((t.flags & 8u) != 0u);
    float sv = (sub == 0u) ? t.sa : t.sb;
    uint16_t aGap = static_cast<uint16_t>((t.K - 64u) >> 3), bGap = static_cast<uint16_t>((t.N - c.nr) >> 3);
    bool bContig = (c.nr == t.N);
    PrivK64LoadSliceAiv(ubX[0], aBase, bBase, c.mr, c.nr, t.N, 0u, elems, aGap, bGap, bContig, sub, EVENT_ID0);
    for (uint32_t sl = 0u; sl < nSl; ++sl) {
        uint32_t s = sl & 1u, nsB = s ^ 1u;
        event_t evInC = s ? EVENT_ID1 : EVENT_ID0, evInN = nsB ? EVENT_ID1 : EVENT_ID0;
        if (sl + 1u < nSl) {
            if (sl >= 1u) { wait_flag(PIPE_V, PIPE_MTE2, evInN); }
            PrivK64LoadSliceAiv(ubX[nsB], aBase, bBase, c.mr, c.nr, t.N, (sl + 1u) << 6, elems, aGap, bGap, bContig, sub, evInN);
        }
        PrivK64EmitSliceAiv(ubX[s], ubH[s], ubL[s], ubY, myWs + static_cast<uint64_t>(sl) * slotB, aPl, bPl, sub, reps, halfBlks, sv, needS, sl, nSl, evInC, s ? EVENT_ID3 : EVENT_ID2, s ? EVENT_ID5 : EVENT_ID4);
    }
    if ((t.flags & 16u) != 0u) {
        __gm__ float* cTile = cGm + (static_cast<uint64_t>(c.b) * t.M + c.m0) * t.N + c.n0;
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        AscendC::CrossCoreWaitFlag<2>(5u);
        RescaleTileFast(ubX[0], cTile, c.mr, c.nr, t.N, t.sc, sub, EVENT_ID6);
    }
}

static __aicore__ __attribute__((always_inline)) inline void PrivK64Slice0Aic(
    __gm__ uint8_t* myWs, uint64_t aPl, uint64_t bPl, uint32_t mr, uint32_t nr, uint32_t nBlks, uint32_t nSl)
{
    __cbuf__ half* l1Ahi0 = reinterpret_cast<__cbuf__ half*>(0x00000u), *l1Alo0 = reinterpret_cast<__cbuf__ half*>(0x04000u);
    __cbuf__ half* l1Bhi0 = reinterpret_cast<__cbuf__ half*>(0x08000u), *l1Blo0 = reinterpret_cast<__cbuf__ half*>(0x0C000u);
    __ca__ half* l0aH0 = reinterpret_cast<__ca__ half*>(0x0000u), *l0aL0 = reinterpret_cast<__ca__ half*>(0x4000u);
    __cb__ half* l0bH0 = reinterpret_cast<__cb__ half*>(0x0000u), *l0bL0 = reinterpret_cast<__cb__ half*>(0x4000u);
    __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000u);
    AscendC::CrossCoreWaitFlag<2>(0u);
    LoadGmToL1Nd2Nz(l1Ahi0, reinterpret_cast<__gm__ half*>(myWs), static_cast<uint16_t>(mr), 64u, 64u, static_cast<uint16_t>(mr));
    LoadGmToL1Nd2Nz(l1Bhi0, reinterpret_cast<__gm__ half*>(myWs + 2ULL * aPl), 64u, static_cast<uint16_t>(nr), static_cast<uint16_t>(nr), 64u);
    SyncMte2ToMte1(EVENT_ID0);
    LoadL0AFast(l0aH0, l1Ahi0, mr, 4u, 0u);
    LoadL0BFast(l0bH0, l1Bhi0, 4u, nBlks, 4u, 0u, 0u);
    SyncMte1ToM(EVENT_ID0);
    mad(l0c, l0aH0, l0bH0, static_cast<uint16_t>(mr), 64u, static_cast<uint16_t>(nr), 0, false, false, true);
    AscendC::CrossCoreWaitFlag<2>(1u);
    LoadGmToL1Nd2Nz(l1Alo0, reinterpret_cast<__gm__ half*>(myWs + aPl), static_cast<uint16_t>(mr), 64u, 64u, static_cast<uint16_t>(mr));
    LoadGmToL1Nd2Nz(l1Blo0, reinterpret_cast<__gm__ half*>(myWs + 2ULL * aPl + bPl), 64u, static_cast<uint16_t>(nr), static_cast<uint16_t>(nr), 64u);
    SyncMte2ToMte1(EVENT_ID1);
    LoadL0AFast(l0aL0, l1Alo0, mr, 4u, 0u);
    LoadL0BFast(l0bL0, l1Blo0, 4u, nBlks, 4u, 0u, 0u);
    if (nSl > 2u) { set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0); }
    SyncMte1ToM(EVENT_ID1);
    CubeDekker2CrossMad(l0c, l0aH0, l0aL0, l0bH0, l0bL0, static_cast<uint16_t>(mr), 64u, static_cast<uint16_t>(nr), false, false, false);
    if (nSl > 2u) { set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0); }
}

__aicore__ __attribute__((always_inline)) inline void RunPrivK64DbAic(
    __gm__ float* cGm, __gm__ uint8_t* wsBase, const PrivFastArgs& t)
{
    PreloadIcache(6);
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    PrivTileCoord c = DecodePrivTile(cid, t);
    uint32_t nSl = t.K >> 6, nBlks = c.nr >> 4;
    uint64_t aPl = Align512(static_cast<uint64_t>(c.mr) * 64ULL * 2ULL);
    uint64_t bPl = Align512(64ULL * static_cast<uint64_t>(c.nr) * 2ULL);
    uint64_t slotB = 2ULL * (aPl + bPl);
    __gm__ uint8_t* myWs = wsBase + static_cast<uint64_t>(cid) * t.wsClusterBytes;
    __gm__ float* cTile = cGm + (static_cast<uint64_t>(c.b) * t.M + c.m0) * t.N + c.n0;
    __cbuf__ half* l1Ahi[2] = {reinterpret_cast<__cbuf__ half*>(0x00000u), reinterpret_cast<__cbuf__ half*>(0x10000u)};
    __cbuf__ half* l1Alo[2] = {reinterpret_cast<__cbuf__ half*>(0x04000u), reinterpret_cast<__cbuf__ half*>(0x14000u)};
    __cbuf__ half* l1Bhi[2] = {reinterpret_cast<__cbuf__ half*>(0x08000u), reinterpret_cast<__cbuf__ half*>(0x18000u)};
    __cbuf__ half* l1Blo[2] = {reinterpret_cast<__cbuf__ half*>(0x0C000u), reinterpret_cast<__cbuf__ half*>(0x1C000u)};
    __ca__ half* l0aH[2] = {reinterpret_cast<__ca__ half*>(0x0000u), reinterpret_cast<__ca__ half*>(0x8000u)};
    __ca__ half* l0aL[2] = {reinterpret_cast<__ca__ half*>(0x4000u), reinterpret_cast<__ca__ half*>(0xC000u)};
    __cb__ half* l0bH[2] = {reinterpret_cast<__cb__ half*>(0x0000u), reinterpret_cast<__cb__ half*>(0x8000u)};
    __cb__ half* l0bL[2] = {reinterpret_cast<__cb__ half*>(0x4000u), reinterpret_cast<__cb__ half*>(0xC000u)};
    __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000u);
    set_nd_para(1ULL);
    set_atomic_none();
    PrivK64Slice0Aic(myWs, aPl, bPl, c.mr, c.nr, nBlks, nSl);
    for (uint32_t sl = 1u; sl < nSl; ++sl) {
        uint32_t s = sl & 1u;
        event_t ev = s ? EVENT_ID3 : EVENT_ID2, evBack = s ? EVENT_ID1 : EVENT_ID0;
        AscendC::CrossCoreWaitFlag<2>(1u + sl);
        if (sl >= 2u) { wait_flag(PIPE_MTE1, PIPE_MTE2, evBack); }
        __gm__ uint8_t* sp = myWs + static_cast<uint64_t>(sl) * slotB;
        LoadGmPairToL1Nd2Nz(l1Ahi[s], l1Alo[s], reinterpret_cast<__gm__ half*>(sp), reinterpret_cast<__gm__ half*>(sp + aPl), static_cast<uint16_t>(c.mr), 64u, 64u, static_cast<uint16_t>(c.mr));
        LoadGmPairToL1Nd2Nz(l1Bhi[s], l1Blo[s], reinterpret_cast<__gm__ half*>(sp + 2ULL * aPl), reinterpret_cast<__gm__ half*>(sp + 2ULL * aPl + bPl), 64u, static_cast<uint16_t>(c.nr), static_cast<uint16_t>(c.nr), 64u);
        SyncMte2ToMte1(ev);
        if (sl >= 2u) { wait_flag(PIPE_M, PIPE_MTE1, evBack); }
        LoadL0AFast(l0aH[s], l1Ahi[s], c.mr, 4u, 0u); LoadL0AFast(l0aL[s], l1Alo[s], c.mr, 4u, 0u);
        LoadL0BFast(l0bH[s], l1Bhi[s], 4u, nBlks, 4u, 0u, 0u); LoadL0BFast(l0bL[s], l1Blo[s], 4u, nBlks, 4u, 0u, 0u);
        if (sl + 2u < nSl) { set_flag(PIPE_MTE1, PIPE_MTE2, evBack); }
        SyncMte1ToM(ev);
        CubeDekker3MadHiFirst(l0c, l0aH[s], l0aL[s], l0bH[s], l0bL[s], static_cast<uint16_t>(c.mr), 64u, static_cast<uint16_t>(c.nr), false, false);
        if (sl + 2u < nSl) { set_flag(PIPE_M, PIPE_MTE1, evBack); }
    }
    CubeFlushL0cToGm(cTile, l0c, c.mr, c.nr, t.N, c.mr, EVENT_ID6);
    if ((t.flags & 16u) != 0u) { AscendC::CrossCoreSetFlag<2, PIPE_FIX>(5u); }
}

}  // namespace sgemm_v10
