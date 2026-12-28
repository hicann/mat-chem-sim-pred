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

static __aicore__ __attribute__((always_inline)) inline void AtomicSkLoadInputAiv(
    __ubuf__ float* ubX, __gm__ const float* aGm, __gm__ const float* bGm,
    const PrivFastArgs& t, uint32_t k0, uint32_t kpLen, uint32_t curTm, uint32_t curTn, uint32_t curTk,
    uint32_t sub, bool fastAtomic)
{
    if (sub == 0u) {
        bool fastA = fastAtomic && curTm == t.M && curTk == kpLen &&
            ((t.K & 7u) == 0u) && ((k0 & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(aGm) & 31u) == 0u);
        if (fastA) {
            copy_gm_to_ubuf(ubX, const_cast<__gm__ float*>(aGm + k0), 0, static_cast<uint16_t>(t.M), static_cast<uint16_t>(kpLen >> 3), static_cast<uint16_t>((t.K - kpLen) >> 3), 0);
        } else {
            Load2DPaddedToUb(ubX, aGm + k0, t.M, kpLen, t.K, curTm, curTk);
        }
        return;
    }
    bool fastB = fastAtomic && curTk == kpLen && curTn == t.N &&
        ((t.N & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(bGm) & 31u) == 0u);
    if (fastB) {
        copy_gm_to_ubuf(ubX, const_cast<__gm__ float*>(bGm + static_cast<uint64_t>(k0) * t.N), 0, 1, static_cast<uint16_t>((kpLen * t.N) >> 3), 0, 0);
    } else {
        Load2DPaddedToUb(ubX, bGm + static_cast<uint64_t>(k0) * t.N, kpLen, t.N, t.N, curTk, curTn);
    }
}

static __aicore__ __attribute__((always_inline)) inline bool AtomicSkPrepInputAiv(
    __ubuf__ float* ubX, __ubuf__ float* ubY, __gm__ const float* aGm, __gm__ const float* bGm,
    __gm__ float* cGm, uint64_t totalCElems, const PrivFastArgs& t,
    uint32_t aivId, uint32_t totAivs, uint32_t sub,
    uint32_t k0, uint32_t kpLen, uint32_t curTm, uint32_t curTn, uint32_t curTk, bool fastAtomic)
{
    if (!fastAtomic) {
        if (kpLen > 0u) {
            AtomicSkLoadInputAiv(ubX, aGm, bGm, t, k0, kpLen, curTm, curTn, curTk, sub, false);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        return false;
    }
    uint32_t totLines = static_cast<uint32_t>(totalCElems >> 6);
    uint32_t l0 = (totLines * aivId) / totAivs, l1 = (totLines * (aivId + 1u)) / totAivs;
    if (l0 < l1) {
        vector_dup(ubY, 0.0f, static_cast<uint8_t>(l1 - l0), 1, 1, 8, 0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
    }
    if (kpLen > 0u) {
        AtomicSkLoadInputAiv(ubX, aGm, bGm, t, k0, kpLen, curTm, curTn, curTk, sub, true);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    bool zBusy = false;
    if (l0 < l1) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        copy_ubuf_to_gm(cGm + (l0 << 6), ubY, 0, 1, static_cast<uint16_t>((l1 - l0) << 3), 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        zBusy = true;
    }
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(5u);
    return zBusy;
}

static __aicore__ __attribute__((always_inline)) inline void AtomicSkSplitEmitAiv(
    __ubuf__ float* ubX, __ubuf__ half* ubH, __ubuf__ float* ubY, __ubuf__ half* ubL,
    __gm__ half* dstHi, __gm__ half* dstLo, uint32_t elems, float scale, bool needScale, bool zBusy)
{
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (needScale) {
        VecMulsF32Chunked(ubX, ubX, scale, Align64(elems));
        pipe_barrier(PIPE_V);
    }
    VecConvF322F16Chunked(ubH, ubX, Align64(elems));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(dstHi, ubH, 0, 1, static_cast<uint16_t>(elems >> 4), 0, 0);
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(0u);
    if (zBusy) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); }
    DekkerEmitLoChunkedInUb(ubL, ubX, ubH, ubY, elems, 8192u, false);
    SyncVToMte3(EVENT_ID1);
    copy_ubuf_to_gm(dstLo, ubL, 0, 1, static_cast<uint16_t>(elems >> 4), 0, 0);
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(1u);
}

static __aicore__ __attribute__((always_inline)) inline void AtomicSkRunAiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    __gm__ half* wsAhi, __gm__ half* wsAlo, __gm__ half* wsBhi, __gm__ half* wsBlo,
    __gm__ float* partBase, uint64_t totalCElems, uint64_t partStride,
    const PrivFastArgs& t, uint32_t cid, uint32_t blkNum, uint32_t k0, uint32_t kpLen,
    uint32_t curTm, uint32_t curTn, uint32_t curTk, bool fastAtomic)
{
    uint32_t sub = static_cast<uint32_t>(get_subblockid());
    uint32_t aivId = (cid << 1) | sub, totAivs = blkNum << 1;
    ResetMaskNormFull();
    __ubuf__ float* ubX = reinterpret_cast<__ubuf__ float*>(0x00000u);
    __ubuf__ half* ubH = reinterpret_cast<__ubuf__ half*>(0x10100u);
    __ubuf__ float* ubY = reinterpret_cast<__ubuf__ float*>(0x18200u);
    __ubuf__ half* ubL = reinterpret_cast<__ubuf__ half*>(0x20300u);
    bool zBusy = AtomicSkPrepInputAiv(ubX, ubY, aGm, bGm, cGm, totalCElems, t, aivId, totAivs, sub, k0, kpLen, curTm, curTn, curTk, fastAtomic);
    if (kpLen > 0u) {
        uint32_t elems = (sub == 0u) ? (curTm * curTk) : (curTk * curTn);
        bool needScale = (sub == 0u) ? ((t.flags & 4u) != 0u) : ((t.flags & 8u) != 0u);
        AtomicSkSplitEmitAiv(ubX, ubH, ubY, ubL, (sub == 0u) ? wsAhi : wsBhi, (sub == 0u) ? wsAlo : wsBlo, elems, (sub == 0u) ? t.sa : t.sb, needScale, zBusy);
    } else {
        if (zBusy) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); }
        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(0u);
        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(1u);
    }
    if (!fastAtomic) {
        SyncMte3ToMte2AndV(EVENT_ID7);
        AscendC::CrossCoreWaitFlag<2>(4u);
        ReduceSplitKFlat1D(cGm, partBase, totalCElems, partStride, t.splitK, t.sc, (t.flags & 16u) != 0u, aivId, totAivs);
    }
}

static __aicore__ __attribute__((always_inline)) inline void AtomicSkLoadTwoHalvesToL0(
    __cbuf__ half* l1A, __cbuf__ half* l1B,
    __ca__ half* l0a0, __ca__ half* l0a1, __cb__ half* l0b0, __cb__ half* l0b1,
    uint32_t curTm, uint32_t curTn, uint32_t curTk, uint32_t tkH0, uint32_t tkH1,
    event_t ev0, event_t ev1)
{
    LoadL1ToL0A(l0a0, l1A, curTm, tkH0, curTk, 0u, false);
    LoadL1ToL0B(l0b0, l1B, tkH0, curTn, curTk, curTn, 0u, 0u, false);
    set_flag(PIPE_MTE1, PIPE_M, ev0);
    if (tkH1 > 0u) {
        LoadL1ToL0A(l0a1, l1A, curTm, tkH1, curTk, 8u, false);
        LoadL1ToL0B(l0b1, l1B, tkH1, curTn, curTk, curTn, 8u, 0u, false);
        set_flag(PIPE_MTE1, PIPE_M, ev1);
    }
}

static __aicore__ __attribute__((always_inline)) inline void AtomicSkComputeAic(
    __gm__ half* wsAhi, __gm__ half* wsAlo, __gm__ half* wsBhi, __gm__ half* wsBlo,
    uint32_t curTm, uint32_t curTn, uint32_t curTk)
{
    __cbuf__ half* l1Ahi = reinterpret_cast<__cbuf__ half*>(0x00000u), *l1Alo = reinterpret_cast<__cbuf__ half*>(0x10000u);
    __cbuf__ half* l1Bhi = reinterpret_cast<__cbuf__ half*>(0x20000u), *l1Blo = reinterpret_cast<__cbuf__ half*>(0x30000u);
    __ca__ half* l0aHi[2] = {reinterpret_cast<__ca__ half*>(0x0000u), reinterpret_cast<__ca__ half*>(0x8000u)};
    __ca__ half* l0aLo[2] = {reinterpret_cast<__ca__ half*>(0x4000u), reinterpret_cast<__ca__ half*>(0xC000u)};
    __cb__ half* l0bHi[2] = {reinterpret_cast<__cb__ half*>(0x0000u), reinterpret_cast<__cb__ half*>(0x8000u)};
    __cb__ half* l0bLo[2] = {reinterpret_cast<__cb__ half*>(0x4000u), reinterpret_cast<__cb__ half*>(0xC000u)};
    __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000u);
    uint32_t tkH0 = (curTk < 128u) ? curTk : 128u, tkH1 = (curTk > 128u) ? (curTk - 128u) : 0u;
    bool nb0 = (curTm * curTn < 4096u) || (tkH0 < 64u), nb1 = (curTm * curTn < 4096u) || (tkH1 < 64u);
    LoadGmToL1Nd2Nz(l1Ahi, wsAhi, static_cast<uint16_t>(curTm), static_cast<uint16_t>(curTk), static_cast<uint16_t>(curTk), static_cast<uint16_t>(curTm));
    LoadGmToL1Nd2Nz(l1Bhi, wsBhi, static_cast<uint16_t>(curTk), static_cast<uint16_t>(curTn), static_cast<uint16_t>(curTn), static_cast<uint16_t>(curTk));
    SyncMte2ToMte1(EVENT_ID0);
    AtomicSkLoadTwoHalvesToL0(l1Ahi, l1Bhi, l0aHi[0], l0aHi[1], l0bHi[0], l0bHi[1], curTm, curTn, curTk, tkH0, tkH1, EVENT_ID0, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(l0c, l0aHi[0], l0bHi[0], static_cast<uint16_t>(curTm), static_cast<uint16_t>(tkH0), static_cast<uint16_t>(curTn), 0, false, false, true);
    if (nb0) { pipe_barrier(PIPE_M); }
    if (tkH1 > 0u) {
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        mad(l0c, l0aHi[1], l0bHi[1], static_cast<uint16_t>(curTm), static_cast<uint16_t>(tkH1), static_cast<uint16_t>(curTn), 0, false, false, false);
        if (nb1) { pipe_barrier(PIPE_M); }
    }
    AscendC::CrossCoreWaitFlag<2>(1u);
    LoadGmToL1Nd2Nz(l1Alo, wsAlo, static_cast<uint16_t>(curTm), static_cast<uint16_t>(curTk), static_cast<uint16_t>(curTk), static_cast<uint16_t>(curTm));
    LoadGmToL1Nd2Nz(l1Blo, wsBlo, static_cast<uint16_t>(curTk), static_cast<uint16_t>(curTn), static_cast<uint16_t>(curTn), static_cast<uint16_t>(curTk));
    SyncMte2ToMte1(EVENT_ID2);
    AtomicSkLoadTwoHalvesToL0(l1Alo, l1Blo, l0aLo[0], l0aLo[1], l0bLo[0], l0bLo[1], curTm, curTn, curTk, tkH0, tkH1, EVENT_ID2, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    CubeDekker2CrossMad(l0c, l0aHi[0], l0aLo[0], l0bHi[0], l0bLo[0], static_cast<uint16_t>(curTm), static_cast<uint16_t>(tkH0), static_cast<uint16_t>(curTn), false, nb0, nb0);
    if (tkH1 > 0u) {
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
        CubeDekker2CrossMad(l0c, l0aHi[1], l0aLo[1], l0bHi[1], l0bLo[1], static_cast<uint16_t>(curTm), static_cast<uint16_t>(tkH1), static_cast<uint16_t>(curTn), false, nb1, nb1);
    }
}

static __aicore__ __attribute__((always_inline)) inline void AtomicSkRunAic(
    __gm__ float* cGm, __gm__ half* wsAhi, __gm__ half* wsAlo, __gm__ half* wsBhi, __gm__ half* wsBlo,
    __gm__ float* partBase, uint64_t partStride, const PrivFastArgs& t,
    uint32_t cid, uint32_t blkNum, uint32_t kpLen, uint32_t curTm, uint32_t curTn, uint32_t curTk, bool fastAtomic)
{
    set_nd_para(1ULL);
    set_atomic_none();
    pipe_barrier(PIPE_FIX);
    if (fastAtomic) {
        AscendC::CrossCoreWaitFlag<2>(5u);
        if (blkNum > 1u) { AscendC::CrossCoreSetFlag<0, PIPE_MTE2>(3u); }
    }
    AscendC::CrossCoreWaitFlag<2>(0u);
    if (kpLen > 0u) {
        AtomicSkComputeAic(wsAhi, wsAlo, wsBhi, wsBlo, curTm, curTn, curTk);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID6);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID6);
        if (fastAtomic) {
            if (blkNum > 1u) { AscendC::CrossCoreWaitFlag<0>(3u); }
            set_atomic_f32(); set_atomic_add(); pipe_barrier(PIPE_FIX);
            copy_matrix_cc_to_gm(cGm, reinterpret_cast<__cc__ float*>(0x00000u), 0, static_cast<uint16_t>(t.N), static_cast<uint16_t>(t.M), t.N, static_cast<uint16_t>(curTm), 0, QuantMode_t::NoQuant, 0, false, true);
            pipe_barrier(PIPE_FIX); set_atomic_none();
        } else {
            copy_matrix_cc_to_gm(partBase + static_cast<uint64_t>(cid) * partStride, reinterpret_cast<__cc__ float*>(0x00000u), 0, static_cast<uint16_t>(t.N), static_cast<uint16_t>(t.M), t.N, static_cast<uint16_t>(curTm), 0, QuantMode_t::NoQuant, 0, false, true);
        }
    } else {
        AscendC::CrossCoreWaitFlag<2>(1u);
        if (fastAtomic && blkNum > 1u) { AscendC::CrossCoreWaitFlag<0>(3u); }
    }
    if (!fastAtomic) {
        if (blkNum > 1u) { AscendC::CrossCoreSetFlag<0, PIPE_FIX>(3u); AscendC::CrossCoreWaitFlag<0>(3u); }
        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(4u);
    }
}

__aicore__ __attribute__((always_inline)) inline void RunAtomicSkEhi(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    __gm__ uint8_t* wsBase, const PrivFastArgs& t)
{
    PreloadIcache(6);
    uint32_t cid = static_cast<uint32_t>(get_block_idx()), blkNum = static_cast<uint32_t>(get_block_num());
    bool fastAtomic = (t.flags & 32768u) != 0u;
    uint32_t k0 = 0u, kpLen = 0u;
    CalcStrip16(t.K, t.splitK, cid, k0, kpLen);
    uint32_t curTm = Align16(t.M), curTn = Align16(t.N), curTk = Align16(kpLen);
    uint64_t aPl = Align512(static_cast<uint64_t>(curTm) * curTk * 2ULL);
    uint64_t bPl = Align512(static_cast<uint64_t>(curTk) * curTn * 2ULL);
    __gm__ uint8_t* myWs = wsBase + static_cast<uint64_t>(cid) * t.wsClusterBytes;
    __gm__ half* wsAhi = reinterpret_cast<__gm__ half*>(myWs), *wsAlo = reinterpret_cast<__gm__ half*>(myWs + aPl);
    __gm__ half* wsBhi = reinterpret_cast<__gm__ half*>(myWs + 2ULL * aPl), *wsBlo = reinterpret_cast<__gm__ half*>(myWs + 2ULL * aPl + bPl);
    uint64_t totalCElems = static_cast<uint64_t>(t.M) * t.N, partStride = Align128(totalCElems);
    __gm__ float* partBase = reinterpret_cast<__gm__ float*>(wsBase + static_cast<uint64_t>(blkNum) * t.wsClusterBytes);
    if ASCEND_IS_AIV {
        AtomicSkRunAiv(aGm, bGm, cGm, wsAhi, wsAlo, wsBhi, wsBlo, partBase, totalCElems, partStride, t, cid, blkNum, k0, kpLen, curTm, curTn, curTk, fastAtomic);
    }
    if ASCEND_IS_AIC {
        AtomicSkRunAic(cGm, wsAhi, wsAlo, wsBhi, wsBlo, partBase, partStride, t, cid, blkNum, kpLen, curTm, curTn, curTk, fastAtomic);
    }
}

}  // namespace sgemm_v10
