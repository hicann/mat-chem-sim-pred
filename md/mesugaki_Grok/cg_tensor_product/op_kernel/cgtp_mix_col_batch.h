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

#include "cgtp_mix_col_fast77.h"

namespace cg_v19 {

#if !defined(__DAV_C220_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

static __attribute__((always_inline)) __aicore__ inline void ReleaseAbSlotFlag(
    bool releaseAbSlot, uint32_t abSlot) {
    if (!releaseAbSlot) return;
    if (abSlot == 0U) set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
    else              set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
}

static __attribute__((always_inline)) __aicore__ inline void TransposeABPhase2(
    __ubuf__ float* aSoa, __ubuf__ float* bSoa, __ubuf__ float* aInBuf, __ubuf__ float* bInBuf,
    uint32_t packMode, bool releaseAbSlot, uint32_t abSlot) {
    if (packMode == 2U) {
        SetupVnchw16x8(aSoa, aInBuf, 0U, 8U, 64U); scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
        SetupVnchw16x8(bSoa, bInBuf, 0U, 8U, 64U); scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
        ReleaseAbSlotFlag(releaseAbSlot, abSlot);
        pipe_barrier(PIPE_V);
        VecMaskN(16U);
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(aSoa + 16U), reinterpret_cast<__ubuf__ uint32_t*>(aSoa), 7, 1, 1, 8, 8);
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(aSoa + 32U), reinterpret_cast<__ubuf__ uint32_t*>(aSoa), 7, 1, 1, 8, 8);
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(aSoa + 48U), reinterpret_cast<__ubuf__ uint32_t*>(aSoa), 7, 1, 1, 8, 8);
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(bSoa + 16U), reinterpret_cast<__ubuf__ uint32_t*>(bSoa), 7, 1, 1, 8, 8);
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(bSoa + 32U), reinterpret_cast<__ubuf__ uint32_t*>(bSoa), 7, 1, 1, 8, 8);
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(bSoa + 48U), reinterpret_cast<__ubuf__ uint32_t*>(bSoa), 7, 1, 1, 8, 8);
        VecMask64();
        pipe_barrier(PIPE_V);
        return;
    }
    if (packMode == 1U) {
        #pragma unroll
        for (uint32_t rg = 0U; rg < 2U; ++rg) { SetupVnchw16x8(aSoa, aInBuf, rg << 4, 8U, 64U); scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0); }
        #pragma unroll
        for (uint32_t rg = 0U; rg < 2U; ++rg) { SetupVnchw16x8(bSoa, bInBuf, rg << 4, 8U, 64U); scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0); }
        ReleaseAbSlotFlag(releaseAbSlot, abSlot);
        pipe_barrier(PIPE_V);
        VecMaskN(32U);
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(aSoa + 32U), reinterpret_cast<__ubuf__ uint32_t*>(aSoa), 7, 1, 1, 8, 8);
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(bSoa + 32U), reinterpret_cast<__ubuf__ uint32_t*>(bSoa), 7, 1, 1, 8, 8);
        VecMask64();
        pipe_barrier(PIPE_V);
        return;
    }
    Transpose64x8To8x64(aSoa, aInBuf);
    Transpose64x8To8x64(bSoa, bInBuf);
    ReleaseAbSlotFlag(releaseAbSlot, abSlot);
}

static __attribute__((always_inline)) __aicore__ inline void BuildWOff0OneChunk77(
    __ubuf__ uint32_t* dst, uint32_t pi0, uint32_t chunkLen, uint32_t sentW) {
    uint32_t pos = 0U;
    for (uint32_t tp = 0U; tp < 3U; ++tp) {
        uint32_t pi = pi0 + tp;
        if (pi < chunkLen) {
            uint32_t pByte = pi * 256U;
            for (uint32_t c = 0U; c < 7U; ++c) dst[pos + c] = pByte + c * 28U;
            pos += 7U;
        } else {
            for (uint32_t c = 0U; c < 7U; ++c) dst[pos++] = sentW;
        }
    }
    dst[21U] = sentW; dst[22U] = sentW; dst[23U] = sentW;
}

static __attribute__((always_inline)) __aicore__ inline void BuildWOff0OneChunkGen(
    __ubuf__ uint32_t* dst, uint32_t pi0, uint32_t chunkLen, uint32_t ca, uint32_t cb, uint32_t sentW) {
    uint32_t pos = 0U;
    for (uint32_t tp = 0U; tp < 3U; ++tp) {
        uint32_t pi = pi0 + tp;
        if (pi < chunkLen) {
            uint32_t pByte = pi * 256U;
            for (uint32_t c = 0U; c < ca; ++c) dst[pos++] = pByte + c * cb * 4U;
        } else {
            for (uint32_t c = 0U; c < ca; ++c) dst[pos++] = sentW;
        }
    }
    for (; pos < 24U; ++pos) dst[pos] = sentW;
}

static __attribute__((always_inline)) __aicore__ inline void BuildWOff0Fast(
    __ubuf__ uint32_t* wOff0, uint32_t chunkLen, uint32_t nP3, uint32_t ca, uint32_t cb, uint32_t sentW) {
    if (ca == 7U && cb == 7U) {
        for (uint32_t ch = 0U; ch < nP3; ++ch) BuildWOff0OneChunk77(wOff0 + ch * 24U, ch * 3U, chunkLen, sentW);
    } else {
        for (uint32_t ch = 0U; ch < nP3; ++ch) BuildWOff0OneChunkGen(wOff0 + ch * 24U, ch * 3U, chunkLen, ca, cb, sentW);
    }
}

static __attribute__((always_inline)) __aicore__ inline void ColBatchMaybePrefetchNext(
    const Params& p, const BatchArgs& ba, bool& nextPrefetched) {
    if ((ba.flags & 4U) == 0U || nextPrefetched) return;
    if ((ba.flags & 8U) != 0U) {
        if (ba.nextAbSlot == 0U) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
        else                     wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
    }
    PrefetchABBatch(p, ba.aGm, ba.bGm, ba.nextABuf, ba.nextBBuf, ba.nextRowBatch, ba.nextCnt, ba.nextAbSlot);
    nextPrefetched = true;
}

static __attribute__((always_inline)) __aicore__ inline void ColBatchEmptyGroup(
    const Params& p, const BatchArgs& ba) {
    if (ba.abSlot == 0U) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    else                 wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
    ReleaseAbSlotFlag((ba.flags & 2U) != 0U, ba.abSlot);
    bool dummyPref = false;
    ColBatchMaybePrefetchNext(p, ba, dummyPref);
}

static __attribute__((always_inline)) __aicore__ inline void ColBatchIssueWChunkDma(
    const Params& p, const __gm__ float* wGm, __ubuf__ float* wRaw,
    const __ubuf__ uint32_t* gp, uint32_t chunkLen, uint32_t mo, uint32_t K) {
    uint32_t kBytes = K * 4U;
    for (uint32_t pi = 0U; pi < chunkLen; ++pi) {
        LoadBytesB32(wRaw + pi * 64U, wGm + (static_cast<uint64_t>(gp[pi]) * p.wm + mo) * K, kBytes);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
}

static __attribute__((always_inline)) __aicore__ inline void ColBatchPrepABSplit(
    const Params& p, __ubuf__ float* aSoa, __ubuf__ float* bSoa,
    __ubuf__ float* scr_p, bool isT2) {
    uint32_t cb46 = (p.cb > 4U) ? (p.cb - 4U) : 0U;
    uint32_t ca46 = (p.ca > 4U) ? (p.ca - 4U) : 0U;
    __ubuf__ float* spScr = scr_p + 3072U;
    VecMask64();
    if (ca46 > 0U) {
        __ubuf__ float* a46_6 = UbAt<float>(SB_A46_6);
        for (uint32_t c = 0U; c < ca46; ++c) {
            vcopy(reinterpret_cast<__ubuf__ uint32_t*>(a46_6 + c * 384U),
                  reinterpret_cast<__ubuf__ uint32_t*>(aSoa + (4U + c) * 64U), 6, 1, 1, 8, 0);
        }
    }
    if (isT2 && cb46 > 0U) {
        SplitVecRaw(bSoa + 4U * 64U, UbAt<float>(SB_BH46), UbAt<float>(SB_BL46),
                    spScr, spScr + 3U * 64U, static_cast<uint8_t>(cb46));
    }
    if (isT2 && ca46 > 0U) {
        SplitVecRaw(aSoa + 4U * 64U, spScr + 6U * 64U, spScr + 9U * 64U,
                    spScr, spScr + 3U * 64U, static_cast<uint8_t>(ca46));
        __ubuf__ float* ah46_6 = UbAt<float>(SB_AH46_6), *al46_6 = UbAt<float>(SB_AL46_6);
        for (uint32_t c = 0U; c < ca46; ++c) {
            vcopy(reinterpret_cast<__ubuf__ uint32_t*>(ah46_6 + c * 384U),
                  reinterpret_cast<__ubuf__ uint32_t*>(spScr + (6U + c) * 64U), 6, 1, 1, 8, 0);
            vcopy(reinterpret_cast<__ubuf__ uint32_t*>(al46_6 + c * 384U),
                  reinterpret_cast<__ubuf__ uint32_t*>(spScr + (9U + c) * 64U), 6, 1, 1, 8, 0);
        }
        pipe_barrier(PIPE_V);
    }
}

static __attribute__((always_inline)) __aicore__ inline void ColBatchSplitW46(
    const Params& p, __ubuf__ float* scr_p, __ubuf__ float* wFlat, __ubuf__ float* whFlat,
    __ubuf__ float* wlFlat, uint32_t fullG, uint32_t remG, uint32_t wStride, bool isT2) {
    uint32_t cb46 = (p.cb > 4U) ? (p.cb - 4U) : 0U;
    if (!isT2 || cb46 == 0U) return;
    for (uint32_t k = 0U; k < cb46; ++k) {
        if (fullG > 0U) {
            VecMask64();
            SplitVecRaw(wFlat + (4U + k) * wStride, whFlat + k * wStride, wlFlat + k * wStride,
                        scr_p, scr_p + 4U * 64U, static_cast<uint8_t>(fullG));
        }
        if (remG > 0U) {
            VecMaskN(remG);
            uint32_t off = fullG << 6;
            SplitVecRaw(wFlat + (4U + k) * wStride + off, whFlat + k * wStride + off,
                        wlFlat + k * wStride + off, scr_p, scr_p + 4U * 64U, 1);
            VecMask64();
        }
    }
}

static __attribute__((always_inline)) __aicore__ inline void ColBatchGatherAndSplitW(
    const Params& p, __ubuf__ uint32_t* wOff0, __ubuf__ float* scr_p,
    __ubuf__ float* wFlat, __ubuf__ float* whFlat, __ubuf__ float* wlFlat,
    uint32_t totalW, uint32_t wStride, bool isT2) {
    uint32_t fullG = totalW >> 6, remG = totalW & 63U;
    uint8_t gR = static_cast<uint8_t>((totalW + 63U) >> 6);
    __ubuf__ uint32_t* wOffAll = reinterpret_cast<__ubuf__ uint32_t*>(scr_p + 2304U);
    VecMask64();
    for (uint32_t k = 1U; k < p.cb; ++k) {
        vadds(reinterpret_cast<__ubuf__ int32_t*>(wOffAll + (k - 1U) * 256U),
              reinterpret_cast<__ubuf__ int32_t*>(wOff0), static_cast<int32_t>(k * 4U), gR, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    if (fullG > 0U) {
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(wFlat), wOff0, SB_SCR, 8, static_cast<uint8_t>(fullG));
        for (uint32_t k = 1U; k < p.cb; ++k) {
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(wFlat + k * wStride),
                    wOffAll + (k - 1U) * 256U, SB_SCR, 8, static_cast<uint8_t>(fullG));
        }
    }
    if (remG > 0U) {
        VecMaskN(remG);
        uint32_t off = fullG << 6;
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(wFlat + off), wOff0 + off, SB_SCR, 8, 1);
        for (uint32_t k = 1U; k < p.cb; ++k) {
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(wFlat + k * wStride + off),
                    wOffAll + (k - 1U) * 256U + off, SB_SCR, 8, 1);
        }
    }
    VecMask64();
    pipe_barrier(PIPE_V);
    ColBatchSplitW46(p, scr_p, wFlat, whFlat, wlFlat, fullG, remG, wStride, isT2);
}

static __attribute__((always_inline)) __aicore__ inline void ColBatchLoadWChunk(
    const Params& p, const BatchArgs& ba, const __ubuf__ uint32_t* gp, uint32_t cs, uint32_t gcnt,
    uint32_t chunkLen, uint32_t mo, uint32_t K, uint32_t wStride,
    __ubuf__ float* wFlat, __ubuf__ float* whFlat, __ubuf__ float* wlFlat,
    bool wPreIssued, bool& nextPrefetched) {
    __ubuf__ float* scr_p = UbAt<float>(SB_SCR);
    uint32_t nP3 = (chunkLen + 2U) / 3U;
    bool usePreWOff = (ba.maxChunk == 27U);
    __ubuf__ uint32_t* wOff0 = usePreWOff ? UbAt<uint32_t>(SB_WOFF0_PH2)
                                          : reinterpret_cast<__ubuf__ uint32_t*>(scr_p + 2048U);
    if (cs == 0U && wPreIssued) {
        if (cs + ba.maxChunk >= gcnt) ColBatchMaybePrefetchNext(p, ba, nextPrefetched);
        if (!usePreWOff) wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    } else {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        if (!usePreWOff) { set_flag(PIPE_V, PIPE_S, EVENT_ID3); wait_flag(PIPE_V, PIPE_S, EVENT_ID3); }
        ColBatchIssueWChunkDma(p, ba.wGm, scr_p, gp, chunkLen, mo, K);
        if (cs + ba.maxChunk >= gcnt) ColBatchMaybePrefetchNext(p, ba, nextPrefetched);
        if (!usePreWOff) {
            for (uint32_t z = 0U; z < 8U; ++z) scr_p[27U * 64U + z] = 0.0f;
            BuildWOff0Fast(wOff0, chunkLen, nP3, p.ca, p.cb, 27U * 64U * 4U);
            set_flag(PIPE_S, PIPE_V, EVENT_ID3); wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
        }
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    }
    if (usePreWOff) {
        VecMask64();
        uint32_t padSlots = nP3 * 3U - chunkLen;
        if (padSlots > 0U) vector_dup(scr_p + chunkLen * 64U, 0.0f, static_cast<uint8_t>(padSlots), 1, 1, 8, 0);
        vector_dup(scr_p + 27U * 64U, 0.0f, 1, 1, 1, 8, 0);
    }
    ColBatchGatherAndSplitW(p, wOff0, scr_p, wFlat, whFlat, wlFlat, nP3 * 24U, wStride, (ba.flags & 1U) != 0U);
}

static __attribute__((always_inline)) __aicore__ inline void ColBatchStoreFix4x(
    __gm__ float* outGm, __ubuf__ float* fix_p, const __ubuf__ uint32_t* rowBatch,
    uint32_t cnt, uint32_t width, uint32_t o) {
    uint32_t si = 0U;
    for (; si + 4U <= cnt; si += 4U) {
        uint64_t o0 = static_cast<uint64_t>(rowBatch[si + 0U]) * width + o;
        uint64_t o1 = static_cast<uint64_t>(rowBatch[si + 1U]) * width + o;
        uint64_t o2 = static_cast<uint64_t>(rowBatch[si + 2U]) * width + o;
        uint64_t o3 = static_cast<uint64_t>(rowBatch[si + 3U]) * width + o;
        StoreBytesB32(outGm + o0, fix_p + (si + 0U) * 8U, 4U);
        StoreBytesB32(outGm + o1, fix_p + (si + 1U) * 8U, 4U);
        StoreBytesB32(outGm + o2, fix_p + (si + 2U) * 8U, 4U);
        StoreBytesB32(outGm + o3, fix_p + (si + 3U) * 8U, 4U);
    }
    for (; si < cnt; ++si) {
        StoreBytesB32(outGm + static_cast<uint64_t>(rowBatch[si]) * width + o, fix_p + si * 8U, 4U);
    }
}

static __attribute__((always_inline)) __aicore__ inline void ColBatchWriteback(
    const Params& p, const BatchArgs& ba, uint32_t g, uint32_t mo, uint32_t gcnt, bool pendingFix[2]) {
    __ubuf__ float* scr_p = UbAt<float>(SB_SCR), *acco_p = UbAt<float>(SB_ACCO);
    bool isT2 = (ba.flags & 1U) != 0U, asyncFix = (ba.flags & 32U) != 0U;
    uint32_t fixSlot = ba.fixSlot;
    __ubuf__ float* fix_p = asyncFix ? UbAt<float>((fixSlot == 0U) ? SB_FIX0 : SB_FIX1) : (scr_p + 1024U);
    if (asyncFix && pendingFix[fixSlot]) {
        if (fixSlot == 0U) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
        else               wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        pendingFix[fixSlot] = false;
    }
    VecMask64();
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(fix_p),
          reinterpret_cast<__ubuf__ uint32_t*>(acco_p), 1, 8, static_cast<uint8_t>((ba.cnt + 7U) >> 3));
    if (isT2) {
        vabs(scr_p + 512U, acco_p, 1, 1, 1, 8, 8);
        vector_dup(scr_p + 576U, 3.402823466e+38f, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        vcmpv_le(reinterpret_cast<__ubuf__ uint8_t*>(scr_p + 640U), scr_p + 512U, scr_p + 576U, 1, 1, 1, 1, 8, 8, 8);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);   wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    uint64_t validM = (ba.cnt == 64U) ? ~0ULL : ((1ULL << ba.cnt) - 1ULL);
    uint64_t nonFin = isT2 ? ((~(*reinterpret_cast<__ubuf__ uint64_t*>(scr_p + 640U))) & validM) : 0ULL;
    if (nonFin != 0ULL) {
        ComputeNonFinFallback(p, ba.wGm, UbAt<float>(SB_ASOA), UbAt<float>(SB_BSOA),
                              scr_p + 512U, fix_p, g, mo, gcnt, ba.cnt, nonFin);
    }
    ColBatchStoreFix4x(ba.outGm, fix_p, ba.rowBatch, ba.cnt, p.width, ba.o);
    if (asyncFix) {
        if (fixSlot == 0U) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
        else               set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        pendingFix[fixSlot] = true;
    } else {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID2); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
    }
}

static __attribute__((always_inline)) __aicore__ inline bool ColBatchPreIssueW0(
    const Params& p, const BatchArgs& ba, const __ubuf__ uint32_t* gp0, uint32_t gcnt, uint32_t mo, uint32_t K) {
    __ubuf__ float* scr_p = UbAt<float>(SB_SCR);
    if ((ba.flags & 16U) != 0U || ba.aInBuf == scr_p) return false;
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID3); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID3);
    uint32_t chunkLen0 = (gcnt > ba.maxChunk) ? ba.maxChunk : gcnt;
    ColBatchIssueWChunkDma(p, ba.wGm, scr_p, gp0, chunkLen0, mo, K);
    if (ba.maxChunk != 27U) {
        for (uint32_t z = 0U; z < 8U; ++z) scr_p[27U * 64U + z] = 0.0f;
        BuildWOff0Fast(reinterpret_cast<__ubuf__ uint32_t*>(scr_p + 2048U),
                       chunkLen0, (chunkLen0 + 2U) / 3U, p.ca, p.cb, 27U * 64U * 4U);
        set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    }
    return true;
}

static __attribute__((always_inline)) __aicore__ inline void ComputeColBatchV6(
    const Params& p, const BatchArgs& ba, bool& wNowLoaded, bool pendingFix[2]) {
    if (ba.cnt == 0U) return;
    uint32_t g = UbAt<uint32_t>(UB_COL_GROUP)[ba.o];
    uint32_t mo = ba.o - UbAt<uint32_t>(UB_OFFSETS)[g];
    uint32_t gcnt = UbAt<uint32_t>(UB_GCNT)[g];
    uint32_t gOff = UbAt<uint32_t>(UB_META + 128U)[g];
    __ubuf__ uint32_t* gPaths32 = UbAt<uint32_t>(UB_GPATHS);
    if (gcnt == 0U) { ColBatchEmptyGroup(p, ba); return; }

    uint32_t wStride = ((((ba.maxChunk + 2U) / 3U) * 24U) + 7U) & ~7U;
    __ubuf__ float* wFlat  = UbAt<float>(ba.wFlatAddr);
    __ubuf__ float* whFlat = wFlat + 7U * wStride;
    __ubuf__ float* wlFlat = whFlat + 3U * wStride;
    uint32_t K = p.ca * p.cb;
    bool isT2 = (ba.flags & 1U) != 0U;
    bool nextPrefetched = false;
    bool wPreIssued = ColBatchPreIssueW0(p, ba, gPaths32 + gOff, gcnt, mo, K);

    VecMask64(); vector_dup(UbAt<float>(SB_ACCO), 0.0f, 1, 1, 1, 8, 0);
    if (ba.abSlot == 0U) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    else                 wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
    __ubuf__ float* aSoa = UbAt<float>(SB_ASOA), *bSoa = UbAt<float>(SB_BSOA);
    bool fast77 = (isT2 && p.ca == 7U && p.cb == 7U), pack2Path = (fast77 && ba.cnt <= 32U);
    TransposeABPhase2(aSoa, bSoa, ba.aInBuf, ba.bInBuf, pack2Path ? 1U : 0U, (ba.flags & 2U) != 0U, ba.abSlot);
    ColBatchPrepABSplit(p, aSoa, bSoa, UbAt<float>(SB_SCR), isT2);

    for (uint32_t cs = 0U; cs < gcnt; cs += ba.maxChunk) {
        uint32_t chunkLen = (gcnt - cs > ba.maxChunk) ? ba.maxChunk : (gcnt - cs);
        if (cs == 0U && (ba.flags & 16U) != 0U) {
            if (cs + ba.maxChunk >= gcnt) ColBatchMaybePrefetchNext(p, ba, nextPrefetched);
        } else {
            ColBatchLoadWChunk(p, ba, gPaths32 + gOff + cs, cs, gcnt, chunkLen, mo, K, wStride,
                               wFlat, whFlat, wlFlat, wPreIssued, nextPrefetched);
        }
        if (pack2Path)   RunColPack2_32(chunkLen, wStride, wFlat, whFlat, wlFlat);
        else if (fast77) RunColFast77_64(chunkLen, wStride, wFlat, whFlat, wlFlat);
        else             ComputeGenericChunk(p, isT2, chunkLen, wStride, wFlat, whFlat, wlFlat);
    }
    wNowLoaded = (gcnt <= ba.maxChunk);
    ColBatchWriteback(p, ba, g, mo, gcnt, pendingFix);
}

#endif  // !__DAV_C220_CUBE__ && !ASCENDC_CPU_DEBUG

}  // namespace cg_v19
