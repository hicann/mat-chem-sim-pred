/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
// Included inside namespace NsNeighborListPbc::NsDirect

static __aicore__ inline uint32_t CollectTieRows(
    __ubuf__ uint8_t* pUB, uint32_t curTi, uint32_t cLen, uint32_t K,
    float rCutSq, float tieTolD2F, uint32_t& maxNeed)
{
    const uint32_t cReps = cLen >> 6U, chkLen = (K < cLen) ? K : (cLen - 1U);
    __ubuf__ const float* pSortedDF = DUbAt<float>(pUB, kOffSortedD);
    __ubuf__ const uint64_t* pTie64 = DUbAt<uint64_t>(pUB, kOffTieMask);
    __ubuf__ uint32_t* pTieRows = DUbAt<uint32_t>(pUB, kOffRowTieCnt);
    __ubuf__ const int32_t* pCurCntI = DUbAt<int32_t>(pUB, kOffCurCnt);
    uint64_t chkM[4];
    #pragma clang loop unroll(disable)
    for (uint32_t kw = 0U; kw < 4U; ++kw) {
        const uint32_t baseB = kw << 6U;
        chkM[kw] = (chkLen <= baseB) ? 0ULL : (((chkLen - baseB) >= 64U) ? ~0ULL : ((1ULL << (chkLen - baseB)) - 1ULL));
    }
    uint32_t nTieRows = 0U;
    maxNeed = 0U;
    #pragma clang loop unroll(disable)
    for (uint32_t t = 0U; t < curTi; ++t) {
        uint64_t tw[4] = {0ULL, 0ULL, 0ULL, 0ULL}, twOr = 0ULL;
        #pragma clang loop unroll(disable)
        for (uint32_t kw = 0U; kw < cReps; ++kw) { tw[kw] = pTie64[t * cReps + kw] & chkM[kw]; twOr |= tw[kw]; }
        if (twOr == 0ULL) continue;
        pTieRows[nTieRows++] = t;
        uint32_t need = static_cast<uint32_t>(pCurCntI[t]);
        const uint32_t bBit = K - 1U;
        if (K < cLen && (((tw[bBit >> 6U] >> (bBit & 63U)) & 1ULL) != 0ULL)) {
            uint32_t kk = K + 1U;
            const uint32_t rowBase = t * cLen;
            #pragma clang loop unroll(disable)
            while (kk < cLen && pSortedDF[rowBase + kk] < rCutSq &&
                   (pSortedDF[rowBase + kk] - pSortedDF[rowBase + kk - 1U]) < tieTolD2F) { ++kk; }
            need = kk;
        }
        if (need > maxNeed) maxNeed = need;
    }
    return nTieRows;
}

static __aicore__ inline void PackTieRowsBatch(
    __ubuf__ uint8_t* pUB, uint32_t curTi, uint32_t cLen, uint32_t iTile,
    uint32_t rowBase, uint32_t bRows, uint32_t effW)
{
    const uint32_t totLanes = bRows * effW, totReps = (totLanes + 63U) >> 6U;
    const uint16_t blkPerRow = static_cast<uint16_t>(effW >> 3U);
    const uint64_t rowMask = (effW == 16U) ? 0xFFFFULL : ((effW == 32U) ? 0xFFFFFFFFULL : ~0ULL);
    const uint8_t dupReps = (effW >= 64U) ? static_cast<uint8_t>(effW >> 6U) : 1U;
    __ubuf__ int32_t* pPackJ = DUbAt<int32_t>(pUB, kOffPackJ), *pPackIOffI = DUbAt<int32_t>(pUB, kOffPackIOff);
    __ubuf__ int32_t* pSortedII = DUbAt<int32_t>(pUB, kOffSortedI);
    __ubuf__ const uint32_t* pTieRows = DUbAt<uint32_t>(pUB, kOffRowTieCnt);
    set_vector_mask(~0ULL, ~0ULL);
    if ((totLanes & 63U) != 0U) {
        const uint32_t lastOff = (totReps - 1U) << 6U;
        vector_dup(pPackJ + lastOff, int32_t(-1), 1U, 1U, 1U, 8U, 0U);
        vector_dup(pPackIOffI + lastOff, int32_t(0), 1U, 1U, 1U, 8U, 0U);
        pipe_barrier(PIPE_V);
    }
    if (bRows == curTi && effW <= 64U) {
        copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pPackJ), reinterpret_cast<__ubuf__ void*>(pSortedII),
                          0, static_cast<uint16_t>(curTi), blkPerRow, static_cast<uint16_t>((cLen - effW) >> 3U), 0U);
        __ubuf__ int32_t* pTmpI = DUbAt<int32_t>(pUB, kOffRepOutI), *pTmpBrcbI = DUbAt<int32_t>(pUB, kOffTmpBrcbI);
        vadds(pTmpI, DUbAt<int32_t>(pUB, kOffSeq1Row), static_cast<int32_t>(iTile), 1U, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        vshl(reinterpret_cast<__ubuf__ uint32_t*>(pTmpI), reinterpret_cast<__ubuf__ uint32_t*>(pTmpI), uint32_t(2U), 1U, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(pTmpBrcbI), reinterpret_cast<__ubuf__ uint32_t*>(pTmpI),
              1U, 8U, static_cast<uint8_t>((curTi + 7U) >> 3U)); pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, rowMask);
        vadds(pPackIOffI, pTmpBrcbI, int32_t(0), static_cast<uint8_t>(curTi), 1U, 0U, static_cast<uint8_t>(blkPerRow), 1U);
    } else {
        set_vector_mask(0ULL, rowMask);
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < bRows; ++r) {
            const uint32_t t = pTieRows[rowBase + r];
            copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pPackJ + r * effW),
                              reinterpret_cast<__ubuf__ void*>(pSortedII + t * cLen), 0, 1U, blkPerRow, 0U, 0U);
            vector_dup(pPackIOffI + r * effW, static_cast<int32_t>((iTile + t) << 2U), dupReps, 1U, 1U, 8U, 0U);
        }
    }
    set_vector_mask(~0ULL, ~0ULL);
    pipe_barrier(PIPE_V);
}

static __aicore__ inline void ScatterTieSortedRows(
    __ubuf__ float* pSortedDF, __ubuf__ int32_t* pSortedII,
    __ubuf__ float* pOutD, __ubuf__ int32_t* pOutI,
    __ubuf__ const uint32_t* pTieRows, uint32_t curTi, uint32_t cLen, uint32_t rowBase, uint32_t bRows, uint32_t effW)
{
    const uint16_t blkPerRow = static_cast<uint16_t>(effW >> 3U);
    if (bRows == curTi) {
        const uint16_t dstGap = static_cast<uint16_t>((cLen - effW) >> 3U);
        copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pSortedDF), reinterpret_cast<__ubuf__ void*>(pOutD), 0, static_cast<uint16_t>(curTi), blkPerRow, 0U, dstGap);
        copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pSortedII), reinterpret_cast<__ubuf__ void*>(pOutI), 0, static_cast<uint16_t>(curTi), blkPerRow, 0U, dstGap);
        pipe_barrier(PIPE_V);
        return;
    }
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < bRows; ++r) {
        const uint32_t dstOff = pTieRows[rowBase + r] * cLen, srcOff = r * effW;
        copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pSortedDF + dstOff), reinterpret_cast<__ubuf__ void*>(pOutD + srcOff), 0, 1U, blkPerRow, 0U, 0U);
        copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pSortedII + dstOff), reinterpret_cast<__ubuf__ void*>(pOutI + srcOff), 0, 1U, blkPerRow, 0U, 0U);
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ inline void EvalAndScatterTieBatch(
    __ubuf__ uint8_t* pUB, __ubuf__ float* pMeta, uint32_t curTi, uint32_t cLen,
    uint32_t rowBase, uint32_t bRows, uint32_t effW)
{
    const uint32_t totLanes = bRows * effW;
    const uint8_t totReps8 = static_cast<uint8_t>((totLanes + 63U) >> 6U);
    const bool hasXJLo = (pMeta[62U] > 0.5f), fastBoxSum = (pMeta[63U] <= 64.0f * pMeta[57U]), allBoxExact = (pMeta[59U] > 0.5f);
    __ubuf__ int32_t* pPackJ = DUbAt<int32_t>(pUB, kOffPackJ), *pPackJOffI = DUbAt<int32_t>(pUB, kOffPackJOff);
    __ubuf__ uint32_t* pPackIOffU = DUbAt<uint32_t>(pUB, kOffPackIOff), *pPackJOffU = DUbAt<uint32_t>(pUB, kOffPackJOff);
    __ubuf__ float* pPackOutD = DUbAt<float>(pUB, kOffPackOutD), *pSelC = DUbAt<float>(pUB, kOffConstSel);
    __ubuf__ uint8_t* pPackValM = DUbAt<uint8_t>(pUB, kOffPackValM);
    __ubuf__ float* pNegD = DUbAt<float>(pUB, kOffRepNegD), *pMaskJF = DUbAt<float>(pUB, kOffRepMaskJ), *pOutD = DUbAt<float>(pUB, kOffRepOutD);
    __ubuf__ int32_t* pOutI = DUbAt<int32_t>(pUB, kOffRepOutI);
    int32_t negOneBits = static_cast<int32_t>(0xBF800000U), zeroI = 0;
    float limPosF = 8388607.5f, limNegF = -2.0f, negOneF = -1.0f;
    vadds(reinterpret_cast<__ubuf__ int32_t*>(pOutD), pPackJ, int32_t(0x4B000000), totReps8, 1U, 1U, 8U, 8U);
    vadds(reinterpret_cast<__ubuf__ int32_t*>(pNegD), pPackJ, negOneBits, totReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vcmpvs_gt(pPackValM, pOutD, limPosF, totReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    set_cmpmask(pSelC); vsel(pNegD, pNegD, pPackValM, totReps8, 1U, 1U, 1U, 8U, 8U, 8U, 1U);
    set_cmpmask(pSelC + 8U); vsel(pMaskJF, DUbAt<float>(pUB, kOffPackJ), pPackValM, totReps8, 1U, 1U, 1U, 8U, 8U, 8U, 1U); pipe_barrier(PIPE_V);
    SortPackedRowsVec(pNegD, DUbAt<uint32_t>(pUB, kOffRepMaskJ), pOutD, pPackJ, bRows, effW, false);
    vcmpvs_gt(pPackValM, pOutD, limNegF, totReps8, 1U, 1U, 8U, 8U);
    vmaxs(pPackJOffI, pPackJ, zeroI, totReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vshl(pPackJOffU, pPackJOffU, uint32_t(2U), totReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    #pragma clang loop unroll(disable)
    for (uint32_t base = 0U; base < totLanes; base += 704U) {
        const uint32_t chunkN = ((totLanes - base) < 704U) ? (totLanes - base) : 704U;
        RunVec48ExactChunk<false>(pUB, pMeta, pPackIOffU + base, pPackJOffU + base, pPackOutD + base,
                                  cLen, (chunkN + 63U) >> 6U, hasXJLo, fastBoxSum, allBoxExact);
    }
    vmuls(pNegD, pPackOutD, negOneF, totReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    set_cmpmask(pSelC); vsel(pNegD, pNegD, pPackValM, totReps8, 1U, 1U, 1U, 8U, 8U, 8U, 1U);
    set_cmpmask(pSelC + 8U); vsel(pMaskJF, DUbAt<float>(pUB, kOffPackJ), pPackValM, totReps8, 1U, 1U, 1U, 8U, 8U, 8U, 1U); pipe_barrier(PIPE_V);
    SortPackedRowsVec(pNegD, DUbAt<uint32_t>(pUB, kOffRepMaskJ), pOutD, pOutI, bRows, effW, true);
    ScatterTieSortedRows(DUbAt<float>(pUB, kOffSortedD), DUbAt<int32_t>(pUB, kOffSortedI), pOutD, pOutI,
                         DUbAt<uint32_t>(pUB, kOffRowTieCnt), curTi, cLen, rowBase, bRows, effW);
}

// Pure-vector fallback for tie rows (48-bit exact re-evaluation and Pass-A/B sort)
static __aicore__ __attribute__((noinline, aligned(64))) void RepairTieDenseVecCold(
    uint32_t curTi, uint32_t cLen, uint32_t iTile, uint32_t K, float rCutSq, float tieTolD2F)
{
    __ubuf__ uint8_t* pUB = reinterpret_cast<__ubuf__ uint8_t*>(
        AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, 0U, 1U).GetPhyAddr());
    uint32_t maxNeed = 0U;
    const uint32_t nTieRows = CollectTieRows(pUB, curTi, cLen, K, rCutSq, tieTolD2F, maxNeed);
    __ubuf__ float* pSortedDF = DUbAt<float>(pUB, kOffSortedD);
    if (nTieRows == 0U || maxNeed == 0U) {
        set_vector_mask(~0ULL, ~0ULL);
        vsqrt(pSortedDF, pSortedDF, static_cast<uint8_t>(curTi * (cLen >> 6U)), 1U, 1U, 8U, 8U);
        return;
    }
    if (nTieRows < curTi) {
        set_vector_mask(~0ULL, ~0ULL);
        vsqrt(pSortedDF, pSortedDF, static_cast<uint8_t>(curTi * (cLen >> 6U)), 1U, 1U, 8U, 8U);
    }
    const uint32_t effW = (maxNeed <= 16U) ? 16U : ((maxNeed <= 32U) ? 32U : ((maxNeed <= 64U) ? 64U : cLen));
    const uint32_t safeEffW = (effW > 0U) ? effW : 16U;
    const uint32_t maxBatchRows = ((2240U / safeEffW) < 42U) ? (2240U / safeEffW) : 42U;
    __ubuf__ float* pMeta = DUbAt<float>(pUB, kOffBoxMeta);
    #pragma clang loop unroll(disable)
    for (uint32_t rowBase = 0U; rowBase < nTieRows; rowBase += maxBatchRows) {
        const uint32_t bRows = ((nTieRows - rowBase) < maxBatchRows) ? (nTieRows - rowBase) : maxBatchRows;
        PackTieRowsBatch(pUB, curTi, cLen, iTile, rowBase, bRows, effW);
        EvalAndScatterTieBatch(pUB, pMeta, curTi, cLen, rowBase, bRows, effW);
    }
}

static __aicore__ inline uint32_t CollectSuspNearPairs(
    __ubuf__ uint8_t* pUB, uint32_t curTi, uint32_t cLen, uint32_t iTile,
    uint32_t gMask, uint32_t& tRow, uint64_t& guardHits)
{
    const uint32_t cReps = cLen >> 6U;
    __ubuf__ const uint64_t* pNear64 = DUbAt<uint64_t>(pUB, kOffMask1);
    __ubuf__ const uint64_t* pGuard64 = DUbAt<uint64_t>(pUB, kOffGuardBuf);
    __ubuf__ uint32_t* pAllColJ = DUbAt<uint32_t>(pUB, kOffNearColJ), *pAllRowT = DUbAt<uint32_t>(pUB, kOffNearRowT);
    __ubuf__ uint32_t* pAllIOff = DUbAt<uint32_t>(pUB, kOffNearIOff), *pAllJOff = DUbAt<uint32_t>(pUB, kOffNearJOff);
    uint32_t nSusp = 0U;
    guardHits = 0ULL;
    #pragma clang loop unroll(disable)
    for (; tRow < curTi; ++tRow) {
        if (nSusp + cLen > 2496U) break;
        const uint32_t wBase = tRow * cReps, iOff = (iTile + tRow) << 2U;
        #pragma clang loop unroll(disable)
        for (uint32_t kw = 0U; kw < cReps; ++kw) {
            uint64_t nw = pNear64[wBase + kw];
            if (nw == 0ULL) continue;
            if (gMask != 0U) guardHits |= (nw & pGuard64[wBase + kw]);
            #pragma clang loop unroll(disable)
            while (nw != 0ULL) {
                const uint32_t j = (kw << 6U) + static_cast<uint32_t>(__builtin_ctzll(nw));
                nw &= (nw - 1ULL);
                pAllRowT[nSusp] = tRow; pAllColJ[nSusp] = j;
                pAllIOff[nSusp] = iOff; pAllJOff[nSusp] = j << 2U;
                ++nSusp;
            }
        }
    }
    return nSusp;
}

static __aicore__ inline void ApplyNearRepairChunk(
    __ubuf__ uint8_t* pUB, __ubuf__ float* pD2Hi, __ubuf__ const uint64_t* pOk64,
    uint32_t cLen, uint32_t base, uint32_t chunkN)
{
    const uint32_t cReps = cLen >> 6U;
    __ubuf__ float* pD2 = DUbAt<float>(pUB, kOffD2);
    __ubuf__ uint64_t* pValid64 = DUbAt<uint64_t>(pUB, kOffValidM);
    __ubuf__ const uint32_t* pAllRowT = DUbAt<uint32_t>(pUB, kOffNearRowT);
    __ubuf__ const uint32_t* pAllColJ = DUbAt<uint32_t>(pUB, kOffNearColJ);
    #pragma clang loop unroll(disable)
    for (uint32_t m = 0U; m < chunkN; ++m) {
        const uint32_t t = pAllRowT[base + m], j = pAllColJ[base + m];
        pD2[t * cLen + j] = pD2Hi[m];
        const bool newOk = (((pOk64[m >> 6U] >> (m & 63U)) & 1ULL) != 0ULL);
        const uint32_t wIdx = t * cReps + (j >> 6U);
        const uint64_t bit = 1ULL << (j & 63U);
        if (newOk) pValid64[wIdx] |= bit; else pValid64[wIdx] &= ~bit;
    }
}

// Sparse 48-bit exact pre-sort repair for near-rCut, gMask, or wrapped pairs
static __aicore__ __attribute__((noinline, aligned(64))) void RepairNearPairsCold(
    uint32_t curTi, uint32_t cLen, uint32_t iTile)
{
    __ubuf__ uint8_t* pUB = reinterpret_cast<__ubuf__ uint8_t*>(
        AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, 0U, 1U).GetPhyAddr());
    __ubuf__ float* pMeta = DUbAt<float>(pUB, kOffBoxMeta);
    __ubuf__ uint32_t* pAllIOff = DUbAt<uint32_t>(pUB, kOffNearIOff), *pAllJOff = DUbAt<uint32_t>(pUB, kOffNearJOff);
    const uint32_t gMask = reinterpret_cast<__ubuf__ const uint32_t*>(pMeta)[61U];
    const bool hasXJLo = (pMeta[62U] > 0.5f), fastBoxSum = (pMeta[63U] <= 64.0f * pMeta[57U]), allBoxExact = (pMeta[59U] > 0.5f);
    constexpr uint32_t kNearD2Hi = kOffNearRepBase + 8U * kOffNearRepStride;
    __ubuf__ float* pD2Hi = DUbAt<float>(pUB, kNearD2Hi);
    __ubuf__ const uint64_t* pOk64 = DUbAt<uint64_t>(pUB, kNearD2Hi + 5120U);
    uint32_t tRow = 0U;
    #pragma clang loop unroll(disable)
    while (tRow < curTi) {
        uint64_t guardHits = 0ULL;
        const uint32_t nSusp = CollectSuspNearPairs(pUB, curTi, cLen, iTile, gMask, tRow, guardHits);
        if (nSusp == 0U) break;
        const bool anyGuard = (guardHits != 0ULL);
        if (__builtin_expect(anyGuard && pMeta[58U] < 0.5f, 0)) ComputeBoxInv48Lazy(pMeta);
        const uint32_t padEnd = (nSusp + 63U) & ~63U;
        #pragma clang loop unroll(disable)
        for (uint32_t m = nSusp; m < padEnd; ++m) { pAllIOff[m] = 0U; pAllJOff[m] = 0U; }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        #pragma clang loop unroll(disable)
        for (uint32_t base = 0U; base < nSusp; base += 512U) {
            const uint32_t chunkN = ((nSusp - base) < 512U) ? (nSusp - base) : 512U;
            RunVec48ExactChunk<true>(pUB, pMeta, pAllIOff + base, pAllJOff + base,
                                     pD2Hi, cLen, (chunkN + 63U) >> 6U, hasXJLo, fastBoxSum, allBoxExact, anyGuard);
            set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            ApplyNearRepairChunk(pUB, pD2Hi, pOk64, cLen, base, chunkN);
            if ((base + 512U) < nSusp) { set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0); }
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID1); wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
}
