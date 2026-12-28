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

namespace NsNeighborListPbc {
namespace NsDirect {

template <uint32_t kCLen>
__aicore__ inline void DirectStage2SortAndUnneg(
    __ubuf__ uint8_t* pUB, uint32_t curTi, uint32_t K, bool isOrtho, bool orthoPackDirect, bool orthoTopKOnly)
{
    constexpr uint32_t cReps = kCLen >> 6U;
    constexpr uint8_t dstRepS = static_cast<uint8_t>(cReps << 3U), sRowBlk = static_cast<uint8_t>(kCLen >> 3U);
    const uint8_t curTi8 = static_cast<uint8_t>(curTi), vR8 = static_cast<uint8_t>(curTi * cReps);
    const uint32_t totBlk32 = curTi * (kCLen >> 5U);
    float negOneF = -1.0f;
    __ubuf__ float* pPropAF = DUbAt<float>(pUB, kOffPropA), *pPropBF = DUbAt<float>(pUB, kOffPropB), *pSortedDF = DUbAt<float>(pUB, kOffSortedD);
    set_vector_mask(~0ULL, ~0ULL);
    vadds(DUbAt<int32_t>(pUB, kOffSeqTile), DUbAt<int32_t>(pUB, kOffSeq1Row), int32_t(0), curTi8, 1U, 1U, dstRepS, 0U);
    vmuls(DUbAt<float>(pUB, kOffNegD2), DUbAt<float>(pUB, kOffD2), negOneF, vR8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    set_cmpmask(DUbAt<float>(pUB, kOffConstSel)); vsel(DUbAt<float>(pUB, kOffNegD2), DUbAt<float>(pUB, kOffNegD2), DUbAt<uint8_t>(pUB, kOffValidM), vR8, 1U, 1U, 1U, 8U, 8U, 8U, 1U);
    set_cmpmask(DUbAt<float>(pUB, kOffConstSel) + 8U); vsel(DUbAt<float>(pUB, kOffMaskedIdx), DUbAt<float>(pUB, kOffSeqTile), DUbAt<uint8_t>(pUB, kOffValidM), vR8, 1U, 1U, 1U, 8U, 8U, 8U, 1U); pipe_barrier(PIPE_V);
    vbitsort(pPropAF, DUbAt<float>(pUB, kOffNegD2), DUbAt<uint32_t>(pUB, kOffMaskedIdx), static_cast<uint8_t>(totBlk32)); pipe_barrier(PIPE_V);
    __ubuf__ float* pA = pPropAF, *pB = pPropBF;
    #pragma clang loop unroll(disable)
    for (uint32_t t = 0U; t < curTi; ++t, pA += 128U, pB += 128U) {
        __ubuf__ float* aa[4] = { pA, pA + 64U, pA, pA };
        vmrgsort4(pB, aa, 32ULL | (32ULL << 16U), 1ULL | (0x3ULL << 8U));
    }
    pipe_barrier(PIPE_V);
    __ubuf__ uint32_t* pSortedPropU = DUbAt<uint32_t>(pUB, kOffPropB);
    vreducev2(DUbAt<uint32_t>(pUB, kOffSortedD), pSortedPropU, pSortedPropU, static_cast<uint8_t>(totBlk32), 1U, 1U, 8U, 0U);
    vreducev2(DUbAt<uint32_t>(pUB, kOffSortedI), pSortedPropU, pSortedPropU, static_cast<uint8_t>(totBlk32), 1U, 2U, 8U, 0U); pipe_barrier(PIPE_V);
    if (orthoPackDirect) {
        if (K < 64U) set_vector_mask(0ULL, (1ULL << K) - 1ULL);
        vmuls(DUbAt<float>(pUB, kOffPackDist), pSortedDF, negOneF, curTi8, 1U, 1U, static_cast<uint8_t>(K >> 3U), sRowBlk);
        if (K < 64U) set_vector_mask(~0ULL, ~0ULL);
    } else if (orthoTopKOnly) {
        if (K < 64U) set_vector_mask(0ULL, (1ULL << K) - 1ULL);
        vmuls(pSortedDF, pSortedDF, negOneF, curTi8, 1U, 1U, sRowBlk, sRowBlk);
        if (K < 64U) set_vector_mask(~0ULL, ~0ULL);
    } else vmuls(pSortedDF, pSortedDF, negOneF, vR8, 1U, 1U, 8U, 8U);
    (void)isOrtho;
}

template <uint32_t kCLen>
__aicore__ inline void DirectStoreTile(
    __ubuf__ uint8_t* pUB, __gm__ int32_t* pGmIdx, __gm__ int32_t* pGmDist, __gm__ int32_t* pGmNum,
    uint32_t gmRowOff, uint32_t curTi, uint32_t K, bool orthoPackDirect, bool didSqrtInPlace)
{
    const uint32_t cTotLanes = curTi * kCLen, cTotReps = (cTotLanes + 63U) >> 6U;
    const uint8_t cTotR8 = static_cast<uint8_t>(cTotReps), curTi8 = static_cast<uint8_t>(curTi), effRowBlk = static_cast<uint8_t>(kCLen >> 3U);
    __ubuf__ float* pSortedDF = DUbAt<float>(pUB, kOffSortedD);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    if (((K & 7U) == 0U) && (K == kCLen)) {
        if (!didSqrtInPlace) { pipe_barrier(PIPE_V); vsqrt(pSortedDF, pSortedDF, cTotR8, 1U, 1U, 8U, 8U); }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        const uint16_t totBlks = static_cast<uint16_t>((curTi * K) >> 3U);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(pGmIdx + gmRowOff * K), reinterpret_cast<__ubuf__ void*>(pUB + kOffSortedI), 0, 1, totBlks, 0, 0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(pGmDist + gmRowOff * K), reinterpret_cast<__ubuf__ void*>(pUB + kOffSortedD), 0, 1, totBlks, 0, 0);
    } else if (((K & 7U) == 0U) && (K < kCLen) && (curTi * K <= kVecTileMax)) {
        const uint16_t kBlk = static_cast<uint16_t>(K >> 3U), srcGap = static_cast<uint16_t>((kCLen - K) >> 3U);
        if (!didSqrtInPlace) {
            pipe_barrier(PIPE_V);
            if (orthoPackDirect) vsqrt(DUbAt<float>(pUB, kOffPackDist), DUbAt<float>(pUB, kOffPackDist), static_cast<uint8_t>((curTi * K + 63U) >> 6U), 1U, 1U, 8U, 8U);
            else if (K <= 64U) {
                if (K < 64U) set_vector_mask(0ULL, (1ULL << K) - 1ULL);
                vsqrt(DUbAt<float>(pUB, kOffPackDist), pSortedDF, curTi8, 1U, 1U, static_cast<uint8_t>(kBlk), effRowBlk);
                if (K < 64U) set_vector_mask(~0ULL, ~0ULL);
            } else {
                vsqrt(pSortedDF, pSortedDF, cTotR8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
                copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pUB + kOffPackDist), reinterpret_cast<__ubuf__ void*>(pUB + kOffSortedD), 0, static_cast<uint16_t>(curTi), kBlk, srcGap, 0);
            }
        } else copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pUB + kOffPackDist), reinterpret_cast<__ubuf__ void*>(pUB + kOffSortedD), 0, static_cast<uint16_t>(curTi), kBlk, srcGap, 0);
        copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pUB + kOffPackIdx), reinterpret_cast<__ubuf__ void*>(pUB + kOffSortedI), 0, static_cast<uint16_t>(curTi), kBlk, srcGap, 0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        const uint16_t totBlks = static_cast<uint16_t>((curTi * K) >> 3U);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(pGmIdx + gmRowOff * K), reinterpret_cast<__ubuf__ void*>(pUB + kOffPackIdx), 0, 1, totBlks, 0, 0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(pGmDist + gmRowOff * K), reinterpret_cast<__ubuf__ void*>(pUB + kOffPackDist), 0, 1, totBlks, 0, 0);
    } else {
        if (!didSqrtInPlace) { pipe_barrier(PIPE_V); vsqrt(pSortedDF, pSortedDF, cTotR8, 1U, 1U, 8U, 8U); }
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        StoreFallbackDirectCold(pGmIdx, pGmDist, pGmNum, gmRowOff, curTi, K, kCLen);
        return;
    }
    if (((gmRowOff | curTi) & 7U) == 0U) copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(pGmNum + gmRowOff), reinterpret_cast<__ubuf__ void*>(pUB + kOffCurCnt), 0, 1, static_cast<uint16_t>(curTi >> 3U), 0, 0);
    else copy_ubuf_to_gm_align_b32(pGmNum + gmRowOff, DUbAt<int32_t>(pUB, kOffCurCnt), 0, 1, curTi * 4U, 0, 0, 0, 0);
}

template <uint32_t kCLen>
__aicore__ inline void EvalDirectBuildAndRepairMasks(
    __ubuf__ uint8_t* pUB, __ubuf__ const float* pMeta, uint32_t N, float rCut,
    uint32_t iTile, uint32_t curTi, uint32_t aStride, uint32_t vReps, bool isOrtho, bool noWrap, uint32_t gMask)
{
    constexpr uint32_t cReps = kCLen >> 6U;
    const float rCutSq = pMeta[10];
    if (__builtin_expect(!isOrtho, 0)) {
        const float errScale = noWrap ? pMeta[55U] : pMeta[63U];
        float negRCutSq = -rCutSq;
        float nearTol = rCutSq * 4.0e-6f + 1.0e-5f + ((errScale > 80.0f) ? (errScale * 2.0e-6f * rCut) : 0.0f) + 2.0f * rCut * pMeta[56U];
        vadds(DUbAt<float>(pUB, kOffDF), DUbAt<float>(pUB, kOffD2), negRCutSq, static_cast<uint8_t>(vReps), 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        vabs(DUbAt<float>(pUB, kOffDF), DUbAt<float>(pUB, kOffDF), static_cast<uint8_t>(vReps), 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        vcmpvs_lt(DUbAt<uint8_t>(pUB, kOffMask1), DUbAt<float>(pUB, kOffDF), nearTol, static_cast<uint8_t>(vReps), 1U, 1U, 8U, 8U);
        if (__builtin_expect(!noWrap && pMeta[63U] > (10.0f * rCut + 32.0f), 0)) { pipe_barrier(PIPE_V); MarkHugeBoxWrappedCold(aStride, vReps); }
    }
    __ubuf__ uint64_t* pBase64 = DUbAt<uint64_t>(pUB, kOffBaseMask);
    #pragma clang loop unroll(disable)
    for (uint32_t t = 0U; t < curTi; ++t) {
        for (uint32_t kw = 0U; kw < cReps; ++kw) pBase64[t * cReps + kw] = MaskCandWord(~0ULL, N, kw << 6U, iTile + t);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0); pipe_barrier(PIPE_V);
    set_vector_mask(~0ULL, ~0ULL);
    vand(DUbAt<uint16_t>(pUB, kOffValidM), DUbAt<uint16_t>(pUB, kOffMask0), DUbAt<uint16_t>(pUB, kOffBaseMask), 3U, 1U, 1U, 1U, 8U, 8U, 8U);
    if (__builtin_expect(!isOrtho, 0)) {
        __ubuf__ uint16_t* pM116 = DUbAt<uint16_t>(pUB, kOffMask1), *pB16 = DUbAt<uint16_t>(pUB, kOffBaseMask);
        vand(pM116, pM116, pB16, 3U, 1U, 1U, 1U, 8U, 8U, 8U);
        if (__builtin_expect(gMask != 0U, 0)) {
            vand(DUbAt<uint16_t>(pUB, kOffGuardBuf), DUbAt<uint16_t>(pUB, kOffGuardBuf), pB16, 3U, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
            vor(pM116, pM116, DUbAt<uint16_t>(pUB, kOffGuardBuf), 3U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        pipe_barrier(PIPE_V); VorFold768To32(DUbAt<uint16_t>(pUB, kOffRowTieCnt), pM116);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    if (__builtin_expect(!isOrtho, 0)) {
        wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
        __ubuf__ const uint64_t* pF64 = DUbAt<uint64_t>(pUB, kOffRowTieCnt);
        if (__builtin_expect((pF64[0] | pF64[1] | pF64[2] | pF64[3]) != 0ULL, 0)) RepairNearPairsCold(curTi, kCLen, iTile);
    }
}

__aicore__ inline float EvalDirectMarkTies(
    __ubuf__ uint8_t* pUB, __ubuf__ const float* pMeta, uint32_t curTi, uint32_t cLen, float rCut, bool noWrap)
{
    const float rCutSq = pMeta[10];
    const uint8_t cTotR8 = static_cast<uint8_t>((curTi * cLen + 63U) >> 6U);
    pipe_barrier(PIPE_V); set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(curTi * cLen));
    vreducev2(DUbAt<uint32_t>(pUB, kOffShiftD), DUbAt<uint32_t>(pUB, kOffSortedD), DUbAt<uint32_t>(pUB, kOffNextMask), 1, 1, 0, 8, 0); pipe_barrier(PIPE_V);
    set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
    float tieTolF = ((rCut * 6.0e-7f > 2.5e-6f) ? (rCut * 6.0e-7f) : 2.5e-6f) + (noWrap ? pMeta[55U] : pMeta[63U]) * 2.0e-7f + pMeta[56U];
    float tieTolD2F = 2.0f * rCut * tieTolF;
    float rCutSqF2 = rCutSq * 2.0f + 1.0f;
    vsub(DUbAt<float>(pUB, kOffDiffD), DUbAt<float>(pUB, kOffShiftD), DUbAt<float>(pUB, kOffSortedD), cTotR8, 1U, 1U, 1U, 8U, 8U, 8U);
    vcmpvs_lt(DUbAt<uint8_t>(pUB, kOffMask2), DUbAt<float>(pUB, kOffShiftD), rCutSqF2, cTotR8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vcmpvs_lt(DUbAt<uint8_t>(pUB, kOffTieMask), DUbAt<float>(pUB, kOffDiffD), tieTolD2F, cTotR8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vand(DUbAt<uint16_t>(pUB, kOffTieMask), DUbAt<uint16_t>(pUB, kOffTieMask), DUbAt<uint16_t>(pUB, kOffMask2), 3U, 1U, 1U, 1U, 8U, 8U, 8U);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    return tieTolD2F;
}

template <uint32_t kCLen>
__aicore__ inline void EvalAndStoreTileDirect(
    __ubuf__ uint8_t* pUB, GM_ADDR idxAddr, GM_ADDR distAddr, GM_ADDR numAddr,
    uint32_t N, uint32_t K, float rCut, uint32_t bCur, uint32_t iTile, uint32_t curTi, bool waitAfter)
{
    constexpr uint32_t cReps = kCLen >> 6U;
    __ubuf__ float* pMeta = DUbAt<float>(pUB, kOffBoxMeta);
    const bool isOrtho = (pMeta[9] > 0.5f), noWrap = (!isOrtho) && (pMeta[14U] > 0.5f);
    const uint32_t gMask = (isOrtho || noWrap) ? 0U : reinterpret_cast<__ubuf__ const uint32_t*>(pMeta)[61U];
    const uint32_t aStride = ((curTi * kCLen + 383U) / 384U) * 384U, vReps = curTi * cReps;
    DirectStage1BrcbDiff<kCLen>(pUB, iTile, curTi, aStride, isOrtho, noWrap);
    DirectStage1MicAndD2(pUB, aStride, vReps, isOrtho, noWrap, gMask, pMeta[10]);
    EvalDirectBuildAndRepairMasks<kCLen>(pUB, pMeta, N, rCut, iTile, curTi, aStride, vReps, isOrtho, noWrap, gMask);
    const bool orthoTopKOnly = isOrtho && (K <= 64U) && (K <= kCLen);
    const bool orthoPackDirect = orthoTopKOnly && ((K & 7U) == 0U) && (K < kCLen) && (curTi * K <= kVecTileMax);
    DirectStage2SortAndUnneg<kCLen>(pUB, curTi, K, isOrtho, orthoPackDirect, orthoTopKOnly);
    float tieTolD2F = 0.0f;
    if (__builtin_expect(!isOrtho, 0)) tieTolD2F = EvalDirectMarkTies(pUB, pMeta, curTi, kCLen, rCut, noWrap);
    else wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    __ubuf__ const uint64_t* pVal64 = DUbAt<uint64_t>(pUB, kOffValidM);
    #pragma clang loop unroll(disable)
    for (uint32_t t = 0U; t < curTi; ++t) { const uint32_t c = static_cast<uint32_t>(bcnt1(pVal64[t])); DUbAt<int32_t>(pUB, kOffCurCnt)[t] = static_cast<int32_t>((c < K) ? c : K); }
    bool didSqrtInPlace = false;
    if (__builtin_expect(!isOrtho, 0)) {
        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
        const uint32_t chkLen = (K < (kCLen - 1U)) ? K : (kCLen - 1U);
        const uint64_t chkM64 = (chkLen >= 63U) ? 0x7FFFFFFFFFFFFFFFULL : ((1ULL << chkLen) - 1ULL);
        uint64_t anyTie = 0ULL;
        for (uint32_t t = 0U; t < curTi; ++t) anyTie |= (DUbAt<uint64_t>(pUB, kOffTieMask)[t] & chkM64);
        if (__builtin_expect(anyTie != 0ULL, 0)) { RepairTieDenseVecCold(curTi, kCLen, iTile, K, pMeta[10], tieTolD2F); didSqrtInPlace = true; }
    }
    DirectStoreTile<kCLen>(pUB, reinterpret_cast<__gm__ int32_t*>(idxAddr), reinterpret_cast<__gm__ int32_t*>(distAddr),
                           reinterpret_cast<__gm__ int32_t*>(numAddr), bCur * N + iTile, curTi, K, orthoPackDirect, didSqrtInPlace);
    if (waitAfter) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        set_vector_mask(~0ULL, ~0ULL); vector_dup(DUbAt<int32_t>(pUB, kOffBaseMask), int32_t(0), 3U, 1U, 1U, 8U, 0U);
        set_flag(PIPE_V, PIPE_S, EVENT_ID1); wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    }
}

static __aicore__ inline bool ResolveDirectWorkRange(
    uint32_t B, uint32_t N, uint32_t dispatchPack, uint32_t& bStart, uint32_t& bEnd, uint32_t& iStart, uint32_t& iEnd)
{
    const uint32_t blkIdx = static_cast<uint32_t>(get_block_idx());
    const uint32_t cpb = dispatchPack >> 24U, workSpan = dispatchPack & 0xFFFFFFU;
    iStart = 0U; iEnd = N;
    if (cpb > 0U) {
        bStart = blkIdx / cpb;
        if (bStart >= B) return false;
        bEnd = bStart + 1U;
        const uint32_t sub = blkIdx - bStart * cpb, base = N / cpb, rem = N - base * cpb;
        iStart = sub * base + ((sub < rem) ? sub : rem);
        iEnd = iStart + base + ((sub < rem) ? 1U : 0U);
        return (iStart < iEnd);
    }
    bStart = blkIdx * workSpan;
    if (bStart >= B) return false;
    bEnd = ((bStart + workSpan) < B) ? (bStart + workSpan) : B;
    return true;
}

template <uint32_t kCLen>
__aicore__ inline void RunDirectCoreTpl(
    GM_ADDR posAddr, GM_ADDR boxAddr, GM_ADDR idxAddr, GM_ADDR distAddr, GM_ADDR numAddr,
    uint32_t B, uint32_t N, uint32_t K, float rCut, uint32_t dispatchPack)
{
    uint32_t bStart = 0U, bEnd = 0U, iStart = 0U, iEnd = N;
    if (!ResolveDirectWorkRange(B, N, dispatchPack, bStart, bEnd, iStart, iEnd)) return;
    constexpr uint32_t tileStep = (kCLen == 64U) ? 64U : ((kCLen == 128U) ? 42U : 21U);
    const bool hasPairs = (N > 1U) && (rCut > 0.0f);
    __ubuf__ uint8_t* pUB = reinterpret_cast<__ubuf__ uint8_t*>(
        AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, 0U, 1U).GetPhyAddr());
    bool firstBatch = true;
    #pragma clang loop unroll(disable)
    for (uint32_t bCur = bStart; bCur < bEnd; ++bCur) {
        if (hasPairs) PrepareBatchDirect<kCLen>(pUB, firstBatch, posAddr, boxAddr, N, rCut, bCur);
        firstBatch = false;
        for (uint32_t iTile = iStart; iTile < iEnd; ) {
            const uint32_t curTi = ((iEnd - iTile) < tileStep) ? (iEnd - iTile) : tileStep;
            const bool waitAfter = (iTile + curTi < iEnd) || ((bCur + 1U) < bEnd);
            if (hasPairs) EvalAndStoreTileDirect<kCLen>(pUB, idxAddr, distAddr, numAddr, N, K, rCut, bCur, iTile, curTi, waitAfter);
            else StoreEmptyTileDirect(reinterpret_cast<__gm__ int32_t*>(idxAddr), reinterpret_cast<__gm__ int32_t*>(distAddr),
                                      reinterpret_cast<__gm__ int32_t*>(numAddr), bCur * N + iTile, curTi, K, waitAfter);
            iTile += curTi;
        }
    }
}

} // namespace NsDirect
} // namespace NsNeighborListPbc

__global__ __vector__ __attribute__((aligned(512))) void neighbor_list_direct64_kernel(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num,
    uint64_t packedBNK, float r_cut, uint32_t dispatchPack)
{
    AscendC::ICachePreLoad(int64_t(4));
    set_mask_norm();
    NsNeighborListPbc::NsDirect::RunDirectCoreTpl<64U>(
        pos, box, idx, dist, num, static_cast<uint32_t>(packedBNK >> 32U),
        static_cast<uint32_t>((packedBNK >> 16U) & 0xFFFFULL), static_cast<uint32_t>(packedBNK & 0xFFFFULL), r_cut, dispatchPack);
}
