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
namespace NsCellLarge {

static __aicore__ inline bool AppendExactCellColumn(
    __gm__ const int32_t* gmCellHead, __gm__ const int32_t* gmSortedJ,
    uint32_t cOff, __ubuf__ const uint32_t* pPackU, __ubuf__ int32_t* pExCand, uint32_t& cN)
{
    const int32_t actLoB = static_cast<int32_t>(pPackU[242U]), actLoE = static_cast<int32_t>(pPackU[243U]);
    const int32_t actHiB = static_cast<int32_t>(pPackU[244U]), actHiE = static_cast<int32_t>(pPackU[245U]);
    const int32_t eIvLim = (actHiE > actHiB) ? 2 : 1;
    #pragma clang loop unroll(disable)
    for (int32_t iv = 0; iv < eIvLim; ++iv) {
        const uint32_t r0 = static_cast<uint32_t>(gmCellHead[cOff + static_cast<uint32_t>((iv == 0) ? actLoB : actHiB)]);
        const uint32_t r1 = static_cast<uint32_t>(gmCellHead[cOff + static_cast<uint32_t>((iv == 0) ? actLoE : actHiE)]);
        #pragma clang loop unroll(disable)
        for (uint32_t p = r0; p < r1; ++p) {
            if (cN >= 6144U) return false;
            pExCand[cN++] = gmSortedJ[p];
        }
    }
    return true;
}

static __aicore__ inline bool GatherExactMode2Cands(
    __ubuf__ const uint32_t* pPackU, __ubuf__ const uint32_t* pU,
    __gm__ const int32_t* gmCellHead, __gm__ const int32_t* gmSortedJ,
    __ubuf__ int32_t* pExCand, uint32_t& cNOut)
{
    const int32_t actCx = static_cast<int32_t>(pPackU[240U]), actCy = static_cast<int32_t>(pPackU[241U]);
    const int32_t oxCnt = static_cast<int32_t>(pPackU[246U] & 0xFFU), oyCnt = static_cast<int32_t>(pPackU[246U] >> 8U);
    const int32_t gx = static_cast<int32_t>(pU[43]), gy = static_cast<int32_t>(pU[44]), gz = static_cast<int32_t>(pU[45]);
    uint32_t cN = 0U;
    #pragma clang loop unroll(disable)
    for (int32_t kx = 0; kx < oxCnt; ++kx) {
        const int32_t tx = WrapGridCoord(actCx + ((kx == 0) ? 0 : ((kx == 1) ? -1 : 1)), gx);
        #pragma clang loop unroll(disable)
        for (int32_t ky = 0; ky < oyCnt; ++ky) {
            const int32_t ty = WrapGridCoord(actCy + ((ky == 0) ? 0 : ((ky == 1) ? -1 : 1)), gy);
            const uint32_t cOff = static_cast<uint32_t>((tx * gy + ty) * gz);
            if (!AppendExactCellColumn(gmCellHead, gmSortedJ, cOff, pPackU, pExCand, cN)) return false;
        }
    }
    cNOut = cN;
    return true;
}

static __aicore__ inline uint32_t RunExactCandInsert(
    __ubuf__ float* pF, __gm__ const float* gmPos, __ubuf__ const int32_t* pSrcIds,
    __ubuf__ float* pExD, __ubuf__ int32_t* pExI, uint32_t origI, uint32_t pLen, uint32_t curCapK, DfPair rCutSqDf)
{
    const bool isOrtho = (pF[9] > 0.5f);
    const float qx = gmPos[origI * 3U], qy = gmPos[origI * 3U + 1U], qz = gmPos[origI * 3U + 2U];
    uint32_t curCnt = 0U;
    #pragma clang loop unroll(disable)
    for (uint32_t p = 0U; p < pLen; ++p) {
        const int32_t gJ = (pSrcIds != nullptr) ? pSrcIds[p] : static_cast<int32_t>(p);
        if (gJ < 0 || static_cast<uint32_t>(gJ) == origI) continue;
        float d32 = 0.0f;
        const uint32_t gOff3 = static_cast<uint32_t>(gJ) * 3U;
        if (EvalExactPairPtr(pF, isOrtho, pF[0], pF[4], pF[8], pF[16], pF[20], pF[24],
                             qx, qy, qz, gmPos[gOff3], gmPos[gOff3 + 1U], gmPos[gOff3 + 2U], rCutSqDf, d32)) {
            InsertTopKPtr(pExD, pExI, curCnt, curCapK, d32, gJ);
        }
    }
    return curCnt;
}

static __aicore__ inline bool WriteExactResult(
    __ubuf__ int32_t* pI, uint32_t actBuf, uint32_t K, uint32_t pass, uint32_t mode,
    uint32_t q, uint32_t origI, uint32_t lo, uint32_t curCnt)
{
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    __ubuf__ int32_t* pActJB = pI + (((actBuf == 0U) ? kP2PackJ0 : kP2PackJ1) >> 2U);
    __ubuf__ float* pActDBF = pF + (((actBuf == 0U) ? kP2PackD0 : kP2PackD1) >> 2U);
    __ubuf__ int32_t* pActNB = pI + (((actBuf == 0U) ? kP2PackN0 : kP2PackN1) >> 2U);
    __ubuf__ float* pExD = pF + (kP2PackMeta >> 2U) + 384U;
    __ubuf__ int32_t* pExDI = pI + (kP2PackMeta >> 2U) + 384U, *pExI = pI + (kP2PackMeta >> 2U) + 448U;
    if (__builtin_expect(mode == 1U, 1)) {
        const uint32_t dstOff = q * K + lo, wLim = ((lo + curCnt) < K) ? curCnt : (K - lo);
        #pragma clang loop unroll(disable)
        for (uint32_t t = 0U; t < wLim; ++t) { pActJB[dstOff + t] = pExI[t]; pActDBF[dstOff + t] = pExD[t]; }
        return false;
    }
    if (pass == 0U) {
        pActNB[q * 8U] = static_cast<int32_t>(curCnt);
        const uint32_t dstOff = q * K;
        #pragma clang loop unroll(disable)
        for (uint32_t t = 0U; t < K; ++t) { pActJB[dstOff + t] = pExI[t]; pActDBF[dstOff + t] = pExD[t]; }
        return true;
    }
    const uint32_t slot = origI - reinterpret_cast<__ubuf__ uint32_t*>(pI)[83];
    pI[(kP2TailNum >> 2U) + slot] = static_cast<int32_t>(curCnt);
    __ubuf__ int32_t* pTailBoth = pI + (kP2TailBoth >> 2U);
    #pragma clang loop unroll(disable)
    for (uint32_t t = 0U; t < K; ++t) { pTailBoth[slot * K + t] = pExI[t]; pTailBoth[6144U + slot * K + t] = pExDI[t]; }
    return false;
}

static __aicore__ inline void ResolveOneExactEntry(
    __ubuf__ int32_t* pI, GM_ADDR posBAddr, GM_ADDR idxBAddr, uint32_t q, uint32_t mode, uint64_t& tMask,
    uint32_t cfgPack, uint32_t actGmQBase, DfPair rCutSqDf, bool& drainedForM2, bool& needSVSync, bool& setDirty)
{
    const uint32_t actBuf = (cfgPack >> 8U) & 1U, pass = (cfgPack >> 10U) & 1U;
    const uint32_t stage = (cfgPack >> 11U) & 1U, K = (cfgPack >> 16U) & 0xFFU;
    const bool actUseGmOrig = ((cfgPack >> 9U) & 1U) != 0U, useFastVec = ((cfgPack >> 12U) & 1U) != 0U;
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    __ubuf__ uint32_t* pPackU = pU + (kP2PackMeta >> 2U);
    __gm__ const int32_t* gmSortedJ = reinterpret_cast<__gm__ const int32_t*>(idxBAddr) + pU[50] + pU[48];
    const uint32_t origI = actUseGmOrig ? static_cast<uint32_t>(gmSortedJ[actGmQBase + q]) : pPackU[((actBuf == 0U) ? 208U : 224U) + q];
    constexpr float kPosInf = __builtin_inff();
    uint32_t lo = 0U, curCapK = K, pLen = pU[40];
    __ubuf__ const int32_t* pSrcIds = nullptr;
    if (__builtin_expect(mode == 1U, 1)) {
        if (tMask == 0ULL) return;
        lo = static_cast<uint32_t>(__builtin_ctzll(tMask));
        if (lo >= K) { tMask = 0ULL; return; }
        uint32_t hi = lo + 1U;
        #pragma clang loop unroll(disable)
        while (hi < 63U && ((tMask & (1ULL << hi)) != 0ULL)) ++hi;
        tMask &= ~(((1ULL << (hi - lo)) - 1ULL) << lo);
        curCapK = hi - lo + 1U; pLen = curCapK;
        pSrcIds = pI + (((actBuf == 0U) ? kP2PackJ0 : kP2PackJ1) >> 2U) + q * K + lo;
    } else {
        #pragma clang loop unroll(disable)
        for (uint32_t t = 0U; t < K; ++t) { pF[(kP2PackMeta >> 2U) + 384U + t] = kPosInf; pI[(kP2PackMeta >> 2U) + 448U + t] = -1; }
        if (mode == 4U) { pLen = 63U; pSrcIds = pI + (kP2SurvJ >> 2U) + q * 64U; needSVSync = true; }
        else if (mode == 2U) {
            if (stage == 0U && useFastVec && !drainedForM2) {
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2); AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2); drainedForM2 = true;
            }
            needSVSync = true;
            uint32_t cN = 0U;
            if (GatherExactMode2Cands(pPackU, pU, reinterpret_cast<__gm__ const int32_t*>(idxBAddr) + pU[50] + 2U * pU[48],
                                      gmSortedJ, pI + (kCoarseTmp8F >> 2U), cN)) { pLen = cN; pSrcIds = pI + (kCoarseTmp8F >> 2U); }
        }
    }
    const uint32_t cnt = RunExactCandInsert(pF, reinterpret_cast<__gm__ const float*>(posBAddr), pSrcIds,
                                            pF + (kP2PackMeta >> 2U) + 384U, pI + (kP2PackMeta >> 2U) + 448U, origI, pLen, curCapK, rCutSqDf);
    if (WriteExactResult(pI, actBuf, K, pass, mode, q, origI, lo, cnt)) setDirty = true;
}

static __aicore__ __attribute__((noinline, minsize)) bool ResolveExactWorkCold(
    __ubuf__ int32_t* pI, GM_ADDR posBAddr, GM_ADDR idxBAddr, GM_ADDR distBAddr,
    uint32_t cfgPack, uint32_t actGmQBase, float rCut)
{
    (void)distBAddr;
    const uint32_t exWorkCnt = cfgPack & 0xFFU, stage = (cfgPack >> 11U) & 1U;
    const bool prevAllSafe = ((cfgPack >> 13U) & 1U) != 0U;
    __ubuf__ uint32_t* pPackU = reinterpret_cast<__ubuf__ uint32_t*>(pI) + (kP2PackMeta >> 2U);
    const DfPair rCutSqDf = DfTwoProd(rCut, rCut);
    bool drainedForM2 = false, needSVSync = (stage == 0U && !prevAllSafe), setDirty = false;
    #pragma clang loop unroll(disable)
    for (uint32_t ew = 0U; ew < exWorkCnt; ++ew) {
        const uint32_t q = pPackU[256U + ew * 2U], mode = pPackU[256U + ew * 2U + 1U] & 0xFFU;
        uint64_t tMask = (mode == 1U) ? reinterpret_cast<__ubuf__ uint64_t*>(pPackU + 320U)[ew] : 0ULL;
        #pragma clang loop unroll(disable)
        do {
            ResolveOneExactEntry(pI, posBAddr, idxBAddr, q, mode, tMask, cfgPack, actGmQBase, rCutSqDf, drainedForM2, needSVSync, setDirty);
        } while (mode == 1U && tMask != 0ULL);
    }
    if (needSVSync) { AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1); AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1); }
    return setDirty;
}

static __aicore__ __attribute__((noinline, minsize)) void CommitTailStashCold(
    __ubuf__ int32_t* pI, GM_ADDR idxBAddr, GM_ADDR distBAddr, uint32_t stashCnt, uint32_t K)
{
    constexpr float kPosInf = __builtin_inff();
    const uint32_t safeK = (K > 0U) ? K : 1U;
    const uint32_t rawMax = 8192U / safeK, batchMax = (rawMax > 128U) ? 128U : rawMax;
    constexpr uint32_t kS3Base = kP2PackJ0;
    AscendC::LocalTensor<int32_t> ubS3J(AscendC::TPosition::VECCALC, kS3Base, 8192U);
    AscendC::LocalTensor<float> ubS3D(AscendC::TPosition::VECCALC, kS3Base + 32768U, 8192U);
    __ubuf__ int32_t* pSJ = pI + (kS3Base >> 2U), *pSD = pI + ((kS3Base + 32768U) >> 2U);
    __ubuf__ int32_t* pTailStash = pI + (kP2TailStash >> 2U), *pTData = pTailStash + kTailHdrWords;
    uint32_t rdOff = 0U, rdIdx = 0U, rem = stashCnt;
    #pragma clang loop unroll(disable)
    while (rem > 0U) {
        const uint32_t curB = (rem < batchMax) ? rem : batchMax, bReps = (curB * K + 63U) >> 6U, rdStart = rdIdx;
        AscendC::ResetMask(); VecDupI(ubS3J, -1, bReps); VecDupF(ubS3D, kPosInf, bReps); pipe_barrier(PIPE_V);
        #pragma clang loop unroll(disable)
        for (uint32_t bq = 0U; bq < curB; ++bq) {
            const uint32_t takeAln8 = static_cast<uint32_t>(pTailStash[128U + rdIdx]);
            if (takeAln8 > 0U) {
                copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pSJ + bq * K), reinterpret_cast<__ubuf__ void*>(pTData + rdOff), 0, 1, static_cast<uint16_t>(takeAln8 >> 3U), 0, 0);
                copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pSD + bq * K), reinterpret_cast<__ubuf__ void*>(pTData + rdOff + takeAln8), 0, 1, static_cast<uint16_t>(takeAln8 >> 3U), 0, 0);
            }
            rdOff += 2U * takeAln8; ++rdIdx;
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        #pragma clang loop unroll(disable)
        for (uint32_t bq = 0U; bq < curB; ++bq) {
            const uint32_t oI = static_cast<uint32_t>(pTailStash[rdStart + bq]);
            CopyU2G_Ptr(idxBAddr, oI * K, pSJ + bq * K, K);
            CopyU2G_Ptr(distBAddr, oI * K, pSD + bq * K, K);
        }
        rem -= curB;
        if (rem > 0U) { AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0); }
    }
}

static __aicore__ inline uint32_t FindCellRangeSide(
    __gm__ const int32_t* gmCellHead, uint32_t totalCells, uint32_t bId, uint32_t blockNum, uint64_t totAtoms64)
{
    if (bId == 0U) return 0U;
    if (bId >= blockNum) return totalCells;
    const uint32_t safeBlk = (blockNum > 0U) ? blockNum : 1U;
    const uint32_t target = static_cast<uint32_t>((static_cast<uint64_t>(bId) * totAtoms64) / safeBlk);
    uint32_t lo = 0U, hi = totalCells;
    #pragma clang loop unroll(disable)
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1U;
        if (static_cast<uint32_t>(gmCellHead[mid]) < target) lo = mid + 1U;
        else hi = mid;
    }
    return lo;
}

static __aicore__ __attribute__((noinline, minsize)) void InitStage2CellCold(
    __ubuf__ int32_t* pI, GM_ADDR idxBAddr, uint32_t blkIdx, uint32_t blockNum)
{
    constexpr float kPosInf = __builtin_inff();
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    const uint32_t totalCells = pU[46], offCellHead = pU[50] + 2U * pU[48];
    const uint64_t totAtoms64 = (pI[82] > 0) ? static_cast<uint64_t>(pI[82]) : 0ULL;
    __gm__ const int32_t* gmCellHead = reinterpret_cast<__gm__ const int32_t*>(idxBAddr) + offCellHead;
    const bool valid = (pI[80] != 0 && totalCells > 0U);
    pU[84] = valid ? FindCellRangeSide(gmCellHead, totalCells, blkIdx, blockNum, totAtoms64) : 0U;
    pU[85] = valid ? FindCellRangeSide(gmCellHead, totalCells, blkIdx + 1U, blockNum, totAtoms64) : 0U;
    AscendC::PipeBarrier<PIPE_ALL>(); AscendC::ResetMask();
    VecDupI(AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, kP2Cand, 2048U), 0, 32U);
    VecDupI(AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, kP2NextOff, 1216U), -1, 1U);
    VecDupF(AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, kCoarseMask + 256U, 64U), 1.0f, 1U);
    vector_dup(pI + (kP2PackMeta >> 2U), int32_t(0), 1U, 1U, 1U, 8U, 0U);
    VecDupI(AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, kP2PackJ0, 1280U), -1, 20U);
    VecDupF(AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, kP2PackD0, 1280U), kPosInf, 20U);
    VecDupI(AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, kP2PackJ1, 1280U), -1, 20U);
    VecDupF(AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, kP2PackD1, 1280U), kPosInf, 20U);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    pU[kP2NextOff >> 2U] = 0xFFFFFFFEU;
    #pragma clang loop unroll(disable)
    for (uint32_t c = 0U; c < 8U; ++c) {
        pF[((kCoarseMask + 512U) >> 2U) + c] = -kPosInf;
        pI[((kCoarseMask + 544U) >> 2U) + c] = -1;
        pF[((kCoarseMask + 576U) >> 2U) + c] = 0.0f;
    }
    #pragma clang loop unroll(disable)
    for (uint32_t c = 0U; c < 64U; ++c) {
        pU[(kP2PadBoth >> 2U) + c] = (c < 20U) ? 0x80000000U : 0U;
        pU[((kP2PadBoth + 256U) >> 2U) + c] = (c < 20U) ? 0x7FFFFFFFU : 0U;
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
}

static __aicore__ __attribute__((noinline, minsize)) void PrepPass1TailCold(
    __ubuf__ int32_t* pI, GM_ADDR idxBAddr, uint32_t myTailOff, uint32_t myTailCnt)
{
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    __ubuf__ uint32_t* pTailQM = pU + (kP2TailQMeta >> 2U);
    AscendC::PipeBarrier<PIPE_ALL>(); AscendC::ResetMask();
    VecDupI(AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, kP2TailNum, 128U), 0, 2U);
    LoadGmPadPtr(pI + (kP2TailQMeta >> 2U), idxBAddr, pU[54] + myTailOff, myTailCnt, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    #pragma clang loop unroll(disable)
    for (uint32_t s = 0U; s < myTailCnt; ++s) {
        const uint32_t key = (pTailQM[s] << 8U) | s;
        uint32_t j = s;
        #pragma clang loop unroll(disable)
        while (j > 0U && pTailQM[j - 1U] > key) { pTailQM[j] = pTailQM[j - 1U]; --j; }
        pTailQM[j] = key;
    }
}

} // namespace NsCellLarge
} // namespace NsNeighborListPbc
