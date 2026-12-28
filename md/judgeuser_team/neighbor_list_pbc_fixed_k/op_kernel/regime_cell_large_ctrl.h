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

static __aicore__ inline uint32_t ClassifyActiveMask(
    __ubuf__ const uint32_t* pU, __ubuf__ const int32_t* pI, __ubuf__ uint32_t* pPackU,
    uint32_t activeMask, uint32_t actQ, uint32_t K, uint32_t& ovStart, uint32_t& s64Mask)
{
    __ubuf__ const uint64_t* pCqOv64 = reinterpret_cast<__ubuf__ const uint64_t*>(pU + (kCoarseMask >> 2U));
    __ubuf__ const uint32_t* pNear32 = pU + (kFD_NearMask >> 2U);
    __ubuf__ const uint32_t* pTie32 = pU + ((kFD_TmpMask + 256U) >> 2U);
    __ubuf__ const int32_t* pVCntI = pI + ((kFD_TmpMask + 512U) >> 2U);
    uint32_t exWorkCnt = 0U;
    ovStart = actQ; s64Mask = 0U;
    #pragma clang loop unroll(disable)
    while (activeMask != 0U) {
        const uint32_t q = static_cast<uint32_t>(__builtin_ctz(activeMask));
        activeMask &= (activeMask - 1U);
        const uint64_t ovWord = pCqOv64[q];
        if (__builtin_expect((ovWord & 0x8000000000000000ULL) != 0ULL, 0)) { ovStart = q; break; }
        if (__builtin_expect((ovWord & 0x80000000ULL) != 0ULL, 0)) { s64Mask |= (1U << q); continue; }
        const uint32_t vCnt = static_cast<uint32_t>(pVCntI[q]);
        uint32_t allTie = 0U, cutTie = 0U;
        if (vCnt >= 2U) {
            const uint32_t allLim = (vCnt - 1U < 31U) ? (vCnt - 1U) : 31U;
            const uint32_t cutLim = (allLim < K) ? allLim : K;
            allTie = pTie32[q] & ((1U << allLim) - 1U);
            cutTie = allTie & ((cutLim >= 32U) ? ~0U : ((1U << cutLim) - 1U));
        }
        if (__builtin_expect(pNear32[q] != 0U, 0)) {
            pPackU[256U + exWorkCnt * 2U] = q; pPackU[256U + exWorkCnt * 2U + 1U] = 4U; ++exWorkCnt;
        } else if (cutTie != 0U) {
            const bool kEdge = (K < 32U && ((allTie & (1U << (K - 1U))) != 0U));
            pPackU[256U + exWorkCnt * 2U] = q; pPackU[256U + exWorkCnt * 2U + 1U] = kEdge ? 4U : 1U;
            if (!kEdge) reinterpret_cast<__ubuf__ uint64_t*>(pPackU + 320U)[exWorkCnt] = static_cast<uint64_t>(allTie);
            ++exWorkCnt;
        }
    }
    return exWorkCnt;
}

static __aicore__ __attribute__((noinline, minsize)) bool HandleActivePrevSlabCold(
    __ubuf__ int32_t* pI, GM_ADDR posBAddr, GM_ADDR idxBAddr, GM_ADDR distBAddr, uint32_t cfgPack, float rCut)
{
    const uint32_t actQ = cfgPack & 0xFFU, actBuf = (cfgPack >> 8U) & 1U;
    const bool actUseGmOrig = ((cfgPack >> 9U) & 1U) != 0U, useFastVec = ((cfgPack >> 10U) & 1U) != 0U;
    const bool prevAllSafe = ((cfgPack >> 12U) & 1U) != 0U;
    const uint32_t actQDelta = (cfgPack >> 13U) & 7U, K = (cfgPack >> 16U) & 0xFFU;
    pI = UbPtr<int32_t>(0U);
    __ubuf__ uint32_t* pU = UbPtr<uint32_t>(0U);
    __ubuf__ float* pF = UbPtr<float>(0U);
    __ubuf__ const uint32_t* pComb32 = pU + (kFD_TmpMask >> 2U);
    uint32_t activeMask = 0U, ovStart = actQ, s64Mask = 0U;
    #pragma clang loop unroll(disable)
    for (uint32_t q = 0U; q < actQ; ++q) { if (pComb32[q] != 0U) activeMask |= (1U << q); }
    __ubuf__ uint32_t* pPackU = pU + (kP2PackMeta >> 2U);
    uint32_t exWorkCnt = ClassifyActiveMask(pU, pI, pPackU, activeMask, actQ, K, ovStart, s64Mask);
    bool setDirty = false;
    if (__builtin_expect(s64Mask != 0U, 0)) {
        const uint32_t s64Cfg = (K & 0xFFU) | ((actBuf & 1U) << 8U) | ((actUseGmOrig ? 1U : 0U) << 9U)
                              | ((exWorkCnt & 0xFFU) << 16U) | ((actQDelta & 7U) << 24U);
        exWorkCnt = EvalSurv64BatchCold(pI, idxBAddr, s64Mask, s64Cfg, pU[108], pF[109], pF[110]);
        setDirty = true;
    }
    if (__builtin_expect(ovStart < actQ, 0)) {
        if (useFastVec) { AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2); AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2); }
        UnpackSlabMeta(pU, pPackU);
        const uint32_t ovCfg = (K & 0xFFU) | ((actBuf & 1U) << 8U) | ((actUseGmOrig ? 1U : 0U) << 9U)
                             | ((ovStart & 0xFFU) << 16U) | ((actQ & 0xFFU) << 24U);
        pU[98] = exWorkCnt;
        exWorkCnt = EvalOverflowSlabVecCold(pI, posBAddr, idxBAddr, distBAddr, ovCfg, pU[108], rCut);
        setDirty = true;
    }
    if (__builtin_expect(exWorkCnt > 0U, 0)) {
        UnpackSlabMeta(pU, pPackU);
        const uint32_t exCfg = (exWorkCnt & 0xFFU) | ((actBuf & 1U) << 8U) | ((actUseGmOrig ? 1U : 0U) << 9U)
                             | ((useFastVec ? 1U : 0U) << 12U) | ((prevAllSafe ? 1U : 0U) << 13U) | ((K & 0xFFU) << 16U);
        if (ResolveExactWorkCold(pI, posBAddr, idxBAddr, distBAddr, exCfg, pU[108], rCut)) setDirty = true;
    }
    return setDirty;
}

static __aicore__ __attribute__((noinline, minsize)) bool RunStage1Cold(
    __ubuf__ int32_t* pI, GM_ADDR posBAddr, GM_ADDR idxBAddr, GM_ADDR distBAddr,
    uint32_t cfgPack, uint32_t curGmQBase, float rCut)
{
    const uint32_t curQ = cfgPack & 0xFFU, curBuf = (cfgPack >> 8U) & 1U;
    const bool useDirectPen = ((cfgPack >> 9U) & 1U) != 0U;
    const uint32_t pass = (cfgPack >> 10U) & 1U;
    const bool cellListOk = ((cfgPack >> 11U) & 1U) != 0U, isOrtho = ((cfgPack >> 12U) & 1U) != 0U;
    const uint32_t K = (cfgPack >> 16U) & 0xFFU;
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI), *pPackU = pU + (kP2PackMeta >> 2U);
    UnpackSlabMeta(pU, pPackU);
    uint32_t exWorkCnt = 0U;
    bool setDirty = false;
    if (pass == 0U && cellListOk && isOrtho) {
        pU[98] = 0U;
        exWorkCnt = EvalOverflowSlabVecCold(pI, posBAddr, idxBAddr, distBAddr,
            (K & 0xFFU) | ((curBuf & 1U) << 8U) | ((useDirectPen ? 1U : 0U) << 9U) | ((curQ & 0xFFU) << 24U), curGmQBase, rCut);
        setDirty = true;
    } else {
        const uint32_t fbM = cellListOk ? 2U : 3U;
        #pragma clang loop unroll(disable)
        for (uint32_t q = 0U; q < curQ; ++q) { pPackU[256U + exWorkCnt * 2U] = q; pPackU[256U + exWorkCnt * 2U + 1U] = fbM; ++exWorkCnt; }
    }
    if (exWorkCnt > 0U) {
        const uint32_t exCfg = (exWorkCnt & 0xFFU) | ((curBuf & 1U) << 8U) | ((useDirectPen ? 1U : 0U) << 9U)
                             | ((pass & 1U) << 10U) | (1U << 11U) | ((K & 0xFFU) << 16U);
        if (ResolveExactWorkCold(pI, posBAddr, idxBAddr, distBAddr, exCfg, curGmQBase, rCut)) setDirty = true;
    }
    return setDirty;
}

static __aicore__ __attribute__((noinline, minsize)) uint32_t FinishPass0Cold(
    __ubuf__ int32_t* pI, GM_ADDR idxBAddr, GM_ADDR distBAddr, uint32_t mySpill, uint32_t stashCnt, uint32_t cfgPack)
{
    const uint32_t blkIdx = cfgPack & 0x3FU, blockNum = (cfgPack >> 6U) & 0x3FU, K = (cfgPack >> 12U) & 0xFFU;
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    const uint32_t cAln = pU[47], offCellHead = pU[50] + 2U * pU[48];
    if (mySpill != 0U) {
        pI[64U] = 1;
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        StoreGmBytePtr(idxBAddr, offCellHead + cAln + 16U + blkIdx, pI + 64U, 1U);
    }
    AscendC::PipeBarrier<PIPE_ALL>(); AscendC::SyncAll<true>();
    if (((cfgPack >> 20U) & 1U) == 0U) return 0U;
    CopyG2U_Ptr(pI + (kP2ColHeads >> 2U), idxBAddr, offCellHead + cAln + 16U, 48U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    __ubuf__ const uint32_t* pColHeads = pU + (kP2ColHeads >> 2U);
    uint32_t anySpill = 0U;
    #pragma clang loop unroll(disable)
    for (uint32_t c = 0U; c < blockNum; ++c) anySpill |= pColHeads[c];
    AscendC::SyncAll<true>();
    if (anySpill == 0U) CommitTailStashCold(pI, idxBAddr, distBAddr, stashCnt, K);
    return anySpill;
}

static __aicore__ inline void InitStage2StartCell(__ubuf__ uint32_t* pU, uint32_t blockNum, bool cellListOk, int32_t gy, int32_t gz)
{
    const uint32_t safeGy = (gy > 0) ? static_cast<uint32_t>(gy) : 1U;
    const uint32_t safeGz = (gz > 0) ? static_cast<uint32_t>(gz) : 1U;
    const uint32_t safeBlk = (blockNum > 0U) ? blockNum : 1U;
    const uint32_t cStepP2 = (((pU[47] + safeBlk - 1U) / safeBlk) + 7U) & ~7U;
    const uint32_t safeCStep = (cStepP2 > 0U) ? cStepP2 : 1U;
    uint32_t p0Col = 0U, p0Cx = 0U, p0Cy = 0U, p0Cz = 0U, nextCstepCid = cStepP2;
    if (cellListOk && pU[85] > pU[84]) {
        const uint32_t cs = pU[84];
        p0Col = cs / safeGz; p0Cz = cs - p0Col * safeGz;
        p0Cx = p0Col / safeGy; p0Cy = p0Col - p0Cx * safeGy;
        nextCstepCid = ((cs / safeCStep) + 1U) * cStepP2;
    }
    pU[113] = p0Col; pU[114] = p0Cx; pU[115] = p0Cy; pU[116] = p0Cz; pU[117] = cStepP2; pU[118] = nextCstepCid;
}

static __aicore__ inline void InitStage2BoxParams(__ubuf__ int32_t* pI, uint32_t blockNum, float rCut)
{
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    const int32_t gx = static_cast<int32_t>(pU[43]), gy = static_cast<int32_t>(pU[44]), gz = static_cast<int32_t>(pU[45]);
    const bool cellListOk = (pI[80] != 0), isOrtho = (pF[9] > 0.5f);
    const bool safeHalf = (rCut < 0.48f * pF[14]);
    const bool fastShift = isOrtho && (pI[81] == 0) && (gx >= 5) && (gy >= 5) && (gz >= 5) && (pF[73] < 1.0e5f);
    const float nearTol = (rCut * 3.5e-7f > 1.8e-6f) ? (rCut * 3.5e-7f) : 1.8e-6f;
    pF[101] = nearTol; pF[102] = (rCut + 0.01f) * (rCut + 0.01f); pF[103] = -pF[8]; pF[104] = rCut;
    pF[109] = rCut * rCut; pF[110] = 2.0f * rCut * nearTol + 1.0e-5f;
    InitStage2StartCell(pU, blockNum, cellListOk, gy, gz);
    pU[119] = (cellListOk ? 1U : 0U) | (isOrtho ? 2U : 0U) | (safeHalf ? 4U : 0U) | (fastShift ? 8U : 0U)
            | ((static_cast<uint32_t>((gx >= 3) ? 3 : gx) & 0xFU) << 8U) | ((static_cast<uint32_t>((gy >= 3) ? 3 : gy) & 0xFU) << 12U);
}

static __aicore__ __attribute__((noinline, minsize)) void PrepareBatchCellCold(
    __ubuf__ int32_t* pI, GM_ADDR posBAddr, GM_ADDR boxBAddr, GM_ADDR idxBAddr,
    GM_ADDR distBAddr, uint64_t packedNR, uint32_t packedBaseBlk)
{
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    const uint32_t N = static_cast<uint32_t>(packedNR >> 32U);
    pU[127] = static_cast<uint32_t>(packedNR & 0xFFFFFFFFULL);
    const float rCut = pF[127];
    const uint32_t K = packedBaseBlk & 0xFFU, blockNum = (packedBaseBlk >> 8U) & 0x3FU;
    const uint32_t blkIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
    InitCellGridMetaCommon(pI, boxBAddr, N, K, rCut, blockNum, packedBaseBlk >> 16U);
    const uint32_t aPerCore = pU[49], qSafeEnd = pU[52], tailRows = N - qSafeEnd;
    const uint32_t aStart = blkIdx * aPerCore;
    const uint32_t aEnd = (aStart < N) ? (((aStart + aPerCore) < N) ? (aStart + aPerCore) : N) : aStart;
    RunCellStage1ACold(pI, posBAddr, idxBAddr, distBAddr, N, blkIdx, blockNum);
    AscendC::SyncAll<true>();
    RunCellStage1BCold(pI, idxBAddr, distBAddr, blkIdx, blockNum);
    AscendC::SyncAll<true>();
    dcci(reinterpret_cast<__gm__ int64_t*>(posBAddr), cache_line_t::ENTIRE_DATA_CACHE, dcci_dst_t::CACHELINE_OUT);
    const uint32_t safeBlk = (blockNum > 0U) ? blockNum : 1U;
    const uint32_t tailStep = (((tailRows + safeBlk - 1U) / safeBlk) + 7U) & ~7U, myTailOff = blkIdx * tailStep;
    const uint32_t myTailEnd = (myTailOff < tailRows) ? (((myTailOff + tailStep) < tailRows) ? (myTailOff + tailStep) : tailRows) : myTailOff;
    pU[83] = qSafeEnd + myTailOff; pU[86] = 0U; pU[87] = 0U; pU[88] = 0U;
    pU[89] = myTailOff; pU[90] = myTailEnd - myTailOff; pU[91] = aStart; pU[92] = aEnd - aStart;
    InitStage2CellCold(pI, idxBAddr, blkIdx, blockNum);
    InitStage2BoxParams(pI, blockNum, rCut);
}

static __aicore__ __attribute__((noinline, minsize)) void RunNoCellFallbackCold(
    __ubuf__ int32_t* pI, GM_ADDR posBAddr, GM_ADDR idxBAddr, GM_ADDR distBAddr,
    GM_ADDR numBAddr, uint32_t cfgPack, float rCut)
{
    const uint32_t K = (cfgPack >> 12U) & 0xFFU, isOrthoBit = ((cfgPack >> 20U) & 1U) << 12U;
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI), *pPackU = pU + (kP2PackMeta >> 2U);
    const uint32_t N = pU[40], aStart = pU[91], aCount = pU[92];
    bool mte3Pend[2] = {false, false}, hasPrevPending = false;
    uint32_t ppBuf = 0U, prevBuf = 0U;
    #pragma clang loop unroll(disable)
    for (uint32_t item = 0U; item <= aCount; ++item) {
        if (hasPrevPending) FlushPrevPackMte3(hasPrevPending, false, true, false, 0U, prevBuf, 1U, mte3Pend, pI, numBAddr, idxBAddr, distBAddr, K, N);
        if (item >= aCount) break;
        const uint32_t curBuf = ppBuf;
        pPackU[(curBuf == 0U) ? 208U : 224U] = aStart + item;
        WaitMte3Slot(mte3Pend, curBuf);
        pU[111] = 0U; pU[112] = 0U;
        RunStage1Cold(pI, posBAddr, idxBAddr, distBAddr, 1U | ((curBuf & 1U) << 8U) | isOrthoBit | ((K & 0xFFU) << 16U), 0U, rCut);
        prevBuf = curBuf; hasPrevPending = true; ppBuf ^= 1U;
    }
    WaitAllMte3(mte3Pend);
    FinishPass0Cold(pI, idxBAddr, distBAddr, pU[88], pU[87], cfgPack & 0xFFFFFU);
    AscendC::PipeBarrier<PIPE_ALL>();
}

static __aicore__ inline void RunPass1SpillLoop(
    __ubuf__ int32_t* pI, GM_ADDR posBAddr, GM_ADDR idxBAddr, GM_ADDR distBAddr,
    uint32_t myTailCnt, uint32_t K, float rCut)
{
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    const int32_t gy = static_cast<int32_t>(pU[44]), gz = static_cast<int32_t>(pU[45]);
    const int32_t safeGy = (gy > 0) ? gy : 1, safeGz = (gz > 0) ? gz : 1;
    const uint32_t flags = pU[119], oxCnt = (flags >> 8U) & 0xFU, oyCnt = (flags >> 12U) & 0xFU;
    const bool isOrtho = ((flags & 2U) != 0U), fastShift = ((flags & 8U) != 0U);
    __ubuf__ const uint32_t* pTailQM = pU + (kP2TailQMeta >> 2U);
    int32_t cachedCol = -1;
    uint32_t itemEnd = 0U;
    #pragma clang loop unroll(disable)
    for (uint32_t item = 0U; item < myTailCnt; item = itemEnd) {
        itemEnd = item + 1U;
        const int32_t cid0 = static_cast<int32_t>(pTailQM[item] >> 8U);
        const int32_t curCol = cid0 / safeGz, cz0 = cid0 - curCol * gz, cx = curCol / safeGy, cy = curCol - cx * gy;
        if (curCol != cachedCol) {
            cachedCol = curCol;
            const uint32_t lcCfg = (static_cast<uint32_t>(cx) & 0xFFU) | ((static_cast<uint32_t>(cy) & 0xFFU) << 8U)
                | ((oxCnt & 0xFU) << 16U) | ((oyCnt & 0xFU) << 20U) | (1U << 24U) | ((fastShift ? 1U : 0U) << 25U);
            LoadColPencilCold(pI, idxBAddr, distBAddr, lcCfg, fastShift ? 0x49742400 : 0);
        }
        #pragma clang loop unroll(disable)
        while (itemEnd < myTailCnt && static_cast<int32_t>(pTailQM[itemEnd] >> 8U) == cid0) ++itemEnd;
        int32_t loB = 0, loE = gz, hiB = 0, hiE = 0;
        if (gz > 3) {
            if (cz0 == 0) { loE = 2; hiB = gz - 1; hiE = gz; }
            else if (cz0 == gz - 1) { loE = 1; hiB = cz0 - 1; hiE = gz; }
            else { loB = cz0 - 1; loE = cz0 + 2; }
        }
        pU[100] = item;
        pU[111] = (static_cast<uint32_t>(cx) & 0x3FU) | ((static_cast<uint32_t>(cy) & 0x3FU) << 6U)
                | ((static_cast<uint32_t>(loB) & 0x3FU) << 12U) | ((static_cast<uint32_t>(loE) & 0x3FU) << 18U);
        pU[112] = (static_cast<uint32_t>(hiB) & 0x3FU) | ((static_cast<uint32_t>(hiE) & 0x3FU) << 6U)
                | ((oxCnt & 0xFU) << 12U) | ((oyCnt & 0xFU) << 16U);
        for (uint32_t qCursor = 0U, qTotal = itemEnd - item; qCursor < qTotal; ) {
            qCursor = GatherQuerySlowCold(pI, idxBAddr, 2U | (208U << 8U), qTotal, qCursor, 0U, 0U);
            if (pU[96] == 0U) continue;
            const uint32_t s1Cfg = (pU[96] & 0xFFU) | (1U << 10U) | (1U << 11U) | ((isOrtho ? 1U : 0U) << 12U) | ((K & 0xFFU) << 16U);
            RunStage1Cold(pI, posBAddr, idxBAddr, distBAddr, s1Cfg, 0U, rCut);
        }
    }
}

static __aicore__ __attribute__((noinline, minsize)) void FinishPass0AndSpillCold(
    __ubuf__ int32_t* pI, GM_ADDR posBAddr, GM_ADDR idxBAddr, GM_ADDR distBAddr,
    GM_ADDR numBAddr, uint32_t cfgPack, float rCut)
{
    const uint32_t K = (cfgPack >> 12U) & 0xFFU;
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    const uint32_t anySpill = FinishPass0Cold(pI, idxBAddr, distBAddr, pU[88], pU[87], (cfgPack & 0xFFFFFU) | (1U << 20U));
    if (__builtin_expect(anySpill != 0U, 0)) {
        const uint32_t myTailStart = pU[83], myTailOff = pU[89], myTailCnt = pU[90];
        if (myTailCnt > 0U) {
            PrepPass1TailCold(pI, idxBAddr, myTailOff, myTailCnt);
            RunPass1SpillLoop(pI, posBAddr, idxBAddr, distBAddr, myTailCnt, K, rCut);
        }
        AscendC::PipeBarrier<PIPE_ALL>(); AscendC::SyncAll<true>();
        if (myTailCnt > 0U) {
            StoreGmBytePtr(idxBAddr, myTailStart * K, pI + (kP2TailBoth >> 2U), myTailCnt * K);
            StoreGmBytePtr(distBAddr, myTailStart * K, pI + (kP2TailBoth >> 2U) + 6144U, myTailCnt * K);
            StoreGmBytePtr(numBAddr, myTailStart, pI + (kP2TailNum >> 2U), myTailCnt);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace NsCellLarge
} // namespace NsNeighborListPbc
