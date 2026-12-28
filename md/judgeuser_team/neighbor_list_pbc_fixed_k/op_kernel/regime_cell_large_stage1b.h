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

static __aicore__ inline void Stage1BReduceMeta(
    __ubuf__ int32_t* pI, GM_ADDR idxBAddr, uint32_t blkIdx, uint32_t blockNum, uint32_t offCoreMeta,
    uint32_t& myActual, int32_t& myAtomBase, int32_t& totalPaddedN, int32_t& anyNeedWrap, bool& cellListOk)
{
    CopyG2U_Ptr(pI + (kP1B_MetaAll >> 2U), idxBAddr, offCoreMeta, blockNum * 128U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0); AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    __ubuf__ int32_t* pMetaAll = pI + (kP1B_MetaAll >> 2U);
    __ubuf__ int32_t* pInI = pI + (kP1B_In >> 2U), *pOutI = pI + (kP1B_Out >> 2U);
    AscendC::LocalTensor<uint32_t> ubInU(AscendC::TPosition::VECCALC, kP1B_In, 4096U);
    set_vector_mask(~0ULL, ~0ULL);
    const uint8_t blkNum8 = static_cast<uint8_t>(blockNum);
    vadds(pOutI, pMetaAll, int32_t(0), blkNum8, 1U, 1U, 8U, 16U);
    vadds(pInI, pMetaAll, int32_t(7), blkNum8, 1U, 1U, 8U, 16U); pipe_barrier(PIPE_V);
    AscendC::ShiftRight(ubInU, ubInU, 3U, 64, blkNum8, {1, 1, 8, 8}); pipe_barrier(PIPE_V);
    AscendC::ShiftLeft(ubInU, ubInU, 3U, 64, blkNum8, {1, 1, 8, 8}); pipe_barrier(PIPE_V);
    for (uint32_t remB = blockNum; remB > 1U; ) {
        const uint32_t half = remB >> 1U, odd = remB & 1U, off = (half + odd) << 6U;
        vadd(pOutI, pOutI, pOutI + off, static_cast<uint8_t>(half), 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(pInI, pInI, pInI + off, static_cast<uint8_t>(half), 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V); remB = half + odd;
    }
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    uint32_t maxCoreInAln = 0U; myActual = 0U; myAtomBase = 0; totalPaddedN = 0; anyNeedWrap = 0;
    #pragma clang loop unroll(disable)
    for (uint32_t p = 0U; p < blockNum; ++p) {
        const uint32_t sAct = static_cast<uint32_t>(pOutI[p]), sAln = static_cast<uint32_t>(pInI[p]);
        if (sAln > maxCoreInAln) maxCoreInAln = sAln;
        if (p == blkIdx) myActual = sAct;
        const int32_t curP = static_cast<int32_t>((sAct + 7U) & ~7U);
        if (p < blkIdx) myAtomBase += curP;
        totalPaddedN += curP;
        anyNeedWrap |= pMetaAll[p * 128U + 63U];
    }
    cellListOk = (maxCoreInAln <= 4032U);
}

static __aicore__ inline uint32_t Stage1BLoadChannels(
    __ubuf__ int32_t* pI, GM_ADDR idxBAddr, GM_ADDR distBAddr,
    uint32_t blkIdx, uint32_t blockNum, uint32_t aStride, uint32_t offSegPack)
{
    __ubuf__ int32_t* pMetaAll = pI + (kP1B_MetaAll >> 2U);
    uint32_t inOffAln = 0U;
    #pragma clang loop unroll(disable)
    for (uint32_t ch = 0U; ch < 4U; ++ch) {
        GM_ADDR gAddr = (ch < 3U) ? distBAddr : idxBAddr;
        const uint32_t gBase = (ch < 3U) ? (ch * blockNum * aStride) : offSegPack;
        __ubuf__ int32_t* pChDst = pI + (kP1B_In >> 2U) + ch * kP1B_Cap;
        set_mov_pad_val(static_cast<uint64_t>(static_cast<uint32_t>((ch == 3U) ? -1 : 0)));
        uint32_t curOff = 0U;
        #pragma clang loop unroll(disable)
        for (uint32_t c = 0U; c < blockNum; ++c) {
            const uint32_t cnt = static_cast<uint32_t>(pMetaAll[c * 128U + blkIdx]);
            if (cnt == 0U) continue;
            copy_gm_to_ubuf_align_b32(pChDst + curOff,
                                      reinterpret_cast<__gm__ int32_t*>(gAddr) + gBase + c * aStride + static_cast<uint32_t>(pMetaAll[c * 128U + 64U + blkIdx]),
                                      0, 1, cnt * 4U, 0, static_cast<uint8_t>((8U - (cnt & 7U)) & 7U), 0, 0);
            curOff += (cnt + 7U) & ~7U;
        }
        inOffAln = curOff;
    }
    return inOffAln;
}

static __aicore__ inline void Stage1BBuildLocPref(
    __ubuf__ float* pF, __ubuf__ int32_t* pI, uint32_t myActual, uint32_t myC)
{
    __ubuf__ int32_t* pLocPref = pI + (kP1B_LocPref >> 2U);
    __ubuf__ const float* pNegLcF = pF + (kP1B_MetaAll >> 2U);
    uint32_t prevLc = static_cast<uint32_t>(-static_cast<int32_t>(pNegLcF[0]));
    if (prevLc >= myC) prevLc = myC - 1U;
    #pragma clang loop unroll(disable)
    for (uint32_t c = 0U; c <= prevLc; ++c) pLocPref[c] = 0;
    if (myActual >= 2U) {
        __ubuf__ const uint64_t* pDiffM64 = reinterpret_cast<__ubuf__ const uint64_t*>(pI + (kP1B_LocHist >> 2U));
        const uint32_t nTrans = myActual - 1U, nMaskW = (nTrans + 63U) >> 6U;
        #pragma clang loop unroll(disable)
        for (uint32_t w = 0U; w < nMaskW; ++w) {
            uint64_t mw = pDiffM64[w];
            const uint32_t baseBit = w << 6U;
            if (baseBit + 64U > nTrans) mw &= ((1ULL << (nTrans - baseBit)) - 1ULL);
            #pragma clang loop unroll(disable)
            while (mw != 0ULL) {
                const uint32_t pos = baseBit + static_cast<uint32_t>(__builtin_ctzll(mw)) + 1U;
                mw &= (mw - 1ULL);
                uint32_t lc = static_cast<uint32_t>(-static_cast<int32_t>(pNegLcF[pos]));
                if (lc >= myC) lc = myC - 1U;
                #pragma clang loop unroll(disable)
                for (uint32_t c = prevLc + 1U; c <= lc; ++c) pLocPref[c] = static_cast<int32_t>(pos);
                prevLc = lc;
            }
        }
    }
    #pragma clang loop unroll(disable)
    for (uint32_t c = prevLc + 1U; c < myC; ++c) pLocPref[c] = static_cast<int32_t>(myActual);
}

static __aicore__ inline void Stage1BBuildDiffMask(__ubuf__ int32_t* pI, __ubuf__ float* pF, __ubuf__ uint32_t* pU, uint32_t myActual)
{
    if (myActual < 2U) return;
    float posHalf1B = 0.5f;
    set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(myActual));
    vreducev2(pU + (kP1B_Out >> 2U), pU + (kP1B_MetaAll >> 2U), pU + (kP1B_ChunkSum >> 2U), 1, 1, 0, 8, 0); pipe_barrier(PIPE_V);
    set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
    const uint8_t actReps8 = static_cast<uint8_t>((myActual + 63U) >> 6U);
    vsub(pF + (kP1B_Out >> 2U), pF + (kP1B_MetaAll >> 2U), pF + (kP1B_Out >> 2U), actReps8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vcmpvs_gt(reinterpret_cast<__ubuf__ uint8_t*>(pI) + kP1B_LocHist, pF + (kP1B_Out >> 2U), posHalf1B, actReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
}

static __aicore__ inline void Stage1BSortAndGather(
    __ubuf__ int32_t* pI, uint32_t myActual, uint32_t myOutAln8, uint32_t inOffAln, uint32_t myC, int32_t xPadBits1B)
{
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    const uint32_t sortN1B = (inOffAln + 63U) & ~63U, sortReps1B = sortN1B >> 6U;
    const uint8_t sortReps1B8 = static_cast<uint8_t>(sortReps1B);
    AscendC::LocalTensor<int32_t> ubGathOffI(AscendC::TPosition::VECCALC, kP1B_GathOff, kP1B_Cap);
    InitLinearRamp(ubGathOffI, pI + (kP1B_GathOff >> 2U), 1, sortN1B);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::LocalTensor<uint32_t> ubInPackU(AscendC::TPosition::VECCALC, kP1B_In + 3U * kP1B_Cap * 4U, kP1B_Cap);
    AscendC::LocalTensor<uint32_t> ubNegLcU(AscendC::TPosition::VECCALC, kP1B_MetaAll, 4096U);
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::ShiftRight(ubNegLcU, ubInPackU, 20U, 64, sortReps1B8, {1, 1, 8, 8}); pipe_barrier(PIPE_V);
    VecCastI2F(ubNegLcU.ReinterpretCast<float>(), ubNegLcU.ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_RINT, sortReps1B); pipe_barrier(PIPE_V);
    float negOne1B = -1.0f;
    vmuls(pF + (kP1B_MetaAll >> 2U), pF + (kP1B_MetaAll >> 2U), negOne1B, sortReps1B8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    const uint32_t fin = SortRowCell(pF, kP1B_MetaAll, kP1B_GathOff, kP1B_Out, kP1B_Out + 33024U, sortN1B);
    set_vector_mask(~0ULL, ~0ULL);
    vreducev2(pU + (kP1B_MetaAll >> 2U), pU + (fin >> 2U), pU + (fin >> 2U), static_cast<uint8_t>(sortN1B >> 5U), 1U, 1U, 8U, 0U);
    vreducev2(pU + (kP1B_GathOff >> 2U), pU + (fin >> 2U), pU + (fin >> 2U), static_cast<uint8_t>(sortN1B >> 5U), 1U, 2U, 8U, 0U); pipe_barrier(PIPE_V);
    Stage1BBuildDiffMask(pI, pF, pU, myActual);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    const uint8_t outReps8 = static_cast<uint8_t>((myOutAln8 + 63U) >> 6U), inReps8 = static_cast<uint8_t>((inOffAln + 63U) >> 6U);
    AscendC::ShiftLeft(ubInPackU, ubInPackU, 12U, 64, inReps8, {1, 1, 8, 8});
    AscendC::ShiftLeft(ubGathOffI.ReinterpretCast<uint32_t>(), ubGathOffI.ReinterpretCast<uint32_t>(), 2U, 64, outReps8, {1, 1, 8, 8}); pipe_barrier(PIPE_V);
    AscendC::ShiftRight(ubInPackU, ubInPackU, 12U, 64, inReps8, {1, 1, 8, 8}); pipe_barrier(PIPE_V);
    #pragma clang loop unroll(disable)
    for (uint32_t ch = 0U; ch < 4U; ++ch) {
        vgather(pU + (kP1B_Out >> 2U) + ch * kP1B_Cap, pU + (kP1B_GathOff >> 2U),
                static_cast<uint32_t>(reinterpret_cast<uintptr_t>(pU + (kP1B_In >> 2U) + ch * kP1B_Cap)), 8U, outReps8);
    }
    pipe_barrier(PIPE_V); AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    Stage1BBuildLocPref(pF, pI, myActual, myC);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    __ubuf__ int32_t* pOutI = pI + (kP1B_Out >> 2U);
    #pragma clang loop unroll(disable)
    for (uint32_t k = myActual; k < myOutAln8; ++k) {
        pOutI[k] = xPadBits1B; pOutI[kP1B_Cap + k] = 0; pOutI[2U * kP1B_Cap + k] = 0; pOutI[3U * kP1B_Cap + k] = -1;
    }
}

static __aicore__ inline void Stage1BWriteOutputs(
    __ubuf__ int32_t* pI, GM_ADDR idxBAddr, GM_ADDR distBAddr, uint32_t blkIdx,
    uint32_t cBeg, uint32_t myC, uint32_t myOutAln8, int32_t myAtomBase, int32_t totalPaddedN)
{
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    const uint32_t totalCells = pU[46], cAln = pU[47], nAln = pU[48];
    const uint32_t offSortedZ = pU[50], offSortedJ = offSortedZ + nAln, offCellHead = offSortedJ + nAln;
    const uint32_t offSortedX = pU[51], offSortedY = offSortedX + nAln;
    AscendC::LocalTensor<int32_t> ubLocPref(AscendC::TPosition::VECCALC, kP1B_LocPref, 640U);
    AscendC::LocalTensor<int32_t> ubChunkSum(AscendC::TPosition::VECCALC, kP1B_ChunkSum, 640U);
    AscendC::PipeBarrier<PIPE_ALL>();
    if (myC > 0U) {
        if (myAtomBase != 0) {
            VecAddsI(ubLocPref, ubLocPref, myAtomBase, (myC + 63U) >> 6U);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        }
        CopyU2G_Ptr(idxBAddr, offCellHead + cBeg, pI + (kP1B_LocPref >> 2U), myC);
    }
    if (blkIdx == 0U) {
        AscendC::PipeBarrier<PIPE_ALL>();
        VecDupI(ubChunkSum[576], 0, 1U);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        CopyU2G_Ptr(idxBAddr, offCellHead + cAln + 16U, pI + (kP1B_ChunkSum >> 2U) + 576U, 48U);
        if (totalCells == cAln) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            VecDupI(ubChunkSum[576], totalPaddedN, 1U);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            CopyU2G_Ptr(idxBAddr, offCellHead + cAln, pI + (kP1B_ChunkSum >> 2U) + 576U, 8U);
        }
    }
    if (myOutAln8 > 0U) {
        const uint32_t dstOff = static_cast<uint32_t>(myAtomBase);
        #pragma clang loop unroll(disable)
        for (uint32_t ch = 0U; ch < 4U; ++ch) {
            const uint32_t gBase = (ch == 0U) ? offSortedX : ((ch == 1U) ? offSortedY : ((ch == 2U) ? offSortedZ : offSortedJ));
            CopyU2G_Ptr((ch < 2U) ? distBAddr : idxBAddr, gBase + dstOff, pI + (kP1B_Out >> 2U) + ch * kP1B_Cap, myOutAln8);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

static __aicore__ __attribute__((noinline, minsize)) void RunCellStage1BCold(
    __ubuf__ int32_t* pI, GM_ADDR idxBAddr, GM_ADDR distBAddr, uint32_t blkIdx, uint32_t blockNum)
{
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    const uint32_t safeBlk = (blockNum > 0U) ? blockNum : 1U;
    const uint32_t cAln = pU[47], cStep = (((cAln + safeBlk - 1U) / safeBlk) + 7U) & ~7U;
    const uint32_t offCoreMeta = blockNum * 16U, offSegPack = offCoreMeta + blockNum * 128U;
    bool cellListOk = false;
    uint32_t myActual = 0U;
    int32_t myAtomBase = 0, totalPaddedN = 0, anyNeedWrap = 0;
    Stage1BReduceMeta(pI, idxBAddr, blkIdx, blockNum, offCoreMeta, myActual, myAtomBase, totalPaddedN, anyNeedWrap, cellListOk);
    if (cellListOk) {
        const uint32_t cBeg = blkIdx * cStep;
        const uint32_t cEnd = (cBeg < cAln) ? (((cBeg + cStep) < cAln) ? (cBeg + cStep) : cAln) : cBeg;
        const uint32_t myC = cEnd - cBeg, myOutAln8 = (myActual + 7U) & ~7U;
        const bool fastShift1B = (pF[9] > 0.5f) && (anyNeedWrap == 0) && (static_cast<int32_t>(pU[43]) >= 5)
                              && (static_cast<int32_t>(pU[44]) >= 5) && (static_cast<int32_t>(pU[45]) >= 5) && (pF[73] < 1.0e5f);
        AscendC::PipeBarrier<PIPE_ALL>(); set_vector_mask(~0ULL, ~0ULL);
        vector_dup(pI + (kP1B_In >> 2U) + 3U * kP1B_Cap, int32_t(-1), 64U, 1U, 1U, 8U, 0U);
        vector_dup(pI + (kP1B_ChunkSum >> 2U), int32_t(-1), 2U, 1U, 1U, 8U, 0U);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        const uint32_t inOffAln = (myC > 0U && myActual > 0U) ? Stage1BLoadChannels(pI, idxBAddr, distBAddr, blkIdx, blockNum, pU[53], offSegPack) : 0U;
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        pU[kP1B_ChunkSum >> 2U] = 0xFFFFFFFEU;
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        if (myActual > 0U && inOffAln > 0U) Stage1BSortAndGather(pI, myActual, myOutAln8, inOffAln, myC, fastShift1B ? 0x49742400 : 0);
        else {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            #pragma clang loop unroll(disable)
            for (uint32_t c = 0U; c < myC; ++c) pI[(kP1B_LocPref >> 2U) + c] = 0;
        }
        Stage1BWriteOutputs(pI, idxBAddr, distBAddr, blkIdx, cBeg, myC, myOutAln8, myAtomBase, totalPaddedN);
    }
    pI[80] = cellListOk ? 1 : 0; pI[81] = anyNeedWrap; pI[82] = totalPaddedN;
}

} // namespace NsCellLarge
} // namespace NsNeighborListPbc
