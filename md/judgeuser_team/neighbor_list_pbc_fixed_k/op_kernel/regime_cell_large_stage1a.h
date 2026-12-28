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

static __aicore__ inline void ShrinkGridToCap(int32_t& gx, int32_t& gy, int32_t& gz, uint32_t effMaxCells)
{
    #pragma clang loop unroll(disable)
    while (static_cast<uint32_t>(gx * gy * gz) > effMaxCells) {
        if (gx >= gy && gx >= gz && gx > 1) --gx;
        else if (gy >= gz && gy > 1) --gy;
        else if (gz > 1) --gz;
        else break;
    }
}

static __aicore__ __attribute__((noinline, minsize)) void InitCellGridMetaCommon(
    __ubuf__ int32_t* pI, GM_ADDR boxBAddr, uint32_t N, uint32_t K,
    float rCut, uint32_t blockNum, uint32_t maxCellsCap)
{
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    const uint32_t safeBlk = (blockNum > 0U) ? blockNum : 1U;
    const uint32_t aPerCore = (((N + safeBlk - 1U) / safeBlk) + 7U) & ~7U;
    const uint32_t aStride = (aPerCore + safeBlk * 8U + 63U) & ~63U;
    const uint32_t nAln = (N + safeBlk * 8U + 63U) & ~63U;
    AscendC::PipeBarrier<PIPE_ALL>(); AscendC::ResetMask();
    LoadGmPadPtr(pI, boxBAddr, 0U, 9U, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    ComputeBoxMetaPtr(pF, rCut);
    const float scale = (1.0f - 2.0e-3f) / rCut;
    #pragma clang loop unroll(disable)
    for (uint32_t a = 0U; a < 3U; ++a) {
        int32_t g = static_cast<int32_t>(pF[11U + a] * scale);
        pU[43U + a] = static_cast<uint32_t>((g < 1) ? 1 : ((g > 32) ? 32 : g));
    }
    const float boxVol = pF[11] * pF[12] * pF[13];
    const float rhoCell = (boxVol > 0.0f) ? (static_cast<float>(static_cast<int32_t>(N)) * rCut * rCut * rCut / boxVol) : 0.0f;
    const uint32_t rawEff = N / ((rhoCell >= 5.0f) ? 4U : 7U);
    int32_t gx = static_cast<int32_t>(pU[43]), gy = static_cast<int32_t>(pU[44]), gz = static_cast<int32_t>(pU[45]);
    ShrinkGridToCap(gx, gy, gz, (rawEff < 1U) ? 1U : ((rawEff > maxCellsCap) ? maxCellsCap : rawEff));
    const uint32_t totalCells = static_cast<uint32_t>(gx * gy * gz), cAln = (totalCells + 63U) & ~63U;
    const uint64_t totalCap64 = static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
    const uint32_t kDen = (K > 1U) ? (K - 1U) : 1U, safeK = (K > 0U) ? K : 1U;
    const uint32_t tailCidCap = static_cast<uint32_t>((((2ULL * nAln + cAln + 128ULL + kDen - 1ULL) / kDen) + 256ULL) & ~63ULL);
    const uint32_t offTailIdx = static_cast<uint32_t>((totalCap64 - (2ULL * nAln + cAln + 64ULL + tailCidCap)) & ~7ULL);
    const uint32_t offTailDist = static_cast<uint32_t>((totalCap64 - 2ULL * nAln) & ~7ULL);
    const uint32_t rawTailRows = static_cast<uint32_t>((totalCap64 - ((offTailIdx < offTailDist) ? offTailIdx : offTailDist) + safeK - 1ULL) / safeK);
    pU[40] = N; pU[42] = blockNum; pU[43] = static_cast<uint32_t>(gx); pU[44] = static_cast<uint32_t>(gy); pU[45] = static_cast<uint32_t>(gz);
    pU[46] = totalCells; pU[47] = cAln; pU[48] = nAln; pU[49] = aPerCore; pU[50] = offTailIdx; pU[51] = offTailDist;
    pU[52] = (N - rawTailRows) & ~7U; pU[53] = aStride; pU[54] = offTailIdx + 2U * nAln + cAln + 64U;
}

static __aicore__ inline void Stage1AComputeChunkCid(__ubuf__ float* pF, uint32_t lBase, uint32_t reps, bool isOrtho)
{
    AscendC::LocalTensor<float> ubFVec(AscendC::TPosition::VECCALC, kP1A_F, 768U);
    AscendC::LocalTensor<float> ubTmpF(AscendC::TPosition::VECCALC, kP1A_Tmp, 4096U);
    AscendC::LocalTensor<int32_t> ubTmpI = ubTmpF.ReinterpretCast<int32_t>();
    const uint8_t reps8 = static_cast<uint8_t>(reps);
    __ubuf__ float* pFV = pF + (kP1A_F >> 2U), *pAt = pF + (kP1A_Atom >> 2U) + lBase;
    if (isOrtho) {
        float i0 = pF[16U], i1 = pF[20U], i2 = pF[24U];
        vmuls(pFV, pAt, i0, reps8, 1U, 1U, 8U, 8U);
        vmuls(pFV + 256U, pAt + 3072U, i1, reps8, 1U, 1U, 8U, 8U);
        vmuls(pFV + 512U, pAt + 6144U, i2, reps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    } else {
        #pragma clang loop unroll(disable)
        for (uint32_t d = 0U; d < 3U; ++d) {
            float m0 = pF[16U + d], m1 = pF[19U + d], m2 = pF[22U + d];
            vmuls(pFV + d * 256U, pAt, m0, reps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
            vaxpy(pFV + d * 256U, pAt + 3072U, m1, reps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
            vaxpy(pFV + d * 256U, pAt + 6144U, m2, reps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        }
    }
    VecCastF2F(ubTmpF, ubFVec, AscendC::RoundMode::CAST_FLOOR, 12U); pipe_barrier(PIPE_V);
    vsub(pFV, pFV, pF + (kP1A_Tmp >> 2U), 12U, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    #pragma clang loop unroll(disable)
    for (uint32_t d = 0U; d < 3U; ++d) { float gd = pF[60U + d]; vmuls(pFV + d * 256U, pFV + d * 256U, gd, reps8, 1U, 1U, 8U, 8U); }
    pipe_barrier(PIPE_V); VecCastF2F(ubFVec, ubFVec, AscendC::RoundMode::CAST_FLOOR, 12U); pipe_barrier(PIPE_V);
    float zero1A = 0.0f, negOne1A = -1.0f, fGzL = pF[62U], fGyGzL = pF[61U] * pF[62U];
    vmaxs(pFV, pFV, zero1A, 12U, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    #pragma clang loop unroll(disable)
    for (uint32_t d = 0U; d < 3U; ++d) { float gLim = pF[60U + d] - 1.0f; vmins(pFV + d * 256U, pFV + d * 256U, gLim, reps8, 1U, 1U, 8U, 8U); }
    pipe_barrier(PIPE_V);
    vaxpy(pFV + 512U, pFV + 256U, fGzL, reps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vaxpy(pFV + 512U, pFV, fGyGzL, reps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vmuls(pF + (kP1A_Cid >> 2U) + lBase, pFV + 512U, negOne1A, reps8, 1U, 1U, 8U, 8U);
    if (lBase >= 0U) (void)ubTmpI;
}

static __aicore__ inline void Stage1ALoadAndCid(__ubuf__ float* pF, GM_ADDR posBAddr, uint32_t aStart, uint32_t aCount, uint32_t qSafeEnd, bool isOrtho)
{
    AscendC::LocalTensor<float> ubAtomAll(AscendC::TPosition::VECCALC, kP1A_Atom, 9216U);
    AscendC::LocalTensor<float> ubPos256F(AscendC::TPosition::VECCALC, kP1A_Pos256, 768U);
    AscendC::LocalTensor<float> ubPos256FB(AscendC::TPosition::VECCALC, kP1A_Pos256B, 768U);
    AscendC::LocalTensor<uint32_t> ubOffXYZU(AscendC::TPosition::VECCALC, kP1A_OffXYZ, 768U);
    AscendC::LocalTensor<float> ubFVec(AscendC::TPosition::VECCALC, kP1A_F, 768U);
    AscendC::LocalTensor<int32_t> ubTmpI(AscendC::TPosition::VECCALC, kP1A_Tmp, 4096U);
    __ubuf__ int32_t* pI = reinterpret_cast<__ubuf__ int32_t*>(pF);
    LoadGmPadPtr(pI + (kP1A_Pos256 >> 2U), posBAddr, aStart * 3U, ((aCount < 256U) ? aCount : 256U) * 3U, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    #pragma clang loop unroll(disable)
    for (uint32_t lBase = 0U, ci = 0U; lBase < aCount; lBase += 256U, ++ci) {
        const uint32_t reps = ((((aCount - lBase) < 256U) ? (aCount - lBase) : 256U) + 63U) >> 6U;
        const bool isPing = ((ci & 1U) == 0U);
        if (lBase + 256U < aCount) {
            const uint32_t nCur = ((aCount - lBase - 256U) < 256U) ? (aCount - lBase - 256U) : 256U;
            if (ci >= 1U) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(isPing ? EVENT_ID1 : EVENT_ID0);
            LoadGmPadPtr(pI + ((isPing ? kP1A_Pos256B : kP1A_Pos256) >> 2U), posBAddr, (aStart + lBase + 256U) * 3U, nCur * 3U, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(isPing ? EVENT_ID1 : EVENT_ID0);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(isPing ? EVENT_ID0 : EVENT_ID1);
        #pragma clang loop unroll(disable)
        for (uint32_t d = 0U; d < 3U; ++d) {
            AscendC::Gather(ubAtomAll[d * 3072U + lBase], isPing ? ubPos256F : ubPos256FB, ubOffXYZU[d * 256U], 0U, 64, static_cast<uint8_t>(reps), 8U);
        }
        if ((lBase + 512U) < aCount) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(isPing ? EVENT_ID0 : EVENT_ID1);
        AscendC::PipeBarrier<PIPE_V>(); set_vector_mask(~0ULL, ~0ULL);
        Stage1AComputeChunkCid(pF, lBase, reps, isOrtho);
        if ((aStart + aCount) > qSafeEnd) VecCastF2I(ubTmpI[1024U + lBase], ubFVec[512U], AscendC::RoundMode::CAST_RINT, reps);
    }
}

static __aicore__ inline int32_t CheckWrapReduceRange(__ubuf__ const float* pTmpF, float lx, float ly, float lz, uint32_t fullReps, int32_t needWrap)
{
    #pragma clang loop unroll(disable)
    for (uint32_t d = 0U; fullReps > 0U && d < 3U && needWrap < 2; ++d) {
        const float ld = (d == 0U) ? lx : ((d == 1U) ? ly : lz);
        float mn = pTmpF[d * 128U], mx = pTmpF[384U + d * 128U];
        #pragma clang loop unroll(disable)
        for (uint32_t j = 1U; j < fullReps; ++j) {
            if (pTmpF[d * 128U + (j << 1U)] < mn) mn = pTmpF[d * 128U + (j << 1U)];
            if (pTmpF[384U + d * 128U + (j << 1U)] > mx) mx = pTmpF[384U + d * 128U + (j << 1U)];
        }
        if (mn < -ld || mx >= 2.0f * ld) needWrap = 2;
        else if (needWrap == 0 && (mn < 0.0f || mx >= ld)) needWrap = 1;
    }
    return needWrap;
}

static __aicore__ inline int32_t CheckWrapTailAtoms(__ubuf__ const float* pAtomF, float lx, float ly, float lz, uint32_t fullN, uint32_t aCount, int32_t needWrap)
{
    #pragma clang loop unroll(disable)
    for (uint32_t k = fullN; k < aCount && needWrap < 2; ++k) {
        const float ax = pAtomF[k], ay = pAtomF[3072U + k], az = pAtomF[6144U + k];
        if (ax < -lx || ax >= 2.0f * lx || ay < -ly || ay >= 2.0f * ly || az < -lz || az >= 2.0f * lz) needWrap = 2;
        else if (needWrap == 0 && (ax < 0.0f || ax >= lx || ay < 0.0f || ay >= ly || az < 0.0f || az >= lz)) needWrap = 1;
    }
    return needWrap;
}

static __aicore__ inline int32_t Stage1ACheckWrap(__ubuf__ float* pF, uint32_t aCount, uint32_t fullN, uint32_t fullReps, bool isOrtho)
{
    const float lx = pF[0], ly = pF[4], lz = pF[8];
    int32_t needWrap = CheckWrapReduceRange(pF + (kP1A_Tmp >> 2U), lx, ly, lz, fullReps, isOrtho ? 0 : 1);
    needWrap = CheckWrapTailAtoms(pF + (kP1A_Atom >> 2U), lx, ly, lz, fullN, aCount, needWrap);
    if (isOrtho && needWrap != 0) { WrapOrthoAtomsStage1ACold(pF, aCount); return 0; }
    return needWrap;
}

static __aicore__ inline void Stage1ABuildCoreMeta(__ubuf__ int32_t* pI, __ubuf__ const float* pNegCid1A, uint32_t aCount, uint32_t blockNum, uint32_t cStep)
{
    __ubuf__ int32_t* pCMeta = pI + (kP1A_CoreMeta >> 2U);
    uint32_t prevBeg = 0U;
    #pragma clang loop unroll(disable)
    for (uint32_t dc = 0U; dc < blockNum; ++dc) {
        uint32_t nextBeg = aCount;
        if (dc + 1U < blockNum) {
            const float thr = -static_cast<float>(static_cast<int32_t>((dc + 1U) * cStep));
            uint32_t lo = prevBeg, hi = aCount;
            #pragma clang loop unroll(disable)
            while (lo < hi) { const uint32_t mid = (lo + hi) >> 1U; if (pNegCid1A[mid] > thr) lo = mid + 1U; else hi = mid; }
            nextBeg = lo;
        }
        pCMeta[dc] = static_cast<int32_t>(nextBeg - prevBeg);
        pCMeta[64U + dc] = static_cast<int32_t>(prevBeg);
        prevBeg = nextBeg;
    }
}

static __aicore__ inline void Stage1APackAndWrite(
    __ubuf__ int32_t* pI, GM_ADDR idxBAddr, GM_ADDR distBAddr,
    uint32_t aStart, uint32_t aCount, uint32_t blkIdx, uint32_t blockNum, uint32_t cStep, uint32_t aStride, uint32_t offSegPack)
{
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    const uint32_t aCountAln8 = (aCount + 7U) & ~7U, grpReps = (aCountAln8 + 63U) >> 6U;
    const uint8_t grpReps8 = static_cast<uint8_t>(grpReps);
    AscendC::LocalTensor<uint32_t> ubSeqK1AU(AscendC::TPosition::VECCALC, kP1A_Ord, 3072U);
    AscendC::LocalTensor<uint32_t> ubTmpU(AscendC::TPosition::VECCALC, kP1A_Tmp, 4096U);
    AscendC::ShiftLeft(ubTmpU, ubSeqK1AU, 2U, 64, grpReps8, {1, 1, 8, 8}); pipe_barrier(PIPE_V);
    #pragma clang loop unroll(disable)
    for (uint32_t ch = 0U; ch < 3U; ++ch) {
        vgather(pU + (kP1A_GrpOut >> 2U) + ch * kP1GrpStride, pU + (kP1A_Tmp >> 2U),
                static_cast<uint32_t>(reinterpret_cast<uintptr_t>(pF + (kP1A_Atom >> 2U) + ch * 3072U)), 8U, grpReps8);
    }
    pipe_barrier(PIPE_V);
    const float safeCStep = static_cast<float>(static_cast<int32_t>((cStep > 0U) ? cStep : 1U));
    float negOneP = -1.0f, biasP = 0.25f, invCSpF = 1.0f / safeCStep, negCSpF = -safeCStep;
    AscendC::LocalTensor<float> ubDcF1A(AscendC::TPosition::VECCALC, kP1A_Atom + 12288U, 3072U);
    AscendC::LocalTensor<uint32_t> ubLcU1A(AscendC::TPosition::VECCALC, kP1A_Atom, 3072U);
    __ubuf__ float* pCidF1A = pF + (kP1A_Atom >> 2U), *pDcF1A = pF + ((kP1A_Atom + 12288U) >> 2U);
    vmuls(pCidF1A, pF + (kP1A_Cid >> 2U), negOneP, grpReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vadds(pDcF1A, pCidF1A, biasP, grpReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vmuls(pDcF1A, pDcF1A, invCSpF, grpReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    VecCastF2F(ubDcF1A, ubDcF1A, AscendC::RoundMode::CAST_FLOOR, grpReps); pipe_barrier(PIPE_V);
    vaxpy(pCidF1A, pDcF1A, negCSpF, grpReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vconv_f322s32r(pI + (kP1A_Atom >> 2U), pCidF1A, grpReps8, 1U, 1U, 8U, 8U);
    vadds(pI + (kP1A_Ord >> 2U), pI + (kP1A_Ord >> 2U), static_cast<int32_t>(aStart), grpReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    AscendC::ShiftLeft(ubLcU1A, ubLcU1A, 20U, 64, grpReps8, {1, 1, 8, 8}); pipe_barrier(PIPE_V);
    vadd(pI + (kP1A_GrpOut >> 2U) + 3U * kP1GrpStride, pI + (kP1A_Atom >> 2U), pI + (kP1A_Ord >> 2U), grpReps8, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    Stage1ABuildCoreMeta(pI, pF + (kP1A_Cid >> 2U), aCount, blockNum, cStep);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    #pragma clang loop unroll(disable)
    for (uint32_t ch = 0U; ch < 4U; ++ch) {
        CopyU2G_Ptr((ch < 3U) ? distBAddr : idxBAddr, ((ch < 3U) ? (ch * blockNum * aStride) : offSegPack) + blkIdx * aStride,
                    pI + (kP1A_GrpOut >> 2U) + ch * kP1GrpStride, aCountAln8);
    }
}

static __aicore__ inline void Stage1AReduceMinMax(uint32_t fullReps)
{
    if (fullReps == 0U) return;
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::LocalTensor<float> ubAtomAll(AscendC::TPosition::VECCALC, kP1A_Atom, 9216U);
    AscendC::LocalTensor<float> ubTmpF(AscendC::TPosition::VECCALC, kP1A_Tmp, 4096U);
    #pragma clang loop unroll(disable)
    for (uint32_t d = 0U; d < 3U; ++d) {
        AscendC::WholeReduceMin<float, true>(ubTmpF[d * 128U], ubAtomAll[d * 3072U], 64, static_cast<int32_t>(fullReps), 1, 1, 8);
        AscendC::WholeReduceMax<float, true>(ubTmpF[384U + d * 128U], ubAtomAll[d * 3072U], 64, static_cast<int32_t>(fullReps), 1, 1, 8);
    }
    AscendC::ResetMask();
}

static __aicore__ inline void Stage1ASortAndFlush(
    __ubuf__ int32_t* pI, GM_ADDR idxBAddr, GM_ADDR distBAddr,
    uint32_t aStart, uint32_t aCount, uint32_t qSafeEnd, uint32_t blkIdx, uint32_t blockNum, uint32_t cStep, uint32_t offSegPack)
{
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    const uint32_t aEnd = aStart + aCount, fullN = aCount & ~63U, fullReps = fullN >> 6U, sortN1A = (aCount + 63U) & ~63U;
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    #pragma clang loop unroll(disable)
    for (uint32_t k = aCount; k < sortN1A; ++k) pF[(kP1A_Cid >> 2U) + k] = -1.0e30f;
    if (aEnd > qSafeEnd) {
        const uint32_t tBeg = (aStart > qSafeEnd) ? aStart : qSafeEnd;
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        StoreGmBytePtr(idxBAddr, pU[54] + (tBeg - qSafeEnd), pI + (kP1A_Tmp >> 2U) + 1024U + (tBeg - aStart), aEnd - tBeg);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
    pI[(kP1A_CoreMeta >> 2U) + 63U] = Stage1ACheckWrap(pF, aCount, fullN, fullReps, pF[9] > 0.5f);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    const uint32_t fin = SortRowCell(pF, kP1A_Cid, kP1A_Ord, kP1A_GrpOut, kP1A_GrpOut + 24832U, sortN1A);
    set_vector_mask(~0ULL, ~0ULL);
    vreducev2(pU + (kP1A_Cid >> 2U), pU + (fin >> 2U), pU + (fin >> 2U), static_cast<uint8_t>(sortN1A >> 5U), 1U, 1U, 8U, 0U);
    vreducev2(pU + (kP1A_Ord >> 2U), pU + (fin >> 2U), pU + (fin >> 2U), static_cast<uint8_t>(sortN1A >> 5U), 1U, 2U, 8U, 0U);
    pipe_barrier(PIPE_V); AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    if (aEnd > qSafeEnd) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    Stage1APackAndWrite(pI, idxBAddr, distBAddr, aStart, aCount, blkIdx, blockNum, cStep, pU[53], offSegPack);
}

static __aicore__ __attribute__((noinline, minsize)) void RunCellStage1ACold(
    __ubuf__ int32_t* pI, GM_ADDR posBAddr, GM_ADDR idxBAddr, GM_ADDR distBAddr,
    uint32_t N, uint32_t blkIdx, uint32_t blockNum)
{
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    const uint32_t safeBlk = (blockNum > 0U) ? blockNum : 1U;
    const uint32_t cStep = (((pU[47] + safeBlk - 1U) / safeBlk) + 7U) & ~7U;
    const uint32_t offCoreMeta = blockNum * 16U, offSegPack = offCoreMeta + blockNum * 128U;
    const uint32_t aStart = blkIdx * pU[49], qSafeEnd = pU[52];
    const uint32_t aEnd = (aStart < N) ? (((aStart + pU[49]) < N) ? (aStart + pU[49]) : N) : aStart;
    const uint32_t aCount = aEnd - aStart;
    AscendC::LocalTensor<int32_t> ubOffXYZI(AscendC::TPosition::VECCALC, kP1A_OffXYZ, 768U);
    AscendC::PipeBarrier<PIPE_ALL>(); AscendC::ResetMask();
    VecDupI(AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, kP1A_CoreMeta, 128U), 0, 2U);
    InitLinearRamp(ubOffXYZI, pI + (kP1A_OffXYZ >> 2U), 12, 256U);
    VecAddsI(ubOffXYZI[256], ubOffXYZI, 4, 4U); VecAddsI(ubOffXYZI[512], ubOffXYZI, 8, 4U);
    AscendC::PipeBarrier<PIPE_V>();
    if (aCount > 0U) {
        #pragma clang loop unroll(disable)
        for (uint32_t d = 0U; d < 3U; ++d) pF[60U + d] = static_cast<float>(static_cast<int32_t>(pU[43U + d]));
        Stage1ALoadAndCid(pF, posBAddr, aStart, aCount, qSafeEnd, pF[9] > 0.5f);
        Stage1AReduceMinMax((aCount & ~63U) >> 6U);
        InitLinearRamp(AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, kP1A_Ord, 3072U), pI + (kP1A_Ord >> 2U), 1, (aCount + 63U) & ~63U);
        Stage1ASortAndFlush(pI, idxBAddr, distBAddr, aStart, aCount, qSafeEnd, blkIdx, blockNum, cStep, offSegPack);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    CopyU2G_Ptr(idxBAddr, offCoreMeta + blkIdx * 128U, pI + (kP1A_CoreMeta >> 2U), 128U);
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace NsCellLarge
} // namespace NsNeighborListPbc
