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

struct SlabIterState {
    uint32_t mCnt;
    uint32_t qGmBeg;
    uint32_t qPenBeg;
    uint32_t qTotalInSlab;
    uint64_t curM01;
    int32_t cz0;
    int32_t cz1;
    uint32_t itemEnd;
};

__aicore__ inline void S2CoalesceZSlabs(
    __ubuf__ const uint32_t* pColHeads, int32_t gz, int32_t nCols, uint32_t totalItems,
    uint32_t qBeg0, int32_t cz0, int32_t& cz1, uint32_t& itemEnd)
{
    __ubuf__ const uint32_t* pColSum = pColHeads + 360U;
    const uint32_t padEst = static_cast<uint32_t>(nCols) * 14U;
    const uint32_t slabRealLim = (padEst < kSlabCandCap) ? (kSlabCandCap - padEst) : 64U;
    #pragma clang loop unroll(disable)
    for (int32_t tryCz = cz0 + 1; tryCz < gz && (tryCz - cz0) < 10; ++tryCz) {
        if (cz0 == 0 && tryCz == (gz - 1)) break;
        if (itemEnd >= totalItems || (pColHeads[static_cast<uint32_t>(tryCz + 1)] - qBeg0) > 20U) break;
        uint32_t realCnt = 0U, ivPad = 0U;
        if (cz0 == 0) {
            realCnt = pColSum[static_cast<uint32_t>(tryCz + 2)] + (pColSum[static_cast<uint32_t>(gz)] - pColSum[static_cast<uint32_t>(gz - 1)]);
            ivPad = padEst;
        } else if (tryCz == (gz - 1)) {
            realCnt = pColSum[1U] + (pColSum[static_cast<uint32_t>(gz)] - pColSum[static_cast<uint32_t>(cz0 - 1)]);
            ivPad = padEst;
        } else {
            realCnt = pColSum[static_cast<uint32_t>(tryCz + 2)] - pColSum[static_cast<uint32_t>(cz0 - 1)];
        }
        if (realCnt + ivPad > slabRealLim) break;
        cz1 = tryCz; ++itemEnd;
    }
}

__aicore__ inline uint32_t S2CopySlabCandsFast(
    __ubuf__ int32_t* pI, __ubuf__ const uint32_t* pColHeads, int32_t nCols,
    int32_t gz, int32_t cz0, int32_t cz1, int32_t loB, int32_t loE, int32_t hiB, int32_t hiE, int32_t xPadBits)
{
    const bool zBnd = (cz0 == 0) || (cz1 == (gz - 1));
    const int32_t ivLim = (hiE > hiB) ? 2 : 1;
    uint32_t curTot = 0U;
    if (__builtin_expect(!zBnd && ivLim == 1, 1)) {
        __ubuf__ const uint32_t* pCh = pColHeads;
        #pragma clang loop unroll(disable)
        for (int32_t n = 0; n < nCols; ++n) {
            const uint32_t raw0 = pCh[static_cast<uint32_t>(loB)], raw1 = pCh[static_cast<uint32_t>(loE)];
            if (raw1 > raw0) {
                const uint32_t z0 = raw0 & ~7U, len = ((raw1 + 7U) & ~7U) - z0;
                if (__builtin_expect(curTot + len > kCandBufCap, 0)) return 0xFFFFFFFFU;
                CopyU2U4Ch_Ptr(UbPtr<int32_t>(kP2Cand) + curTot, UbPtr<int32_t>(kP2Pen) + pCh[36U] + z0, len);
                curTot += len;
            }
            pCh += 40U;
        }
    } else {
        curTot = CopySlabZBndCold(pI, nCols, loB, loE, hiB, hiE, (zBnd ? 1U : 0U) | ((ivLim > 1) ? 2U : 0U));
    }
    if (curTot <= kCandBufCap) {
        const uint32_t candCap = (curTot > 0U) ? ((curTot + 63U) & ~63U) : 64U;
        if (curTot < candCap) {
            const uint32_t tailW = candCap - curTot;
            set_vector_mask(0ULL, (tailW == 64U) ? ~0ULL : ((1ULL << tailW) - 1ULL));
            vector_dup(UbPtr<int32_t>(kP2Cand) + curTot, xPadBits, 1U, 1U, 1U, 8U, 0U);
            set_vector_mask(~0ULL, ~0ULL);
        }
    }
    return curTot;
}

__aicore__ inline bool S2PrepareSlabItem(
    __ubuf__ int32_t* pI, __ubuf__ const uint32_t* pU, GM_ADDR idxBAddr, GM_ADDR distBAddr,
    uint32_t flags, int32_t gz, uint32_t totalItems, uint32_t item, int32_t xPadBits,
    uint32_t& p0Pack, uint32_t& st, uint32_t& col0GmBeg, int32_t& cachedCol, SlabIterState& si)
{
    int32_t p0Cz = static_cast<int32_t>(p0Pack & 0x3FU), p0Cy = static_cast<int32_t>((p0Pack >> 6U) & 0x3FU);
    int32_t p0Cx = static_cast<int32_t>((p0Pack >> 12U) & 0x3FU), p0Col = static_cast<int32_t>(p0Pack >> 18U);
    const int32_t cx = p0Cx, cy = p0Cy;
    si.cz0 = p0Cz; si.cz1 = p0Cz; si.itemEnd = item + 1U; si.mCnt = 0xFFFFFFFFU;
    const bool fastShift = ((flags & 8U) != 0U), fastSafe = ((flags & 12U) == 12U);
    if (p0Col != cachedCol) {
        cachedCol = p0Col;
        const uint32_t lcCfg = (static_cast<uint32_t>(cx) & 0xFFU) | ((static_cast<uint32_t>(cy) & 0xFFU) << 8U)
                             | (((flags >> 8U) & 0xFFU) << 16U) | ((fastShift ? 1U : 0U) << 25U);
        LoadColPencilCold(pI, idxBAddr, distBAddr, lcCfg, xPadBits);
        st = (st & ~((0xFU << 24U) | (1U << 9U))) | ((pU[96] & 0xFU) << 24U) | ((pU[97] != 0U) ? (1U << 9U) : 0U);
        if (pU[97] != 0U) col0GmBeg = pU[99];
    }
    const int32_t nCols = static_cast<int32_t>((st >> 24U) & 0xFU);
    const bool penCached = ((st & (1U << 9U)) != 0U);
    __ubuf__ const uint32_t* pColHeads = UbPtr<const uint32_t>(kP2ColHeads);
    const uint32_t qBeg0 = pColHeads[static_cast<uint32_t>(si.cz0)];
    if (__builtin_expect(fastShift && penCached && gz >= 5, 1)) S2CoalesceZSlabs(pColHeads, gz, nCols, totalItems, qBeg0, si.cz0, si.cz1, si.itemEnd);
    p0Cz += static_cast<int32_t>(si.itemEnd - item);
    const int32_t gy = static_cast<int32_t>(pU[44]);
    #pragma clang loop unroll(disable)
    while (p0Cz >= gz) { p0Cz -= gz; ++p0Col; ++p0Cy; if (p0Cy >= gy) { p0Cy = 0; ++p0Cx; } }
    p0Pack = (static_cast<uint32_t>(p0Cz) & 0x3FU) | ((static_cast<uint32_t>(p0Cy) & 0x3FU) << 6U)
           | ((static_cast<uint32_t>(p0Cx) & 0x3FU) << 12U) | ((static_cast<uint32_t>(p0Col) & 0x3FFFU) << 18U);
    const uint32_t qEnd0 = pColHeads[static_cast<uint32_t>(si.cz1 + 1)];
    if (qBeg0 >= qEnd0) return false;
    si.qTotalInSlab = qEnd0 - qBeg0; si.qPenBeg = penCached ? qBeg0 : 0U; si.qGmBeg = penCached ? (col0GmBeg + qBeg0) : qBeg0;
    int32_t loB = 0, loE = gz, hiB = 0, hiE = 0;
    if ((si.cz1 - si.cz0 + 3) < gz) {
        if (si.cz0 == 0) { loE = si.cz1 + 2; hiB = gz - 1; hiE = gz; }
        else if (si.cz1 == gz - 1) { loE = 1; hiB = si.cz0 - 1; hiE = gz; }
        else { loB = si.cz0 - 1; loE = si.cz1 + 2; }
    }
    const uint32_t cm0 = (static_cast<uint32_t>(cx) & 0x3FU) | ((static_cast<uint32_t>(cy) & 0x3FU) << 6U)
                       | ((static_cast<uint32_t>(loB) & 0x3FU) << 12U) | ((static_cast<uint32_t>(loE) & 0x3FU) << 18U);
    const uint32_t cm1 = (static_cast<uint32_t>(hiB) & 0x3FU) | ((static_cast<uint32_t>(hiE) & 0x3FU) << 6U) | (((flags >> 8U) & 0xFFU) << 12U);
    si.curM01 = static_cast<uint64_t>(cm0) | (static_cast<uint64_t>(cm1) << 32U);
    if (__builtin_expect(fastSafe && penCached, 1)) si.mCnt = S2CopySlabCandsFast(pI, pColHeads, nCols, gz, si.cz0, si.cz1, loB, loE, hiB, hiE, xPadBits);
    return true;
}

__aicore__ inline void S2WriteDistMask(float rPadF, uint32_t curQ, uint32_t cStepReps, uint32_t cStride, uint32_t cMaskW)
{
    if (cStepReps == 4U || cStepReps == 8U) {
        vcmpvs_lt(UbPtr<uint8_t>(kCoarseMaskR), UbPtr<float>(kCoarseXYZF), rPadF, static_cast<uint8_t>(curQ * cStepReps), 1U, 1U, 8U, 8U);
        return;
    }
    const uint32_t mRowB = cMaskW << 2U;
    __ubuf__ uint8_t* pM = UbPtr<uint8_t>(kCoarseMaskR);
    __ubuf__ float* pX = UbPtr<float>(kCoarseXYZF);
    #pragma clang loop unroll(disable)
    for (uint32_t q = 0U; q < curQ; ++q, pM += mRowB, pX += cStride) {
        vcmpvs_lt(pM, pX, rPadF, static_cast<uint8_t>(cStepReps), 1U, 1U, 8U, 8U);
    }
}

__aicore__ inline void S2ComputeDistAndMask(
    __ubuf__ const float* pF, uint32_t curQ, uint32_t cStepReps, uint32_t cStride, uint32_t cMaskW,
    uint8_t dstRepS, bool useDirectPen, bool needQShiftZ, uint32_t qAln, uint32_t qDelta)
{
    const uint32_t cReps = curQ * cStepReps;
    if (__builtin_expect(!useDirectPen, 0)) {
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    }
    set_vector_mask(~0ULL, ~0ULL);
    const uint8_t nBrcb = static_cast<uint8_t>((qDelta + curQ + 7U) >> 3U);
    const uint32_t brcbOff = qDelta << 3U;
    vbrcb(UbPtr<uint32_t>(kP2NextOff + kP2BrcbOff0), useDirectPen ? (UbPtr<uint32_t>(kP2Pen) + qAln) : (UbPtr<uint32_t>(kP2PackMeta) + 160U), 1U, 8U, nBrcb);
    vbrcb(UbPtr<uint32_t>(kP2NextOff + kP2BrcbOff1), useDirectPen ? (UbPtr<uint32_t>(kP2Pen) + kPencilCap + qAln) : (UbPtr<uint32_t>(kP2PackMeta) + 176U), 1U, 8U, nBrcb);
    vbrcb(UbPtr<uint32_t>(kP2NextOff + kP2BrcbOff2), useDirectPen ? (UbPtr<uint32_t>(kP2Pen) + 2U * kPencilCap + qAln) : (UbPtr<uint32_t>(kP2PackMeta) + 192U), 1U, 8U, nBrcb);
    pipe_barrier(PIPE_V);
    if (__builtin_expect(needQShiftZ, 0)) {
        float qShF = pF[103];
        vadds(UbPtr<float>(kP2NextOff + kP2BrcbOff2), UbPtr<float>(kP2NextOff + kP2BrcbOff2), qShF, nBrcb, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }
    __ubuf__ float* pB0 = UbPtr<float>(kP2NextOff + kP2BrcbOff0) + brcbOff;
    #pragma clang loop unroll(disable)
    for (uint32_t s = 0U; s < cStepReps; ++s) vsub(UbPtr<float>(kCoarseXYZF) + (s << 6U), UbPtr<float>(kP2Cand) + (s << 6U), pB0, static_cast<uint8_t>(curQ), 1, 1, 0, dstRepS, 0, 1);
    pipe_barrier(PIPE_V);
    vmul(UbPtr<float>(kCoarseXYZF), UbPtr<float>(kCoarseXYZF), UbPtr<float>(kCoarseXYZF), static_cast<uint8_t>(cReps), 1, 1, 1, 8, 8, 8);
    const uint32_t qStep = (cStepReps <= 4U) ? 20U : ((cStepReps == 5U) ? 19U : ((cStepReps == 6U) ? 16U : ((cStepReps == 7U) ? 13U : 12U)));
    #pragma clang loop unroll(disable)
    for (uint32_t ax = 1U; ax < 3U; ++ax) {
        __ubuf__ float* pBa = UbPtr<float>(kP2NextOff + ((ax == 1U) ? kP2BrcbOff1 : kP2BrcbOff2)) + brcbOff;
        #pragma clang loop unroll(disable)
        for (uint32_t qOff = 0U; qOff < curQ; qOff += qStep) {
            const uint32_t qCnt = ((curQ - qOff) < qStep) ? (curQ - qOff) : qStep;
            #pragma clang loop unroll(disable)
            for (uint32_t s = 0U; s < cStepReps; ++s) vsub(UbPtr<float>(kCoarseTmp8F) + (s << 6U), UbPtr<float>(kP2Cand) + ax * 512U + (s << 6U), pBa + (qOff << 3U), static_cast<uint8_t>(qCnt), 1, 1, 0, dstRepS, 0, 1);
            pipe_barrier(PIPE_V);
            vmla(UbPtr<float>(kCoarseXYZF) + qOff * cStride, UbPtr<float>(kCoarseTmp8F), UbPtr<float>(kCoarseTmp8F), static_cast<uint8_t>(qCnt * cStepReps), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }
    S2WriteDistMask(pF[102], curQ, cStepReps, cStride, cMaskW);
}

} // namespace NsCellLarge
} // namespace NsNeighborListPbc
