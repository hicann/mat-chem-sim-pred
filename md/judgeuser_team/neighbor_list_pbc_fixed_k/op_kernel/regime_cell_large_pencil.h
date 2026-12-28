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

static __aicore__ inline int32_t LoadColHeadsGrid(
    __ubuf__ int32_t* pI, GM_ADDR idxBAddr, uint32_t offCellHead,
    int32_t cx, int32_t cy, int32_t oxCnt, int32_t oyCnt, bool fastShift, bool& colAnyShift)
{
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    __ubuf__ uint32_t* pColHeads = pU + (kP2ColHeads >> 2U);
    const int32_t gx = static_cast<int32_t>(pU[43]), gy = static_cast<int32_t>(pU[44]), gz = static_cast<int32_t>(pU[45]);
    const uint32_t hCnt = static_cast<uint32_t>(gz + 1);
    const uint8_t hRPad = static_cast<uint8_t>((8U - (hCnt & 7U)) & 7U);
    int32_t nCols = 0;
    colAnyShift = false;
    set_mov_pad_val(0ULL);
    #pragma clang loop unroll(disable)
    for (int32_t kx = 0; kx < oxCnt; ++kx) {
        const int32_t ox = (kx == 0) ? 0 : ((kx == 1) ? -1 : 1);
        const int32_t tx = WrapGridCoord(cx + ox, gx);
        const uint32_t sxBit = (fastShift && ((cx == 0 && ox == -1) || (cx == (gx - 1) && ox != 1))) ? 1U : 0U;
        #pragma clang loop unroll(disable)
        for (int32_t ky = 0; ky < oyCnt; ++ky) {
            const int32_t oy = (ky == 0) ? 0 : ((ky == 1) ? -1 : 1);
            const int32_t ty = WrapGridCoord(cy + oy, gy);
            const uint32_t syBit = (fastShift && ((cy == 0 && oy == -1) || (cy == (gy - 1) && oy != 1))) ? 2U : 0U;
            const uint32_t hOff = static_cast<uint32_t>(nCols) * 40U;
            copy_gm_to_ubuf_align_b32(pI + (kP2ColHeads >> 2U) + hOff,
                                      reinterpret_cast<__gm__ int32_t*>(idxBAddr) + offCellHead + static_cast<uint32_t>((tx * gy + ty) * gz),
                                      0, 1, hCnt * 4U, 0, hRPad, 0, 0);
            const uint32_t sf = sxBit | syBit;
            pColHeads[hOff + 38U] = sf;
            if (sf != 0U) colAnyShift = true;
            ++nCols;
        }
    }
    return nCols;
}

static __aicore__ inline void BuildColHeadPrefixSum(__ubuf__ int32_t* pI, int32_t nCols, int32_t gz)
{
    __ubuf__ uint32_t* pColHeads = reinterpret_cast<__ubuf__ uint32_t*>(pI) + (kP2ColHeads >> 2U);
    __ubuf__ int32_t* pColHI = pI + (kP2ColHeads >> 2U), *pSumI = pColHI + 360U;
    const uint32_t zCnt = static_cast<uint32_t>(gz + 1);
    set_vector_mask(0ULL, (zCnt >= 64U) ? ~0ULL : ((1ULL << zCnt) - 1ULL));
    vector_dup(pSumI, int32_t(0), 1U, 1U, 1U, 8U, 0U);
    #pragma clang loop unroll(disable)
    for (int32_t n = 0; n < nCols; ++n) {
        const uint32_t hOff = static_cast<uint32_t>(n) * 40U;
        vadds(pColHI + hOff, pColHI + hOff, -static_cast<int32_t>(pColHeads[hOff + 39U]), 1U, 1U, 1U, 8U, 8U);
    }
    pipe_barrier(PIPE_V);
    if (__builtin_expect(nCols == 9, 1)) {
        __ubuf__ int32_t* pTmpS = pI + (kP2Cand >> 2U);
        vadd(pTmpS, pColHI, pColHI + 40U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(pTmpS + 64U, pColHI + 80U, pColHI + 120U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(pTmpS + 128U, pColHI + 160U, pColHI + 200U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(pTmpS + 192U, pColHI + 240U, pColHI + 280U, 1U, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
        vadd(pTmpS, pTmpS, pTmpS + 64U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(pTmpS + 128U, pTmpS + 128U, pTmpS + 192U, 1U, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
        vadd(pTmpS, pTmpS, pTmpS + 128U, 1U, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
        vadd(pSumI, pTmpS, pColHI + 320U, 1U, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    } else {
        #pragma clang loop unroll(disable)
        for (int32_t n = 0; n < nCols; ++n) {
            vadd(pSumI, pSumI, pColHI + static_cast<uint32_t>(n) * 40U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
        }
    }
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
}

static __aicore__ inline void ShiftColPencilOrtho(__ubuf__ float* pF, __ubuf__ const uint32_t* pColHeads, int32_t nCols)
{
    __ubuf__ float* pPenSh = pF + (kP2Pen >> 2U);
    float negLx = -pF[0], negLy = -pF[4];
    #pragma clang loop unroll(disable)
    for (int32_t n = 0; n < nCols; ++n) {
        const uint32_t hOff = static_cast<uint32_t>(n) * 40U, sf = pColHeads[hOff + 38U], cnt = pColHeads[hOff + 37U];
        if (sf == 0U || cnt == 0U) continue;
        const uint32_t cntAln8 = (cnt + 7U) & ~7U, pBase = pColHeads[hOff + 36U];
        #pragma clang loop unroll(disable)
        for (uint32_t t = 0U; t < cntAln8; t += 64U) {
            const uint32_t m = ((cntAln8 - t) >= 64U) ? 64U : (cntAln8 - t);
            set_vector_mask(0ULL, (m == 64U) ? ~0ULL : ((1ULL << m) - 1ULL));
            if ((sf & 1U) != 0U) vadds(pPenSh + pBase + t, pPenSh + pBase + t, negLx, 1U, 1U, 1U, 8U, 8U);
            if ((sf & 2U) != 0U) vadds(pPenSh + kPencilCap + pBase + t, pPenSh + kPencilCap + pBase + t, negLy, 1U, 1U, 1U, 8U, 8U);
        }
    }
    set_vector_mask(~0ULL, ~0ULL); pipe_barrier(PIPE_V);
}

static __aicore__ inline void LoadAndShiftColPencilAtoms(
    __ubuf__ int32_t* pI, GM_ADDR idxBAddr, GM_ADDR distBAddr,
    int32_t nCols, int32_t xPadBits, bool fastShift, bool colAnyShift)
{
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    const uint32_t nAln = pU[48], offSortedZ = pU[50], offSortedJ = offSortedZ + nAln;
    const uint32_t offSortedX = pU[51], offSortedY = offSortedX + nAln;
    __ubuf__ const uint32_t* pColHeads = pU + (kP2ColHeads >> 2U);
    #pragma clang loop unroll(disable)
    for (uint32_t ch = 0U; ch < 4U; ++ch) {
        GM_ADDR gAddr = (ch < 2U) ? distBAddr : idxBAddr;
        const uint32_t gBase = (ch == 0U) ? offSortedX : ((ch == 1U) ? offSortedY : ((ch == 2U) ? offSortedZ : offSortedJ));
        set_mov_pad_val(static_cast<uint64_t>(static_cast<uint32_t>((ch == 3U) ? -1 : ((ch == 0U) ? xPadBits : 0))));
        __ubuf__ int32_t* pPenCh = pI + (kP2Pen >> 2U) + ch * kPencilCap;
        #pragma clang loop unroll(disable)
        for (int32_t n = 0; n < nCols; ++n) {
            const uint32_t hOff = static_cast<uint32_t>(n) * 40U, cnt = pColHeads[hOff + 37U];
            if (cnt == 0U) continue;
            copy_gm_to_ubuf_align_b32(pPenCh + pColHeads[hOff + 36U],
                                      reinterpret_cast<__gm__ int32_t*>(gAddr) + gBase + pColHeads[hOff + 39U],
                                      0, 1, cnt * 4U, 0, static_cast<uint8_t>((8U - (cnt & 7U)) & 7U), 0, 0);
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0); AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
    if (fastShift && colAnyShift) ShiftColPencilOrtho(reinterpret_cast<__ubuf__ float*>(pI), pColHeads, nCols);
}

static __aicore__ NL_CELL_WARM_FN void LoadColPencilCold(
    __ubuf__ int32_t* pI, GM_ADDR idxBAddr, GM_ADDR distBAddr, uint32_t cfgPack, int32_t xPadBits)
{
    pI = UbPtr<int32_t>(0U);
    __ubuf__ uint32_t* pU = UbPtr<uint32_t>(0U);
    const int32_t gz = static_cast<int32_t>(pU[45]);
    const uint32_t offCellHead = pU[50] + 2U * pU[48];
    const bool fastShift = ((cfgPack >> 25U) & 1U) != 0U;
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
    bool colAnyShift = false;
    const int32_t nCols = LoadColHeadsGrid(pI, idxBAddr, offCellHead, static_cast<int32_t>(cfgPack & 0xFFU),
                                           static_cast<int32_t>((cfgPack >> 8U) & 0xFFU), static_cast<int32_t>((cfgPack >> 16U) & 0xFU),
                                           static_cast<int32_t>((cfgPack >> 20U) & 0xFU), fastShift, colAnyShift);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0); AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    bool penCached = false;
    uint32_t col0GmBeg = 0U;
    if (((cfgPack >> 24U) & 1U) == 0U) {
        __ubuf__ uint32_t* pColHeads = pU + (kP2ColHeads >> 2U);
        uint32_t penTotalAln = 0U;
        #pragma clang loop unroll(disable)
        for (int32_t n = 0; n < nCols; ++n) {
            const uint32_t hOff = static_cast<uint32_t>(n) * 40U, c0 = pColHeads[hOff], c1 = pColHeads[hOff + static_cast<uint32_t>(gz)];
            pColHeads[hOff + 36U] = penTotalAln; pColHeads[hOff + 37U] = c1 - c0; pColHeads[hOff + 39U] = c0;
            penTotalAln += ((c1 - c0) + 7U) & ~7U;
        }
        if (penTotalAln <= kPencilCap) {
            penCached = true; col0GmBeg = pColHeads[39U];
            BuildColHeadPrefixSum(pI, nCols, gz);
            if (penTotalAln > 0U) LoadAndShiftColPencilAtoms(pI, idxBAddr, distBAddr, nCols, xPadBits, fastShift, colAnyShift);
            else AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        }
    }
    pU[96] = static_cast<uint32_t>(nCols); pU[97] = penCached ? 1U : 0U;
    pU[98] = colAnyShift ? 1U : 0U; pU[99] = col0GmBeg;
}

static __aicore__ __attribute__((noinline, minsize)) uint32_t CopySlabZBndCold(
    __ubuf__ int32_t* pI, int32_t nCols, int32_t loB, int32_t loE, int32_t hiB, int32_t hiE, uint32_t zFlags)
{
    const bool zBnd = (zFlags & 1U) != 0U;
    const int32_t ivLim = ((zFlags & 2U) != 0U) ? 2 : 1;
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    __ubuf__ const uint32_t* pColHeads = reinterpret_cast<__ubuf__ const uint32_t*>(pI) + (kP2ColHeads >> 2U);
    __ubuf__ int32_t* pCandDst = pI + (kP2Cand >> 2U), *pPenSrc = pI + (kP2Pen >> 2U);
    __ubuf__ float* pCandZF = pF + (kP2Cand >> 2U) + 2U * 512U;
    float negLz = -pF[8];
    uint32_t curTot = 0U;
    #pragma clang loop unroll(disable)
    for (int32_t n = 0; n < nCols; ++n) {
        const uint32_t hOff = static_cast<uint32_t>(n) * 40U, pBase = pColHeads[hOff + 36U];
        #pragma clang loop unroll(disable)
        for (int32_t iv = 0; iv < ivLim; ++iv) {
            const uint32_t raw0 = pColHeads[hOff + static_cast<uint32_t>((iv == 0) ? loB : hiB)];
            const uint32_t raw1 = pColHeads[hOff + static_cast<uint32_t>((iv == 0) ? loE : hiE)];
            if (raw1 <= raw0) continue;
            const uint32_t z0 = raw0 & ~7U, len = ((raw1 + 7U) & ~7U) - z0;
            if (__builtin_expect(curTot + len > kCandBufCap, 0)) return 0xFFFFFFFFU;
            CopyU2U4Ch_Ptr(pCandDst + curTot, pPenSrc + pBase + z0, len);
            if (zBnd && iv == 1) {
                pipe_barrier(PIPE_V);
                #pragma clang loop unroll(disable)
                for (uint32_t t = 0U; t < len; t += 64U) {
                    const uint32_t m = ((len - t) >= 64U) ? 64U : (len - t);
                    set_vector_mask(0ULL, (m == 64U) ? ~0ULL : ((1ULL << m) - 1ULL));
                    vadds(pCandZF + curTot + t, pCandZF + curTot + t, negLz, 1U, 1U, 1U, 8U, 8U);
                }
                set_vector_mask(~0ULL, ~0ULL);
            }
            curTot += len;
        }
    }
    return curTot;
}

static __aicore__ __attribute__((noinline, minsize)) uint32_t GatherQuerySlowCold(
    __ubuf__ int32_t* pI, GM_ADDR idxBAddr, uint32_t modeOrigPack,
    uint32_t qTotalInSlab, uint32_t qCursor, uint32_t qBasePen, uint32_t qGmBase)
{
    const uint32_t mode = modeOrigPack & 0xFU, origOff = modeOrigPack >> 8U;
    pI = UbPtr<int32_t>(0U);
    __ubuf__ float* pF = UbPtr<float>(0U);
    __ubuf__ uint32_t* pU = UbPtr<uint32_t>(0U), *pPackU = pU + (kP2PackMeta >> 2U);
    __ubuf__ float* pPackF = pF + (kP2PackMeta >> 2U);
    __ubuf__ const float* pPenF = pF + (kP2Pen >> 2U);
    __gm__ const int32_t* gmSortedJ = reinterpret_cast<__gm__ const int32_t*>(idxBAddr) + pU[50] + pU[48];
    uint32_t curQ = 0U, maxOrigI = 0U;
    if (mode < 2U) {
        const uint32_t chunk = ((qTotalInSlab - qCursor) < 16U) ? (qTotalInSlab - qCursor) : 16U;
        __gm__ const int32_t* gmQSlice = gmSortedJ + qGmBase + ((mode == 1U) ? qCursor : 0U);
        #pragma clang loop unroll(disable)
        for (uint32_t t = 0U; t < chunk; ++t) {
            const int32_t sI = gmQSlice[t];
            if (sI < 0) continue;
            const uint32_t uI = static_cast<uint32_t>(sI);
            if (mode == 0U) {
                pPackF[160U + curQ] = pPenF[qBasePen + t];
                pPackF[176U + curQ] = pPenF[kPencilCap + qBasePen + t];
                pPackF[192U + curQ] = pPenF[2U * kPencilCap + qBasePen + t];
            }
            pPackU[origOff + curQ++] = uI;
            if (uI > maxOrigI) maxOrigI = uI;
        }
        qCursor += chunk;
    } else {
        __ubuf__ const uint32_t* pTailQM = pU + (kP2TailQMeta >> 2U);
        const uint32_t item = pU[100], myTailStart = pU[83];
        #pragma clang loop unroll(disable)
        while (qCursor < qTotalInSlab && curQ < 16U) {
            pPackU[origOff + curQ++] = myTailStart + (pTailQM[item + qCursor] & 0xFFU);
            ++qCursor;
        }
    }
    pU[96] = curQ; pU[97] = maxOrigI;
    return qCursor;
}

static __aicore__ __attribute__((noinline, minsize)) uint32_t CheckPadAndGatherCold(
    __ubuf__ int32_t* pI, GM_ADDR idxBAddr, uint32_t chunkOrigPack,
    uint32_t qTotalInSlab, uint32_t qCursor, uint32_t qBasePen, uint32_t qGmBase)
{
    const uint32_t chunk = chunkOrigPack & 0xFFU, origOff = chunkOrigPack >> 8U;
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    __ubuf__ const int32_t* pPenJSlice = pI + (kP2Pen >> 2U) + 3U * kPencilCap + qBasePen;
    bool hasPad = false;
    #pragma clang loop unroll(disable)
    for (uint32_t t = 0U; t < chunk; ++t) { if (pPenJSlice[t] < 0) { hasPad = true; break; } }
    if (!hasPad) { pU[96] = chunk; pU[97] = 0xFFFFFFFFU; pU[98] = 1U; return qCursor + chunk; }
    pU[98] = 0U;
    return GatherQuerySlowCold(pI, idxBAddr, origOff << 8U, qTotalInSlab, qCursor, qBasePen, qGmBase);
}

} // namespace NsCellLarge
} // namespace NsNeighborListPbc
