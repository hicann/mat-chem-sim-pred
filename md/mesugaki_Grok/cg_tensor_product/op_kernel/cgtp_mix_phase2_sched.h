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

#include "cgtp_mix_phase1.h"

namespace cg_v19 {

#if !defined(__DAV_C220_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

static __attribute__((always_inline)) __aicore__ inline void IssueGatherRange(
    uint32_t wantStart, uint32_t wantCnt, uint32_t o, uint32_t numAiv,
    const __ubuf__ uint32_t* allMeta, const __gm__ uint32_t* wsRowBase,
    __ubuf__ uint32_t* locRows, __ubuf__ uint32_t* sliceN, uint32_t& totalSlices,
    uint32_t& curV, uint32_t& curCum,
    uint32_t& outSliceStart, uint32_t& outSliceCnt, uint32_t& outCnt) {
    outCnt = wantCnt;
    outSliceStart = totalSlices;
    outSliceCnt = 0U;
    uint32_t remNeed = outCnt, v = curV, cum = curCum;
    for (; v < numAiv && remNeed > 0U; ++v) {
        uint32_t vc = allMeta[v * 64U + o];
        if (vc == 0U) continue;
        uint32_t vStart = cum, vEnd = cum + vc;
        if (vEnd <= wantStart) { cum = vEnd; curV = v + 1U; curCum = vEnd; continue; }
        uint32_t takeS = (wantStart > vStart) ? (wantStart - vStart) : 0U;
        uint32_t takeE = (wantStart + outCnt < vEnd) ? (wantStart + outCnt - vStart) : vc;
        uint32_t takeN = takeE - takeS;
        uint32_t colOff = allMeta[v * 64U + 32U + o];
        LoadBytesB32(locRows + totalSlices * 64U,
                     wsRowBase + static_cast<uint64_t>(v) * Q_PK_CAP + colOff + takeS, takeN * 4U);
        sliceN[totalSlices] = takeN;
        ++totalSlices; ++outSliceCnt; remNeed -= takeN;
        if (takeE == vc) { cum = vEnd; curV = v + 1U; curCum = vEnd; }
    }
}

struct SchedTargetUb {
    __ubuf__ uint32_t* myCol;
    __ubuf__ uint32_t* myRowSt;
    __ubuf__ uint32_t* myRowCn;
};

static __attribute__((always_inline)) __aicore__ inline uint32_t SchedUnit32Coalesce(
    const SchedTargetUb& dst, const __ubuf__ uint32_t* sCol, const __ubuf__ uint32_t* sStart,
    const __ubuf__ uint32_t* sCnt, uint32_t li, uint32_t take) {
    uint32_t mc = 0U;
    for (uint32_t t = 0U; t < take; ++t) {
        uint32_t ix = li + t;
        bool merge = (mc > 0U) && (dst.myCol[mc - 1U] == sCol[ix]) &&
                     (dst.myRowSt[mc - 1U] + dst.myRowCn[mc - 1U] == sStart[ix]) &&
                     (dst.myRowCn[mc - 1U] + sCnt[ix] <= 64U);
        if (merge) {
            dst.myRowCn[mc - 1U] += sCnt[ix];
        } else {
            dst.myCol[mc] = sCol[ix]; dst.myRowSt[mc] = sStart[ix]; dst.myRowCn[mc] = sCnt[ix];
            ++mc;
        }
    }
    return mc;
}

static __attribute__((always_inline)) __aicore__ inline bool SchedUnit32Pass1Col(
    uint32_t o, uint32_t tot, uint32_t target, uint32_t nHigh, uint32_t lowRemAiv, uint32_t vid,
    uint32_t& highMade, uint32_t& lowMade, uint32_t& aivIdx,
    uint32_t* lowCols, uint32_t* lowRem, uint32_t& nLow,
    const SchedTargetUb& dst, uint32_t& outMyCnt) {
    uint32_t st = 0U, en = tot, remU = (tot + 31U) >> 5;
    while (target == 3U && remU >= 3U && highMade < nHigh) {
        uint32_t tail = ((en - st - 1U) & 31U) + 1U, s1 = en - tail;
        if (aivIdx == vid) {
            outMyCnt = 2U;
            dst.myCol[0] = o; dst.myRowSt[0] = st; dst.myRowCn[0] = 64U;
            dst.myCol[1] = o; dst.myRowSt[1] = s1; dst.myRowCn[1] = tail;
            return true;
        }
        st += 64U; en = s1; remU -= 3U; ++highMade; ++aivIdx;
    }
    while (target >= 2U && remU >= 2U && lowMade < lowRemAiv) {
        uint32_t cn = (en - st < 64U) ? (en - st) : 64U;
        if (aivIdx == vid) {
            outMyCnt = 1U;
            dst.myCol[0] = o; dst.myRowSt[0] = st; dst.myRowCn[0] = cn;
            return true;
        }
        st += cn; remU -= 2U; ++lowMade; ++aivIdx;
    }
    if (st < en) { lowCols[nLow] = o; lowRem[nLow] = (st << 16) | (en - st); ++nLow; }
    return false;
}

static __attribute__((always_inline)) __aicore__ inline void SchedUnit32Run(
    uint32_t width, uint32_t numAiv, uint32_t vid, uint32_t totUnits,
    const __ubuf__ uint32_t* totBuf, const SchedTargetUb& dst, uint32_t& outMyCnt) {
    uint32_t target = (totUnits + numAiv - 1U) / numAiv;
    uint32_t nHigh  = (target > 1U) ? (totUnits - (target - 1U) * numAiv) : totUnits;
    uint32_t lowRemAiv = numAiv - nHigh, highMade = 0U, lowMade = 0U, aivIdx = 0U, nLow = 0U;
    uint32_t lowCols[32], lowRem[32];
    for (uint32_t o = 0U; o < width; ++o) {
        if (SchedUnit32Pass1Col(o, totBuf[o], target, nHigh, lowRemAiv, vid,
                                highMade, lowMade, aivIdx, lowCols, lowRem, nLow, dst, outMyCnt)) return;
    }
    __ubuf__ uint32_t* sCol = UbAt<uint32_t>(SB_FIX1);
    __ubuf__ uint32_t* sStart = sCol + 160U, *sCnt = sCol + 320U;
    uint32_t nLeft = 0U;
    for (uint32_t idx = 0U; idx < nLow; ++idx) {
        uint32_t o = lowCols[idx], s = lowRem[idx] >> 16, e = s + (lowRem[idx] & 0xFFFFU);
        while (s < e) {
            uint32_t cn = (e - s < 32U) ? (e - s) : 32U;
            sCol[nLeft] = o; sStart[nLeft] = s; sCnt[nLeft] = cn;
            ++nLeft; s += cn;
        }
    }
    uint32_t li = 0U, lowTake = (target > 1U) ? (target - 1U) : 1U;
    while (li < nLeft && aivIdx < numAiv) {
        uint32_t want = (highMade < nHigh) ? target : lowTake;
        uint32_t take = (nLeft - li < want) ? (nLeft - li) : want;
        if (aivIdx == vid) { outMyCnt = SchedUnit32Coalesce(dst, sCol, sStart, sCnt, li, take); return; }
        li += take; if (highMade < nHigh) ++highMade; ++aivIdx;
    }
}

static __attribute__((always_inline)) __aicore__ inline bool SchedPairAssignSameCol(
    uint32_t width, uint32_t vid, uint32_t needPairs, const __ubuf__ uint32_t* totBuf,
    __ubuf__ uint32_t* uStart, __ubuf__ uint32_t* uEnd, __ubuf__ uint32_t* uRem,
    uint32_t& aivIdx, uint32_t& pairsMade, const SchedTargetUb& dst, uint32_t& outMyCnt) {
    for (uint32_t o = 0U; o < width && pairsMade < needPairs; ++o) {
        while (uRem[o] >= 2U && pairsMade < needPairs) {
            uint32_t b0 = uStart[o], b1 = uEnd[o] - 1U, tot = totBuf[o];
            if (aivIdx == vid) {
                outMyCnt = 2U;
                dst.myCol[0] = o; dst.myRowSt[0] = b0 << 6; dst.myRowCn[0] = (tot - (b0 << 6) < 64U) ? (tot - (b0 << 6)) : 64U;
                dst.myCol[1] = o; dst.myRowSt[1] = b1 << 6; dst.myRowCn[1] = (tot - (b1 << 6) < 64U) ? (tot - (b1 << 6)) : 64U;
                return true;
            }
            uStart[o] = b0 + 1U; uEnd[o] = b1; uRem[o] -= 2U; ++pairsMade; ++aivIdx;
        }
    }
    return false;
}

static __attribute__((always_inline)) __aicore__ inline void SchedPairAssignRun(
    uint32_t width, uint32_t numAiv, uint32_t vid, uint32_t totBat,
    const __ubuf__ uint32_t* totBuf, const SchedTargetUb& dst, uint32_t& outMyCnt) {
    __ubuf__ uint32_t* uStart = UbAt<uint32_t>(SB_FIX0), *uEnd = uStart + 32U, *uRem = uStart + 64U;
    __ubuf__ uint32_t* sCol = UbAt<uint32_t>(SB_FIX1), *sStart = sCol + 160U, *sCnt = sCol + 320U;
    uint32_t needPairs = totBat - numAiv, aivIdx = 0U, pairsMade = 0U;
    for (uint32_t o = 0U; o < width; ++o) {
        uint32_t nb = (totBuf[o] + 63U) >> 6;
        uRem[o] = nb; uStart[o] = 0U; uEnd[o] = nb;
    }
    if (SchedPairAssignSameCol(width, vid, needPairs, totBuf, uStart, uEnd, uRem, aivIdx, pairsMade, dst, outMyCnt)) return;
    uint32_t nSing = 0U;
    for (uint32_t o = 0U; o < width; ++o) {
        uint32_t tot = totBuf[o];
        for (uint32_t b = 0U; b < uRem[o]; ++b) {
            uint32_t loc = uStart[o] + b;
            sCol[nSing] = o; sStart[nSing] = loc << 6;
            sCnt[nSing] = (tot - (loc << 6) < 64U) ? (tot - (loc << 6)) : 64U;
            ++nSing;
        }
    }
    uint32_t si = 0U;
    while (si < nSing) {
        bool two = (pairsMade < needPairs && si + 1U < nSing);
        if (aivIdx == vid) {
            outMyCnt = two ? 2U : 1U;
            dst.myCol[0] = sCol[si]; dst.myRowSt[0] = sStart[si]; dst.myRowCn[0] = sCnt[si];
            if (two) { dst.myCol[1] = sCol[si + 1U]; dst.myRowSt[1] = sStart[si + 1U]; dst.myRowCn[1] = sCnt[si + 1U]; }
            return;
        }
        si += two ? 2U : 1U; if (two) ++pairsMade; ++aivIdx;
    }
}

static __attribute__((always_inline)) __aicore__ inline void SchedulePhase2(
    uint32_t width, uint32_t numAiv, uint32_t vid, bool fast77,
    const __ubuf__ uint32_t* totBuf, __ubuf__ uint32_t* colBaseBat,
    __ubuf__ uint32_t* myColUb, __ubuf__ uint32_t* myRowStUb, __ubuf__ uint32_t* myRowCnUb,
    uint32_t& outTotBat, uint32_t& outMyStart, uint32_t& outMyCnt, bool& outDirect) {
    uint32_t totBat = 0U, totUnits = 0U;
    for (uint32_t o = 0U; o < width; ++o) {
        colBaseBat[o] = totBat;
        uint32_t tot = totBuf[o];
        if (tot > 0U) { totBat += (tot + 63U) >> 6; totUnits += (tot + 31U) >> 5; }
    }
    outTotBat = totBat; outMyStart = 0U; outMyCnt = 0U; outDirect = false;
    if (totBat == 0U) return;

    bool useUnit32 = (fast77 && totBat > numAiv && totUnits <= 3U * numAiv);
    bool usePairAssign = (!useUnit32 && totBat > numAiv && totBat <= 2U * numAiv);
    outDirect = (useUnit32 || usePairAssign);
    SchedTargetUb dst = {myColUb, myRowStUb, myRowCnUb};
    if (useUnit32) {
        SchedUnit32Run(width, numAiv, vid, totUnits, totBuf, dst, outMyCnt);
    } else if (usePairAssign) {
        SchedPairAssignRun(width, numAiv, vid, totBat, totBuf, dst, outMyCnt);
    } else {
        uint32_t bBase = totBat / numAiv, bRem = totBat % numAiv;
        outMyStart = vid * bBase + (vid < bRem ? vid : bRem);
        outMyCnt = bBase + (vid < bRem ? 1U : 0U);
    }
}

#endif  // !__DAV_C220_CUBE__ && !ASCENDC_CPU_DEBUG

}  // namespace cg_v19
