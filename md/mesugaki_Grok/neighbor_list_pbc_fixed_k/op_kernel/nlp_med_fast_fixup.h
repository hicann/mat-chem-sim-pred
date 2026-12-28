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

namespace neighbor_v5 {

static __aicore__ __attribute__((always_inline)) inline int32_t MedFastCountGuardBits(
    int32_t qb, int32_t nWords32)
{
    using namespace med_ub;
    const __ubuf__ uint32_t* pGrdW = UbU32(CMP_HALF);
    int32_t totG = 0;
    for (int32_t q = 0; q < qb; ++q) {
        const __ubuf__ uint32_t* pg = pGrdW + q * 32;
        for (int32_t w = 0; w < nWords32; ++w) {
            uint32_t gw = pg[w];
            if (gw != 0u) totG += FastPop32(gw);
        }
    }
    return totG;
}

static __aicore__ __attribute__((always_inline)) inline void MedFastFixGuardWord(
    FastBox& fb, float xi, float yi, float zi, int32_t q, int32_t w, int32_t nPad,
    uint32_t gm, uint32_t& sw)
{
    using namespace med_ub;
    const __ubuf__ float* pX = UbF32(PXH);
    const __ubuf__ float* pY = UbF32(PYH);
    const __ubuf__ float* pZ = UbF32(PZH);
    __ubuf__ float* pD2 = UbF32(T6);
    while (gm != 0u) {
        int32_t bit = FastCtz32(gm);
        gm &= (gm - 1u);
        int32_t j = (w << 5) + bit;
        int32_t slot = q * nPad + j;
        float exD = 0.0f;
        if (ExactPairFastRaw(fb, xi, yi, zi, pX[j], pY[j], pZ[j], ScalarSqrtApprox(pD2[slot]), exD)) {
            pD2[slot] = exD * exD;
            sw |= (1u << bit);
        } else {
            sw &= ~(1u << bit);
        }
    }
}

__attribute__((noinline)) __aicore__ inline bool MedFastSmallGuardFix(
    FastBox& fb, int32_t curI, int32_t qb, int32_t nPad, int32_t* stripSurv, int32_t& maxSurv)
{
    using namespace med_ub;
    const __ubuf__ uint32_t* pGrdW = UbU32(CMP_HALF);
    __ubuf__ uint32_t* pSurvW = UbU32(CMP_SURV);
    const __ubuf__ float* pX = UbF32(PXH);
    const __ubuf__ float* pY = UbF32(PYH);
    const __ubuf__ float* pZ = UbF32(PZH);
    int32_t nWords32 = nPad >> 5;
    if (MedFastCountGuardBits(qb, nWords32) > 16) return false;
    int32_t newMax = 0;
    for (int32_t q = 0; q < qb; ++q) {
        const __ubuf__ uint32_t* pg = pGrdW + q * 32;
        __ubuf__ uint32_t* ps = pSurvW + q * 32;
        bool modRow = false;
        int32_t ai = curI + q;
        float xi = pX[ai], yi = pY[ai], zi = pZ[ai];
        for (int32_t w = 0; w < nWords32; ++w) {
            uint32_t gm = pg[w];
            if (gm == 0u) continue;
            modRow = true;
            uint32_t sw = ps[w];
            MedFastFixGuardWord(fb, xi, yi, zi, q, w, nPad, gm, sw);
            ps[w] = sw;
        }
        if (modRow) {
            int32_t vc = 0;
            for (int32_t w = 0; w < nWords32; ++w) vc += FastPop32(ps[w]);
            stripSurv[q] = vc;
        }
        if (stripSurv[q] > newMax) newMax = stripSurv[q];
    }
    maxSurv = newMax;
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void MedFastFixTieCluster(
    FastBox& fb, float xi, float yi, float zi, float pinf,
    __ubuf__ float* sd, __ubuf__ int32_t* si, int32_t L, int32_t R, bool& rowRej)
{
    using namespace med_ub;
    const __ubuf__ float* pX = UbF32(PXH);
    const __ubuf__ float* pY = UbF32(PYH);
    const __ubuf__ float* pZ = UbF32(PZH);
    for (int32_t k = L; k <= R; ++k) {
        int32_t j = si[k];
        if (j < 0) continue;
        float exD = 0.0f;
        if (ExactPairFastRaw(fb, xi, yi, zi, pX[j], pY[j], pZ[j], sd[k], exD)) {
            sd[k] = exD;
        } else {
            sd[k] = pinf;
            si[k] = -1;
            rowRej = true;
        }
    }
    SortClusterInPlace(sd, si, L, R);
}

static __aicore__ __attribute__((always_inline)) inline void MedFastFixActiveTieRow(
    FastBox& fb, int32_t ai, int32_t stride, int32_t q, float pinf,
    const uint32_t rowAct[4], const uint32_t rowExp[4], int32_t& vc)
{
    using namespace med_ub;
    float xi = UbF32(PXH)[ai], yi = UbF32(PYH)[ai], zi = UbF32(PZH)[ai];
    __ubuf__ float* sd = UbF32(T0) + q * stride;
    __ubuf__ int32_t* si = UbI32(T1) + q * stride;
    bool rowRej = false;
    int32_t pos = 0;
    while (pos < vc) {
        int32_t w = pos >> 5;
        uint32_t em = rowExp[w] & (0xFFFFFFFFu << (pos & 31));
        if (em == 0u) { pos = (w + 1) << 5; continue; }
        int32_t L = (w << 5) + FastCtz32(em);
        if (L >= vc) break;
        int32_t R = L;
        while (R + 1 < vc && (((rowAct[R >> 5] >> (R & 31)) & 1u) != 0u)) ++R;
        MedFastFixTieCluster(fb, xi, yi, zi, pinf, sd, si, L, R, rowRej);
        pos = R + 1;
    }
    if (rowRej) {
        int32_t dst = 0;
        for (int32_t k = 0; k < vc; ++k) {
            if (si[k] >= 0) { sd[dst] = sd[k]; si[dst] = si[k]; ++dst; }
        }
        for (int32_t k = dst; k < vc; ++k) { sd[k] = pinf; si[k] = -1; }
        vc = dst;
    }
}

__attribute__((noinline)) __aicore__ inline bool MedFastActiveTieFix(
    FastBox& fb, int32_t curI, int32_t qb, int32_t K, int32_t stride, int32_t* stripSurv)
{
    using namespace med_ub;
    const __ubuf__ uint32_t* pTieW = UbU32(CMP0);
    int32_t rowWords = stride >> 5;
    uint32_t rowAct[8][4];
    uint32_t rowExp[8][4];
    int32_t rowHas[8];
    int32_t totExp = 0;
    for (int32_t q = 0; q < qb; ++q) {
        rowHas[q] = 0;
        if (stripSurv[q] <= 1) continue;
        int32_t ec = 0, hiTmp = 0;
        BuildActiveRowTieMasks(pTieW + q * rowWords, rowWords, stride, K, rowAct[q], rowExp[q], ec, hiTmp);
        if (ec > 0) {
            rowHas[q] = 1;
            totExp += ec;
        }
    }
    if (totExp > 24) return false;
    float pinf = PosInfF();
    for (int32_t q = 0; q < qb; ++q) {
        if (rowHas[q] == 0) continue;
        MedFastFixActiveTieRow(fb, curI + q, stride, q, pinf, rowAct[q], rowExp[q], stripSurv[q]);
    }
    return true;
}

struct MedFastLargeCtx {
    GM_ADDR idxGm;
    GM_ADDR distGm;
    GM_ADDR numGm;
    int32_t b, N, K, nPad, curI, qb, maxOutAtoms;
    uint8_t totReps;
    float epsTie;
};

static __aicore__ __attribute__((always_inline)) inline void MedFastLargeExtractAndSortRow(
    const MedFastLargeCtx& lc, int32_t q, int32_t mS)
{
    using namespace med_ub;
    int32_t sPad64 = (mS + 63) & ~63;
    uint8_t sReps = static_cast<uint8_t>(sPad64 >> 6);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(lc.N));
    uint32_t srcM = CMP_SURV + static_cast<uint32_t>(q) * 128u;
    uint32_t srcV = T6 + static_cast<uint32_t>(q * lc.nPad) * 4u;
    vreducev2(UbU32(S_D2), UbU32(srcV), UbU32(srcM), 1, 1, 0, 8, 0);
    vreducev2(UbU32(S_IDX), UbU32(IDX_I32), UbU32(srcM), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vmuls(UbF32(S_D2), UbF32(S_D2), -1.0f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    uint32_t sortedOff = HardwareSortPairs(S_D2, S_IDX, SORT_A, SORT_B, mS);
    UnpackSortedD2AndSqrt(sortedOff, T0, T1, M_EVEN, M_ODD, mS, sReps);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(mS));
    vreducev2(UbU32(T2), UbU32(T0), UbU32(SHIFT1), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vsub(UbF32(T2), UbF32(T2), UbF32(T0), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(UbU8(CMP0), UbF32(T2), static_cast<float>(lc.epsTie), sReps, 1, 1, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline bool MedFastLargeScanTies(
    int32_t K, int32_t mS, bool& anyTie, int32_t& hi, int32_t& nTied)
{
    using namespace med_ub;
    const __ubuf__ uint64_t* pT64 = UbU64(CMP0);
    int32_t lim = (K < mS) ? K : mS;
    int32_t checkLim = (lim < mS) ? lim : (mS - 1);
    anyTie = false;
    hi = 0;
    nTied = 0;
    if (checkLim > 0) {
        uint64_t m0 = (checkLim >= 64) ? ~0ULL : ((1ULL << checkLim) - 1ULL);
        uint64_t tOr = pT64[0] & m0;
        if (checkLim > 64) {
            uint64_t m1 = (checkLim >= 128) ? ~0ULL : ((1ULL << (checkLim - 64)) - 1ULL);
            tOr |= pT64[1] & m1;
        }
        anyTie = (tOr != 0ULL);
    }
    if (!anyTie) return true;
    const __ubuf__ uint32_t* pT = UbU32(CMP0);
    for (int32_t k = 0; k < checkLim; ++k) {
        if (((pT[k >> 5] >> (k & 31)) & 1u) != 0u) {
            int32_t r = k + 1;
            while (r < mS - 1 && (((pT[r >> 5] >> (r & 31)) & 1u) != 0u)) ++r;
            nTied += (r - k + 1);
            hi = r + 1;
            k = r;
        }
    }
    return (nTied <= 32);
}

static __aicore__ __attribute__((always_inline)) inline bool MedFastLargeResolveTies(
    FastBox& fb, int32_t ai, int32_t K, float pinf, int32_t& mS, bool& anyTie)
{
    using namespace med_ub;
    int32_t hi = 0, nTied = 0;
    if (!MedFastLargeScanTies(K, mS, anyTie, hi, nTied)) return false;
    if (!anyTie) return true;
    const __ubuf__ uint32_t* pT = UbU32(CMP0);
    float xi = UbF32(PXH)[ai], yi = UbF32(PYH)[ai], zi = UbF32(PZH)[ai];
    __ubuf__ float* sd = UbF32(T0);
    __ubuf__ int32_t* si = UbI32(T1);
    bool rowRej = false;
    int32_t k = 0;
    while (k < hi - 1) {
        if (((pT[k >> 5] >> (k & 31)) & 1u) == 0u) { ++k; continue; }
        int32_t L = k, R = k + 1;
        while (R < mS - 1 && (((pT[R >> 5] >> (R & 31)) & 1u) != 0u)) ++R;
        MedFastFixTieCluster(fb, xi, yi, zi, pinf, sd, si, L, R, rowRej);
        k = R + 1;
    }
    if (rowRej) {
        int32_t dst = 0;
        for (int32_t t = 0; t < mS; ++t) {
            if (si[t] >= 0) { sd[dst] = sd[t]; si[dst] = si[t]; ++dst; }
        }
        mS = dst;
    }
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void MedFastLargeFillPartialVec(
    uint32_t oByte, int32_t K, int32_t take, float pinf)
{
    using namespace med_ub;
    if (K >= 64) {
        ResetMaskAll();
        uint8_t kReps = static_cast<uint8_t>(K >> 6);
        vector_dup(UbI32(OUT_IDX + oByte), -1, kReps, 1, 1, 8, 8);
        vector_dup(UbF32(OUT_DIST + oByte), pinf, kReps, 1, 1, 8, 8);
    } else {
        set_vector_mask(0ULL, (1ULL << K) - 1ULL);
        vector_dup(UbI32(OUT_IDX + oByte), -1, 1, 1, 1, 8, 8);
        vector_dup(UbF32(OUT_DIST + oByte), pinf, 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    if (take > 0) {
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(take));
        vadds(UbI32(OUT_IDX + oByte), UbI32(T1), 0, 1, 1, 1, 8, 8);
        vadds(UbF32(OUT_DIST + oByte), UbF32(T0), 0.0f, 1, 1, 1, 8, 8);
        set_mask_norm();
        ResetMaskAll();
        pipe_barrier(PIPE_V);
    } else {
        ResetMaskAll();
    }
}

static __aicore__ __attribute__((always_inline)) inline void MedFastLargeWriteRowVec(
    int32_t bufCnt, int32_t K, int32_t take, float pinf, bool anyTie)
{
    using namespace med_ub;
    if (anyTie) {
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }
    uint32_t oByte = static_cast<uint32_t>(bufCnt * K) * 4u;
    set_mask_norm();
    if (take == K) {
        if (K >= 64) {
            ResetMaskAll();
            uint8_t kReps = static_cast<uint8_t>(K >> 6);
            vadds(UbI32(OUT_IDX + oByte), UbI32(T1), 0, kReps, 1, 1, 8, 8);
            vadds(UbF32(OUT_DIST + oByte), UbF32(T0), 0.0f, kReps, 1, 1, 8, 8);
        } else {
            set_vector_mask(0ULL, (1ULL << K) - 1ULL);
            vadds(UbI32(OUT_IDX + oByte), UbI32(T1), 0, 1, 1, 1, 8, 8);
            vadds(UbF32(OUT_DIST + oByte), UbF32(T0), 0.0f, 1, 1, 1, 8, 8);
            ResetMaskAll();
        }
        pipe_barrier(PIPE_V);
        return;
    }
    MedFastLargeFillPartialVec(oByte, K, take, pinf);
}

static __aicore__ __attribute__((always_inline)) inline void MedFastLargeEmitRow(
    const MedFastLargeCtx& lc, int32_t ai, int32_t mS, float pinf, bool anyTie,
    int64_t& bufBaseG, int32_t& bufCnt)
{
    using namespace med_ub;
    int32_t K = lc.K;
    if (bufCnt == lc.maxOutAtoms) {
        FlushTier1Out(lc.idxGm, lc.distGm, lc.numGm, OUT_IDX, OUT_DIST, OUT_NUM,
                      K, bufBaseG, bufCnt, static_cast<int64_t>(lc.b) * lc.N + ai);
    }
    int32_t take = mS < K ? mS : K;
    if (K == 8 || K == 16 || K == 32 || K == 64 || K == 128) {
        MedFastLargeWriteRowVec(bufCnt, K, take, pinf, anyTie);
    } else {
        __ubuf__ int32_t* oI = UbI32(OUT_IDX) + bufCnt * K;
        __ubuf__ float* oD = UbF32(OUT_DIST) + bufCnt * K;
        const __ubuf__ int32_t* si = UbI32(T1);
        const __ubuf__ float* sd = UbF32(T0);
        for (int32_t k = 0; k < take; ++k) { oI[k] = si[k]; oD[k] = sd[k]; }
        for (int32_t k = take; k < K; ++k) { oI[k] = -1; oD[k] = pinf; }
    }
    UbI32(OUT_NUM)[bufCnt] = take;
    ++bufCnt;
    if (bufCnt == lc.maxOutAtoms) {
        FlushTier1Out(lc.idxGm, lc.distGm, lc.numGm, OUT_IDX, OUT_DIST, OUT_NUM,
                      K, bufBaseG, bufCnt, static_cast<int64_t>(lc.b) * lc.N + ai + 1);
    }
}

__attribute__((noinline)) __aicore__ inline int32_t MedFastLargeSurvStrip(
    FastBox& fb, const MedFastLargeCtx& lc, const int32_t* stripSurv,
    int64_t& bufBaseG, int32_t& bufCnt)
{
    using namespace med_ub;
    __ubuf__ float* sd = UbF32(T0);
    float pinf = PosInfF();
    int32_t K = lc.K;
    for (int32_t q = 0; q < lc.qb; ++q) {
        int32_t mS = stripSurv[q];
        int32_t ai = lc.curI + q;
        if (mS <= 0) {
            if (bufCnt == lc.maxOutAtoms) {
                FlushTier1Out(lc.idxGm, lc.distGm, lc.numGm, OUT_IDX, OUT_DIST, OUT_NUM,
                              K, bufBaseG, bufCnt, static_cast<int64_t>(lc.b) * lc.N + ai);
            }
            WriteRowNoVS(UbF32(OUT_DIST) + bufCnt * K, UbI32(OUT_IDX) + bufCnt * K, T0, T1, 0, K);
            UbI32(OUT_NUM)[bufCnt] = 0;
            ++bufCnt;
            continue;
        }
        MedFastLargeExtractAndSortRow(lc, q, mS);
        if (fb.isOrtho && sd[0] == 0.0f) return q;
        bool anyTie = false;
        if (!MedFastLargeResolveTies(fb, ai, K, pinf, mS, anyTie)) return q;
        MedFastLargeEmitRow(lc, ai, mS, pinf, anyTie, bufBaseG, bufCnt);
        if (q + 1 < lc.qb) { SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0); }
    }
    return lc.qb;
}

}  // namespace neighbor_v5
