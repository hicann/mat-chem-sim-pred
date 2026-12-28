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

namespace NsDirectTile {

__aicore__ inline void TileS1BuildShiftD2(
    uint64_t ubBase, BoxMeta& meta, int32_t N_pad, uint8_t repR, uint8_t repRN, uint32_t relI0)
{
    __ubuf__ float* pPwh[3] = {
        UbPtr<float>(ubBase, OFF_PWH), UbPtr<float>(ubBase, OFF_PWH) + N_pad, UbPtr<float>(ubBase, OFF_PWH) + 2 * N_pad
    };
    __ubuf__ float* pW[3] = {
        UbPtr<float>(ubBase, OFF_W), UbPtr<float>(ubBase, OFF_W) + N_pad, UbPtr<float>(ubBase, OFF_W) + 2 * N_pad
    };
    __ubuf__ float* bPwh[3] = {
        UbPtr<float>(ubBase, OFF_BRCB_PWH), UbPtr<float>(ubBase, OFF_BRCB_PWH + BRCB_AXIS_BYTES),
        UbPtr<float>(ubBase, OFF_BRCB_PWH + 2U * BRCB_AXIS_BYTES)
    };
    __ubuf__ float* bW[3] = {
        UbPtr<float>(ubBase, OFF_BRCB_W), UbPtr<float>(ubBase, OFF_BRCB_W + BRCB_AXIS_BYTES),
        UbPtr<float>(ubBase, OFF_BRCB_W + 2U * BRCB_AXIS_BYTES)
    };
    __ubuf__ float* kw[3] = {UbPtr<float>(ubBase, WsOff(0)), UbPtr<float>(ubBase, WsOff(2)),
                             UbPtr<float>(ubBase, WsOff(4))};
    __ubuf__ float* dp[3] = {UbPtr<float>(ubBase, WsOff(6)), UbPtr<float>(ubBase, WsOff(8)),
                             UbPtr<float>(ubBase, WsOff(10))};
    __ubuf__ float* sh[3] = {UbPtr<float>(ubBase, WsOff(12)), UbPtr<float>(ubBase, WsOff(14)),
                             UbPtr<float>(ubBase, WsOff(16))};
    for (int a = 0; a < 3; ++a) {
        if (!meta.noWrap) {
            vsub(kw[a] + 0, bW[a] + relI0 * 8U, pW[a] + 0, repR, 1U, 0U, 1U, 16U, 1U, 0U);
            vsub(kw[a] + 64, bW[a] + relI0 * 8U, pW[a] + 64, repR, 1U, 0U, 1U, 16U, 1U, 0U);
        }
        vsub(dp[a] + 0, bPwh[a] + relI0 * 8U, pPwh[a] + 0, repR, 1U, 0U, 1U, 16U, 1U, 0U);
        vsub(dp[a] + 64, bPwh[a] + relI0 * 8U, pPwh[a] + 64, repR, 1U, 0U, 1U, 16U, 1U, 0U);
    }
    pipe_barrier(PIPE_V);
    if (!meta.noWrap) {
        vconv_f322f32r(kw[0], kw[0], repRN, 1U, 1U, 8U, 8U);
        vconv_f322f32r(kw[1], kw[1], repRN, 1U, 1U, 8U, 8U);
        vconv_f322f32r(kw[2], kw[2], repRN, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        VecMatMul3(sh, kw, UbPtr<float>(ubBase, WsOff(18)), UbPtr<float>(ubBase, WsOff(20)),
                   UbPtr<float>(ubBase, WsOff(22)), meta.B, meta.isOrtho, meta.isUpperZero, repRN);
        vsub(dp[0], dp[0], sh[0], repRN, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(dp[1], dp[1], sh[1], repRN, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(dp[2], dp[2], sh[2], repRN, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void TileS1BuildMasks(
    uint64_t ubBase, BoxMeta& meta, uint8_t repRN, uint64_t validMask0, uint64_t validMask1,
    int32_t R, uint32_t i0, bool checkKw, bool batchSkipFast)
{
    __ubuf__ float* kw[3] = {UbPtr<float>(ubBase, WsOff(0)), UbPtr<float>(ubBase, WsOff(2)),
                             UbPtr<float>(ubBase, WsOff(4))};
    __ubuf__ float* dp[3] = {UbPtr<float>(ubBase, WsOff(6)), UbPtr<float>(ubBase, WsOff(8)),
                             UbPtr<float>(ubBase, WsOff(10))};
    __ubuf__ float* d2S1 = UbPtr<float>(ubBase, WsOff(24));
    vmul(dp[0], dp[0], dp[0], repRN, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(dp[1], dp[1], dp[1], repRN, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(dp[2], dp[2], dp[2], repRN, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(d2S1, dp[0], dp[1], repRN, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(d2S1, d2S1, dp[2], repRN, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    if (checkKw) {
        vabs(kw[0], kw[0], repRN, 1U, 1U, 8U, 8U); vabs(kw[1], kw[1], repRN, 1U, 1U, 8U, 8U);
        vabs(kw[2], kw[2], repRN, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        vadd(kw[0], kw[0], kw[1], repRN, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
        vadd(kw[0], kw[0], kw[2], repRN, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
        float kwLim = 0.5f;
        vcmpvs_ge(UbPtr<uint8_t>(ubBase, OFF_MASK_KW), kw[0], kwLim, repRN, 1U, 1U, 8U, 8U);
    }
    vcmpvs_lt(UbPtr<uint8_t>(ubBase, OFF_MASK_SURV), d2S1, meta.r_hi2, repRN, 1U, 1U, 8U, 8U);
    if (!batchSkipFast) {
        vcmpvs_ge(UbPtr<uint8_t>(ubBase, OFF_MASK_NEAR), d2S1, meta.r_lo2, repRN, 1U, 1U, 8U, 8U);
    }
    __ubuf__ uint64_t* pValM = UbPtr<uint64_t>(ubBase, OFF_MASK_VALID);
    for (int32_t r = 0; r < R; ++r) {
        uint32_t i = i0 + static_cast<uint32_t>(r);
        uint64_t v0 = validMask0, v1 = validMask1;
        if (i < 64U) { v0 &= ~(1ULL << i); } else { v1 &= ~(1ULL << (i - 64U)); }
        pValM[2 * r] = v0; pValM[2 * r + 1] = v1;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID2); wait_flag(PIPE_S, PIPE_V, EVENT_ID2); pipe_barrier(PIPE_V);
    vand(UbPtr<uint16_t>(ubBase, OFF_MASK_SURV), UbPtr<uint16_t>(ubBase, OFF_MASK_SURV),
         UbPtr<uint16_t>(ubBase, OFF_MASK_VALID), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
}

__aicore__ inline void TileS1D2AndMask(
    uint64_t ubBase, BoxMeta& meta, int32_t N_pad, uint8_t repN, uint64_t validMask0, uint64_t validMask1,
    int32_t R, uint32_t i0, uint32_t relI0, bool checkKw, bool batchSkipFast)
{
    const uint8_t repR = static_cast<uint8_t>(R), repRN = static_cast<uint8_t>(R * static_cast<int32_t>(repN));
    TileS1BuildShiftD2(ubBase, meta, N_pad, repR, repRN, relI0);
    TileS1BuildMasks(ubBase, meta, repRN, validMask0, validMask1, R, i0, checkKw, batchSkipFast);
}

__aicore__ inline int32_t TileS1SkipFastCollect(
    uint64_t ubBase, int32_t N_pad, int32_t T, int32_t cOff, int32_t R, uint32_t K_ub,
    bool& outInited, uint8_t* chunkDsTileR, uint8_t* chunkDsM)
{
    if (!outInited) {
        uint8_t repRem = static_cast<uint8_t>((static_cast<uint32_t>(T - cOff) * K_ub + 63U) >> 6U);
        vector_dup(UbPtr<int32_t>(ubBase, OFF_OUT_IDX) + cOff * static_cast<int32_t>(K_ub),
                   static_cast<int32_t>(-1), repRem, 1U, 1U, 8U, 8U);
        vector_dup(UbPtr<float>(ubBase, OFF_OUT_DIST) + cOff * static_cast<int32_t>(K_ub),
                   __builtin_inff(), repRem, 1U, 1U, 8U, 8U);
        outInited = true;
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    __ubuf__ uint64_t* mSurv64 = UbPtr<uint64_t>(ubBase, OFF_MASK_SURV);
    int32_t nChunkDs = 0;
    for (int32_t r = 0; r < R; ++r) {
        uint64_t s0 = (N_pad == 64) ? mSurv64[r] : mSurv64[2 * r];
        uint64_t s1 = (N_pad == 64) ? 0ULL : mSurv64[2 * r + 1];
        uint32_t M = static_cast<uint32_t>(bcnt1(s0) + bcnt1(s1));
        if (M == 0U) { continue; }
        int32_t tr = cOff + r;
        __ubuf__ uint64_t* fm = UbPtr<uint64_t>(ubBase, OFF_FINAL_MASK + static_cast<uint32_t>(tr) * 32U);
        fm[0] = s0; fm[1] = s1;
        chunkDsTileR[nChunkDs] = static_cast<uint8_t>(tr);
        chunkDsM[nChunkDs] = static_cast<uint8_t>(M);
        ++nChunkDs;
    }
    if (nChunkDs > 0) { set_flag(PIPE_S, PIPE_V, EVENT_ID1); wait_flag(PIPE_S, PIPE_V, EVENT_ID1); }
    return nChunkDs;
}

__aicore__ inline void TileS1SortMerge(
    uint64_t ubBase, int32_t N_pad, int32_t R, uint8_t repR, uint8_t repRN, bool checkKw)
{
    __ubuf__ float* fVal = UbPtr<float>(ubBase, WsOff(0)), *fIdxF = UbPtr<float>(ubBase, WsOff(2));
    __ubuf__ int32_t* fIdxI = UbPtr<int32_t>(ubBase, WsOff(2)), *ir = UbPtr<int32_t>(ubBase, OFF_IDX_RAMP);
    __ubuf__ uint8_t* pSurv = UbPtr<uint8_t>(ubBase, OFF_MASK_SURV);
    if (checkKw) {
        vor(UbPtr<uint16_t>(ubBase, OFF_MASK_NEAR), UbPtr<uint16_t>(ubBase, OFF_MASK_NEAR),
            UbPtr<uint16_t>(ubBase, OFF_MASK_KW), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    vmuls(fVal, UbPtr<float>(ubBase, WsOff(24)), -1.0f, repRN, 1U, 1U, 8U, 8U);
    vadds(fIdxI + 0, ir + 0, static_cast<int32_t>(0), repR, 1U, 1U, 16U, 0U);
    vadds(fIdxI + 64, ir + 64, static_cast<int32_t>(0), repR, 1U, 1U, 16U, 0U);
    set_cmpmask(UbPtr<float>(ubBase, OFF_CONST_M1)); pipe_barrier(PIPE_V);
    vand(UbPtr<uint16_t>(ubBase, OFF_MASK_FLAG), UbPtr<uint16_t>(ubBase, OFF_MASK_SURV),
         UbPtr<uint16_t>(ubBase, OFF_MASK_NEAR), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsel(fIdxF, fIdxF, pSurv, repRN, 1U, 1U, 1U, 8U, 8U, 8U, 1U);
    set_cmpmask(UbPtr<float>(ubBase, OFF_CONST_NINF)); pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    vsel(fVal, fVal, pSurv, repRN, 1U, 1U, 1U, 8U, 8U, 8U, 1U); pipe_barrier(PIPE_V);
    vbitsort(UbPtr<float>(ubBase, WsOff(4)), fVal, UbPtr<uint32_t>(ubBase, WsOff(2)),
             static_cast<uint8_t>(R * (N_pad >> 5))); pipe_barrier(PIPE_V);
    if (N_pad == 128) {
        constexpr uint64_t kSrc1_32x4 = 32ULL | (32ULL << 16U) | (32ULL << 32U) | (32ULL << 48U);
        __ubuf__ float* pPB = UbPtr<float>(ubBase, WsOff(4));
        __ubuf__ float* aa[4] = {pPB, pPB + 64U, pPB + 128U, pPB + 192U};
        vmrgsort4(UbPtr<float>(ubBase, WsOff(8)), aa, kSrc1_32x4, static_cast<uint64_t>(repR) | (0xFULL << 8U));
    } else {
        constexpr uint64_t kSrc1_32x2 = 32ULL | (32ULL << 16U), kCfg_2way1 = 1ULL | (0x3ULL << 8U);
        __ubuf__ float* sA = UbPtr<float>(ubBase, WsOff(4)), *dB = UbPtr<float>(ubBase, WsOff(8));
        #pragma clang loop unroll(disable)
        for (int32_t r = 0; r < R; ++r, sA += 128U, dB += 128U) {
            __ubuf__ float* aa[4] = {sA, sA + 64U, sA, sA};
            vmrgsort4(dB, aa, kSrc1_32x2, kCfg_2way1);
        }
    }
    pipe_barrier(PIPE_V);
}

__aicore__ inline void TileS1BuildTieMask(
    uint64_t ubBase, float tieD2Eps, __ubuf__ float* extDist, __ubuf__ float* oDist,
    __ubuf__ float* tieShift, int32_t N_pad, int32_t R, uint8_t repR, uint32_t K_ub,
    uint32_t tieStride, uint8_t srcRS)
{
    uint64_t shiftCnt = (tieStride == 64U) ? ((N_pad == 64) ? 64ULL : 65ULL) : 128ULL;
    set_mask_count(); set_vector_mask(0ULL, shiftCnt);
    for (int32_t r = 0; r < R; ++r) {
        CompactB32(tieShift + static_cast<uint32_t>(r) * tieStride,
                   extDist + static_cast<uint32_t>(r) * static_cast<uint32_t>(N_pad),
                   UbPtr<uint32_t>(ubBase, OFF_MASK_SHIFT1));
    }
    set_mask_norm(); set_vector_mask(~0ULL, ~0ULL); pipe_barrier(PIPE_V);
    vsqrt(oDist, oDist, static_cast<uint8_t>((static_cast<uint32_t>(R) * K_ub + 63U) >> 6U), 1U, 1U, 8U, 8U);
    vsub(tieShift, extDist, tieShift, (tieStride == 64U) ? repR : static_cast<uint8_t>(R * 2),
         1U, 1U, 1U, 8U, (tieStride == 64U) ? srcRS : uint8_t(8U), 8U);
    pipe_barrier(PIPE_V);
    vcmpvs_le(UbPtr<uint8_t>(ubBase, OFF_AUX_MASK2), tieShift, tieD2Eps,
              (tieStride == 64U) ? repR : static_cast<uint8_t>(R * 2), 1U, 1U, 8U, 8U);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
}

__aicore__ inline void TileS1ExtractAndTie(
    uint64_t ubBase, const BoxMeta& meta, int32_t N_pad, int32_t cOff, int32_t R, uint8_t repR,
    uint32_t K_ub, uint32_t tieStride)
{
    __ubuf__ float* extDist = UbPtr<float>(ubBase, WsOff(12)), *tieShift = UbPtr<float>(ubBase, WsOff(16));
    __ubuf__ int32_t* extIdx = UbPtr<int32_t>(ubBase, WsOff(14));
    __ubuf__ uint32_t* pMrgU = UbPtr<uint32_t>(ubBase, WsOff(8));
    uint16_t extReps = static_cast<uint16_t>(R * (N_pad >> 5));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(extDist), pMrgU, pMrgU, extReps, 1U, 1U, 8U, 0U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(extIdx), pMrgU, pMrgU, extReps, 1U, 2U, 8U, 0U);
    pipe_barrier(PIPE_V);
    __ubuf__ float* oDist = UbPtr<float>(ubBase, OFF_OUT_DIST) + cOff * static_cast<int32_t>(K_ub);
    __ubuf__ int32_t* oIdx = UbPtr<int32_t>(ubBase, OFF_OUT_IDX) + cOff * static_cast<int32_t>(K_ub);
    uint8_t dstRS = static_cast<uint8_t>(K_ub >> 3U), srcRS = static_cast<uint8_t>(N_pad >> 3);
    if (K_ub <= 64U) {
        uint32_t extN = (static_cast<uint32_t>(N_pad) < K_ub) ? static_cast<uint32_t>(N_pad) : K_ub;
        set_vector_mask(0ULL, (extN == 64U) ? ~0ULL : ((1ULL << extN) - 1ULL));
        vmuls(oDist, extDist, -1.0f, repR, 1U, 1U, dstRS, srcRS);
        vadds(oIdx, extIdx, static_cast<int32_t>(0), repR, 1U, 1U, dstRS, srcRS);
        set_vector_mask(~0ULL, ~0ULL);
    } else {
        vmuls(oDist, extDist, -1.0f, repR, 1U, 1U, dstRS, srcRS);
        vadds(oIdx, extIdx, static_cast<int32_t>(0), repR, 1U, 1U, dstRS, srcRS);
        if (N_pad == 128) {
            uint32_t extHi = K_ub - 64U;
            set_vector_mask(0ULL, (extHi == 64U) ? ~0ULL : ((1ULL << extHi) - 1ULL));
            vmuls(oDist + 64, extDist + 64, -1.0f, repR, 1U, 1U, dstRS, srcRS);
            vadds(oIdx + 64, extIdx + 64, static_cast<int32_t>(0), repR, 1U, 1U, dstRS, srcRS);
            set_vector_mask(~0ULL, ~0ULL);
        }
    }
    TileS1BuildTieMask(ubBase, meta.tie_d2_eps, extDist, oDist, tieShift, N_pad, R, repR, K_ub, tieStride, srcRS);
}

__aicore__ inline void TileS1FastSortAndExtract(
    uint64_t ubBase, const BoxMeta& meta, int32_t N_pad, uint8_t repN,
    int32_t cOff, int32_t R, uint32_t K_ub, uint32_t tieStride, bool checkKw)
{
    const uint8_t repR = static_cast<uint8_t>(R), repRN = static_cast<uint8_t>(R * static_cast<int32_t>(repN));
    TileS1SortMerge(ubBase, N_pad, R, repR, repRN, checkKw);
    TileS1ExtractAndTie(ubBase, meta, N_pad, cOff, R, repR, K_ub, tieStride);
}

__aicore__ inline bool TileTryPruneRow(
    const BoxMeta& meta, __ubuf__ float* extDist, int32_t N_pad, uint32_t K, uint32_t M,
    uint32_t r, uint32_t tr, uint64_t raw0, uint32_t& effM, uint8_t* pruneR, uint8_t* pruneTr,
    float* pruneD2, int32_t& nPrune)
{
    if (K > 64U || M <= K + 8U) { return false; }
    uint32_t kEnd = K;
    while (kEnd < M && kEnd <= 64U && ((raw0 >> (kEnd - 1U)) & 1ULL) != 0ULL) { ++kEnd; }
    if (kEnd > 64U || kEnd >= M - 8U || ((raw0 >> (kEnd - 1U)) & 1ULL) != 0ULL) { return false; }
    __ubuf__ float* rowExtD = extDist + r * static_cast<uint32_t>(N_pad);
    float d2A = -rowExtD[kEnd - 1U], d2B = -rowExtD[kEnd];
    if ((d2B - d2A) <= 1.6e-5f * d2B || (d2B - d2A) <= meta.tie_d2_eps) { return false; }
    pruneR[nPrune] = static_cast<uint8_t>(r); pruneTr[nPrune] = static_cast<uint8_t>(tr);
    pruneD2[nPrune] = 0.5f * (d2A + d2B); ++nPrune; effM = kEnd;
    return true;
}

__aicore__ inline bool TileRowNeedsTieCheck(
    __ubuf__ const uint64_t* mTie64, int32_t r, uint32_t M, uint32_t K, uint32_t tieStride, uint64_t& raw0)
{
    raw0 = 0ULL;
    uint32_t needCheck = (M < (K + 1U)) ? M : (K + 1U);
    if (needCheck < 2U) { return false; }
    uint32_t nGaps = needCheck - 1U;
    raw0 = (tieStride == 64U) ? mTie64[r] : mTie64[2 * r];
    uint64_t raw1 = (tieStride == 64U) ? 0ULL : mTie64[2 * r + 1];
    uint64_t m0 = (nGaps >= 64U) ? ~0ULL : ((1ULL << nGaps) - 1ULL);
    uint64_t m1 = (nGaps <= 64U) ? 0ULL : ((nGaps >= 128U) ? ~0ULL : ((1ULL << (nGaps - 64U)) - 1ULL));
    return ((raw0 & m0) | (raw1 & m1)) != 0ULL;
}

__aicore__ inline int32_t TileS1CollectRows(
    uint64_t ubBase, const BoxMeta& meta, int32_t N_pad, uint8_t repN, int32_t cOff, int32_t R,
    uint32_t K, uint32_t tieStride, const uint8_t* mArr, uint32_t flBits, int32_t nNonEmpty,
    bool& batchSkipFast, uint8_t* chunkDsTileR, uint8_t* chunkDsM)
{
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    __ubuf__ uint64_t* mSurv64 = UbPtr<uint64_t>(ubBase, OFF_MASK_SURV);
    __ubuf__ uint64_t* mTie64 = UbPtr<uint64_t>(ubBase, OFF_AUX_MASK2);
    __ubuf__ float* extDist = UbPtr<float>(ubBase, WsOff(12));
    uint8_t pruneR[R_S1], pruneTr[R_S1];
    float pruneD2[R_S1];
    int32_t nPrune = 0, nChunkDs = 0;
    for (int32_t r = 0; r < R; ++r) {
        uint32_t M = mArr[r];
        if (M == 0U) { continue; }
        bool hasFl = ((flBits >> static_cast<uint32_t>(r)) & 1U) != 0U;
        uint64_t raw0 = 0ULL;
        if (!hasFl && !TileRowNeedsTieCheck(mTie64, r, M, K, tieStride, raw0)) { continue; }
        int32_t tr = cOff + r;
        __ubuf__ uint64_t* fm = UbPtr<uint64_t>(ubBase, OFF_FINAL_MASK + static_cast<uint32_t>(tr) * 32U);
        fm[0] = (N_pad == 64) ? mSurv64[r] : mSurv64[2 * r];
        fm[1] = (N_pad == 64) ? 0ULL : mSurv64[2 * r + 1];
        uint32_t effM = M;
        if (!hasFl) {
            (void)TileTryPruneRow(meta, extDist, N_pad, K, M, static_cast<uint32_t>(r),
                                  static_cast<uint32_t>(tr), raw0, effM, pruneR, pruneTr, pruneD2, nPrune);
        }
        chunkDsTileR[nChunkDs] = static_cast<uint8_t>(tr); chunkDsM[nChunkDs] = static_cast<uint8_t>(effM); ++nChunkDs;
    }
    if (nNonEmpty >= 4 && nChunkDs * 2 >= nNonEmpty) { batchSkipFast = true; }
    if (nChunkDs > 0) { set_flag(PIPE_S, PIPE_V, EVENT_ID1); wait_flag(PIPE_S, PIPE_V, EVENT_ID1); }
    for (int32_t pi = 0; pi < nPrune; ++pi) {
        vcmpvs_lt(UbPtr<uint8_t>(ubBase, OFF_AUX_MASK),
                  UbPtr<float>(ubBase, WsOff(24)) + static_cast<uint32_t>(pruneR[pi]) * static_cast<uint32_t>(N_pad),
                  pruneD2[pi], repN, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V); set_vector_mask(0ULL, 0xFFULL);
        __ubuf__ uint16_t* fm16 = UbPtr<uint16_t>(ubBase, OFF_FINAL_MASK + static_cast<uint32_t>(pruneTr[pi]) * 32U);
        vand(fm16, fm16, UbPtr<uint16_t>(ubBase, OFF_AUX_MASK), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        set_vector_mask(~0ULL, ~0ULL); pipe_barrier(PIPE_V);
    }
    return nChunkDs;
}

__aicore__ inline int32_t TileS1CollectAndPrune(
    uint64_t ubBase, const BoxMeta& meta, int32_t N_pad, uint8_t repN, int32_t cOff, int32_t R,
    uint32_t K, uint32_t tieStride, bool& batchSkipFast, uint8_t* chunkDsTileR, uint8_t* chunkDsM)
{
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    __ubuf__ uint64_t* mSurv64 = UbPtr<uint64_t>(ubBase, OFF_MASK_SURV);
    __ubuf__ uint64_t* mFlag64 = UbPtr<uint64_t>(ubBase, OFF_MASK_FLAG);
    __ubuf__ int32_t* pNum = UbPtr<int32_t>(ubBase, OFF_OUT_NUM);
    uint8_t mArr[R_S1];
    uint32_t flBits = 0U;
    int32_t nNonEmpty = 0;
    for (int32_t r = 0; r < R; ++r) {
        uint32_t M = static_cast<uint32_t>(bcnt1(mSurv64[2 * r]) + bcnt1(mSurv64[2 * r + 1]));
        mArr[r] = static_cast<uint8_t>(M);
        if ((mFlag64[2 * r] | mFlag64[2 * r + 1]) != 0ULL) { flBits |= (1U << static_cast<uint32_t>(r)); }
        if (M > 0U) { ++nNonEmpty; pNum[cOff + r] = static_cast<int32_t>((M < K) ? M : K); }
    }
    return TileS1CollectRows(ubBase, meta, N_pad, repN, cOff, R, K, tieStride, mArr, flBits, nNonEmpty,
                             batchSkipFast, chunkDsTileR, chunkDsM);
}

__aicore__ inline void TileS1DispatchDS(
    const AscendC::LocalTensor<uint8_t>& root, uint64_t ubBase, DsQueue& dq, BoxMeta& meta,
    int32_t Ni, int32_t N_pad, uint32_t K, uint32_t K_ub, int32_t tStart,
    const uint8_t* chunkDsTileR, const uint8_t* chunkDsM, int32_t nChunkDs, bool isLastChunk)
{
    int32_t ci = 0;
    while (ci < nChunkDs || (isLastChunk && dq.nDS > 0)) {
        while (ci < nChunkDs) {
            uint32_t M = chunkDsM[ci], ma = (M + 7U) & ~7U;
            if (dq.totalDS + ma > P_MAX && dq.nDS > 0) { break; }
            int32_t idxQ = dq.nDS;
            dq.rows[idxQ] = chunkDsTileR[ci]; dq.globalI[idxQ] = static_cast<uint8_t>(tStart + chunkDsTileR[ci]);
            dq.M[idxQ] = static_cast<uint8_t>(M); dq.off[idxQ] = static_cast<uint16_t>(dq.totalDS);
            dq.ma[idxQ] = static_cast<uint8_t>(ma); dq.totalDS += ma; dq.nDS = idxQ + 1; ++ci;
        }
        if (((ci < nChunkDs) || (isLastChunk && dq.nDS > 0)) && dq.nDS > 0) {
            FlushDirectDS48(root, ubBase, &dq, Ni, N_pad, K, K_ub, &meta);
            dq.nDS = 0; dq.totalDS = 0U;
        }
    }
}

__aicore__ inline void TileFlushSlabOut(
    uint64_t ubBase, __gm__ int32_t* idxGmB, __gm__ float* distGmB, __gm__ int32_t* numGmB,
    int32_t tStart, int32_t T, uint32_t K, uint32_t K_ub, bool& outBusy)
{
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    StoreRowsUbToGm(idxGmB + static_cast<uint64_t>(tStart) * K,
                    UbPtr<void>(ubBase, OFF_OUT_IDX), static_cast<uint32_t>(T), K, K_ub);
    StoreRowsUbToGm(distGmB + static_cast<uint64_t>(tStart) * K,
                    UbPtr<void>(ubBase, OFF_OUT_DIST), static_cast<uint32_t>(T), K, K_ub);
    copy_ubuf_to_gm_align_b32(numGmB + tStart, UbPtr<void>(ubBase, OFF_OUT_NUM),
                              0, 1U, static_cast<uint32_t>(T * 4), 0U, 0U, 0U, 0U);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    outBusy = true;
}

} // namespace NsDirectTile
