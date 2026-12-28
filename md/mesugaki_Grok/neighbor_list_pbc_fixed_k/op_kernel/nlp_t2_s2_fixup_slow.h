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

static __aicore__ __attribute__((always_inline)) inline void Stage2FixupSlowEvalUb(
    FastBox& fb, const S2FixupParams& fp, int32_t q, float pinf,
    const int32_t refK[32], int32_t nRef, __ubuf__ float* sd, __ubuf__ int32_t* si)
{
    using namespace s2_ub;
    const __ubuf__ uint32_t* pLoc = UbU32(SORT_B);
    const __ubuf__ float* pCX = UbF32(CX);
    const __ubuf__ float* pCY = UbF32(CY);
    const __ubuf__ float* pCZ = UbF32(CZ);
    for (int32_t r = 0; r < nRef; ++r) {
        int32_t k = refK[r];
        int32_t lk = static_cast<int32_t>(pLoc[q * 32 + k] >> 2);
        float exD = 0.0f;
        if (ExactPairFastRaw(fb, fp.oxi, fp.oyi, fp.ozi, pCX[lk], pCY[lk], pCZ[lk], sd[k], exD)) {
            sd[k] = exD;
        } else {
            sd[k] = pinf;
            si[k] = -1;
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void Stage2FixupSlowEvalGm(
    FastBox& fb, GM_ADDR posGm, int64_t posBatchByte, const S2FixupParams& fp, float pinf,
    const int32_t refK[32], int32_t nRef, __ubuf__ float* sd, __ubuf__ int32_t* si)
{
    using namespace s2_ub;
    for (int32_t r0 = 0; r0 < nRef; r0 += 16) {
        int32_t rcN = nRef - r0;
        if (rcN > 16) rcN = 16;
        for (int32_t r = 0; r < rcN; ++r) {
            int32_t j = si[refK[r0 + r]];
            CopyGmToUbBytes(posGm, posBatchByte + static_cast<int64_t>(j) * 12LL,
                            TMP_POS + static_cast<uint32_t>(r) * 32u, 12u);
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        for (int32_t r = 0; r < rcN; ++r) {
            int32_t k = refK[r0 + r];
            const __ubuf__ float* tp = UbF32(TMP_POS + static_cast<uint32_t>(r) * 32u);
            float exD = 0.0f;
            if (ExactPairFastRaw(fb, fp.oxi, fp.oyi, fp.ozi, tp[0], tp[1], tp[2], sd[k], exD)) {
                sd[k] = exD;
            } else {
                sd[k] = pinf;
                si[k] = -1;
            }
        }
        SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);
    }
}

__attribute__((noinline)) __aicore__ inline void Stage2FastBatchFixupSlow(
    FastBox& fb, GM_ADDR posGm, int64_t posBatchByte, S2FixupParams& fp)
{
    using namespace s2_ub;
    int32_t q = fp.curQ;
    int32_t K = fp.K;
    float rc = fb.rc;
    float pinf = PosInfF();
    __ubuf__ float* sd = UbF32(T0) + q * 32;
    __ubuf__ int32_t* si = UbI32(T1) + q * 32;
    int32_t mS = 0;
    while (mS < 31 && si[mS] >= 0) ++mS;
    if (mS <= 0) {
        UbI32(fp.ringN)[q * 8] = 0;
        return;
    }
    uint32_t refBits = (fp.curFm | (fp.curTm << 1)) & ((1u << mS) - 1u);
    int32_t refK[32];
    int32_t nRef = 0;
    for (int32_t k = 0; k < mS; ++k) {
        if (((refBits >> k) & 1u) != 0u) {
            if (si[k] >= 0) refK[nRef++] = k;
        } else if (sd[k] >= rc) {
            sd[k] = pinf;
            si[k] = -1;
        }
    }
    if (fp.ubPosExact != 0) {
        Stage2FixupSlowEvalUb(fb, fp, q, pinf, refK, nRef, sd, si);
    } else {
        Stage2FixupSlowEvalGm(fb, posGm, posBatchByte, fp, pinf, refK, nRef, sd, si);
    }
    SortClusterInPlace(sd, si, 0, mS - 1);
    int32_t vCnt = 0;
    while (vCnt < mS && si[vCnt] >= 0) ++vCnt;
    int32_t tk = vCnt < K ? vCnt : K;
    UbI32(fp.ringN)[q * 8] = tk;
    if (fp.vecPackK != 0) {
        __ubuf__ int32_t* oI = UbI32(fp.ringI) + q * K;
        __ubuf__ float* oD = UbF32(fp.ringD) + q * K;
        int32_t lim = mS < K ? mS : K;
        for (int32_t k = 0; k < tk; ++k) { oI[k] = si[k]; oD[k] = sd[k]; }
        for (int32_t k = tk; k < lim; ++k) { oI[k] = -1; oD[k] = pinf; }
    }
}

static __aicore__ __attribute__((always_inline)) inline int32_t Stage2BigSlabRunRow(
    FastBox& fb, GM_ADDR posGm, int64_t posBatchByte, int32_t q, int32_t cPad, int32_t K,
    float oxi, float oyi, float ozi, float epsCut, float epsTie)
{
    using namespace s2_ub;
    uint32_t srcD2 = D2 + static_cast<uint32_t>(q * cPad) * 4u;
    uint32_t srcM = CMP_SURV + static_cast<uint32_t>(q) * 32u;
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(cPad));
    vreducev2(UbU32(S_D2), UbU32(srcD2), UbU32(srcM), 1, 1, 0, 8, 0);
    vreducev2(UbU32(S_IDX), UbU32(CID), UbU32(srcM), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    int32_t mS = static_cast<int32_t>(get_rsvd_cnt());
    if (mS <= 0) {
        FillEmptyRowFast(UbF32(OUT_D0), UbI32(OUT_I0), K);
        return 0;
    }
    uint8_t sReps = static_cast<uint8_t>((mS + 63) >> 6);
    vmaxs(UbF32(T0), UbF32(S_D2), 0.0f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsqrt(UbF32(T1), UbF32(T0), sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32(T0), UbF32(T1), -1.0f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    uint32_t sortedOff = HardwareSortPairs(T0, S_IDX, SORT_A, SORT_B, mS);
    UnpackSortedPairsAbs(sortedOff, T0, T1, M_EVEN, M_ODD, mS, sReps);
    Stage2DetectCutAndTieMasks(T0, T2, T3, mS, sReps, 1, fb.rc, epsCut, epsTie);
    int32_t vCnt = Stage2ScanAndFixCutTies(fb, posGm, posBatchByte, oxi, oyi, ozi, T0, T1, mS);
    int32_t runTake = vCnt < K ? vCnt : K;
    WriteRowFast(UbF32(OUT_D0), UbI32(OUT_I0), T0, T1, runTake, K, true);
    return runTake;
}

__attribute__((noinline)) __aicore__ inline void Stage2BigSlabHandler(
    FastBox& fb, GM_ADDR posGm, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int64_t posBatchByte, int64_t idxBatchByte, int64_t distBatchByte, int64_t numBatchByte,
    int32_t qb, int32_t cPad, int32_t K, uint32_t rowBytes,
    const __ubuf__ float* pQX, const __ubuf__ float* pQY, const __ubuf__ float* pQZ, const __ubuf__ int32_t* pQI,
    float qShiftX, float qShiftY, float epsCut, float epsTie)
{
    using namespace s2_ub;
    for (int32_t q = 0; q < qb; ++q) {
        int32_t origId = pQI[q];
        int32_t runTake = Stage2BigSlabRunRow(
            fb, posGm, posBatchByte, q, cPad, K,
            pQX[q] + qShiftX, pQY[q] + qShiftY, pQZ[q], epsCut, epsTie);
        UbI32(NUM_TMP)[0] = runTake;
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        int64_t gSlot = static_cast<int64_t>(origId) * K * 4LL;
        CopyUbToGmBytes(idxGm, idxBatchByte + gSlot, OUT_I0, rowBytes);
        CopyUbToGmBytes(distGm, distBatchByte + gSlot, OUT_D0, rowBytes);
        CopyUbToGmBytes(numGm, numBatchByte + static_cast<int64_t>(origId) * 4LL, NUM_TMP, 4u);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
    set_mask_norm();
    ResetMaskAll();
    set_cmpmask(UbU32(CMP_PTR));
    pipe_barrier(PIPE_V);
}

}  // namespace neighbor_v5
