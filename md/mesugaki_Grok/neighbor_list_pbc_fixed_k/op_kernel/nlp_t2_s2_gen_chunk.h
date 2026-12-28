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

static __aicore__ __attribute__((always_inline)) inline void Stage2GenEvalPreShifted(
    const FastBox& fb, float xi, float yi, float zi, uint8_t cReps)
{
    using namespace s2_ub;
    vadds(UbF32(FB_T0), UbF32(CX), -xi, cReps, 1, 1, 8, 8);
    vadds(UbF32(FB_T1), UbF32(CY), -yi, cReps, 1, 1, 8, 8);
    vadds(UbF32(FB_T2), UbF32(CZ), -zi, cReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(UbF32(FB_T0), UbF32(FB_T0), UbF32(FB_T0), cReps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32(FB_T1), UbF32(FB_T1), UbF32(FB_T1), cReps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32(FB_T2), UbF32(FB_T2), UbF32(FB_T2), cReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(FB_T0), UbF32(FB_T0), UbF32(FB_T1), cReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(FB_T0), UbF32(FB_T0), UbF32(FB_T2), cReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(UbU8(CMP0), UbF32(FB_T0), static_cast<float>(fb.rcGuard2), cReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void Stage2GenEvalNegDiff(
    float xi, float yi, float zi, uint8_t cReps)
{
    using namespace s2_ub;
    vmuls(UbF32(FB_T0), UbF32(CX), -1.0f, cReps, 1, 1, 8, 8);
    vmuls(UbF32(FB_T1), UbF32(CY), -1.0f, cReps, 1, 1, 8, 8);
    vmuls(UbF32(FB_T2), UbF32(CZ), -1.0f, cReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(UbF32(FB_T0), UbF32(FB_T0), xi, cReps, 1, 1, 8, 8);
    vadds(UbF32(FB_T1), UbF32(FB_T1), yi, cReps, 1, 1, 8, 8);
    vadds(UbF32(FB_T2), UbF32(FB_T2), zi, cReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline bool Stage2GenCheckBigK(int32_t mCand)
{
    using namespace s2_ub;
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(mCand));
    vreducev2(UbU32(FB_T9), UbU32(FB_T0), UbU32(CMP2), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    return (get_rsvd_cnt() > 0u);
}

static __aicore__ __attribute__((always_inline)) inline bool Stage2GenEvalOrtho(
    const FastBox& fb, float xi, float yi, float zi, int32_t mCand, uint8_t cReps)
{
    using namespace s2_ub;
    Stage2GenEvalNegDiff(xi, yi, zi, cReps);
    vmuls(UbF32(FB_T6), UbF32(FB_T0), static_cast<float>(fb.inv[0]), cReps, 1, 1, 8, 8);
    vmuls(UbF32(FB_T7), UbF32(FB_T1), static_cast<float>(fb.inv[4]), cReps, 1, 1, 8, 8);
    vmuls(UbF32(FB_T8), UbF32(FB_T2), static_cast<float>(fb.inv[8]), cReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f32r(UbF32(FB_T6), UbF32(FB_T6), cReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(FB_T7), UbF32(FB_T7), cReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(FB_T8), UbF32(FB_T8), cReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vaxpy(UbF32(FB_T0), UbF32(FB_T6), -fb.L[0], cReps, 1, 1, 8, 8);
    vaxpy(UbF32(FB_T1), UbF32(FB_T7), -fb.L[4], cReps, 1, 1, 8, 8);
    vaxpy(UbF32(FB_T2), UbF32(FB_T8), -fb.L[8], cReps, 1, 1, 8, 8);
    vabs(UbF32(FB_T9), UbF32(FB_T6), cReps, 1, 1, 8, 8);
    vabs(UbF32(FB_T10), UbF32(FB_T7), cReps, 1, 1, 8, 8);
    vabs(UbF32(FB_T11), UbF32(FB_T8), cReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(UbF32(FB_T0), UbF32(FB_T0), UbF32(FB_T0), cReps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32(FB_T1), UbF32(FB_T1), UbF32(FB_T1), cReps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32(FB_T2), UbF32(FB_T2), UbF32(FB_T2), cReps, 1, 1, 1, 8, 8, 8);
    vmax(UbF32(FB_T9), UbF32(FB_T9), UbF32(FB_T10), cReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(FB_T0), UbF32(FB_T0), UbF32(FB_T1), cReps, 1, 1, 1, 8, 8, 8);
    vmax(UbF32(FB_T9), UbF32(FB_T9), UbF32(FB_T11), cReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(FB_T0), UbF32(FB_T0), UbF32(FB_T2), cReps, 1, 1, 1, 8, 8, 8);
    vcmpvs_gt(UbU8(CMP2), UbF32(FB_T9), 1.5f, cReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(UbU8(CMP0), UbF32(FB_T0), static_cast<float>(fb.rcGuard2), cReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    return Stage2GenCheckBigK(mCand);
}

static __aicore__ __attribute__((always_inline)) inline void Stage2GenEvalTricShift(
    const FastBox& fb, float xi, float yi, float zi, uint8_t cReps)
{
    using namespace s2_ub;
    Stage2GenEvalNegDiff(xi, yi, zi, cReps);
    ComputeTricFracPipeV(fb, FB_T0, FB_T1, FB_T2, FB_T3, FB_T4, FB_T5, cReps);
    vconv_f322f32r(UbF32(FB_T6), UbF32(FB_T3), cReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(FB_T7), UbF32(FB_T4), cReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(FB_T8), UbF32(FB_T5), cReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (fb.anyNeedHalf) {
        vsub(UbF32(FB_T3), UbF32(FB_T3), UbF32(FB_T6), cReps, 1, 1, 1, 8, 8, 8);
        vsub(UbF32(FB_T4), UbF32(FB_T4), UbF32(FB_T7), cReps, 1, 1, 1, 8, 8, 8);
        vsub(UbF32(FB_T5), UbF32(FB_T5), UbF32(FB_T8), cReps, 1, 1, 1, 8, 8, 8);
    }
    if (fb.L[0] != 0.0f) vaxpy(UbF32(FB_T0), UbF32(FB_T6), -fb.L[0], cReps, 1, 1, 8, 8);
    if (fb.L[1] != 0.0f) vaxpy(UbF32(FB_T1), UbF32(FB_T6), -fb.L[1], cReps, 1, 1, 8, 8);
    if (fb.L[2] != 0.0f) vaxpy(UbF32(FB_T2), UbF32(FB_T6), -fb.L[2], cReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (fb.L[3] != 0.0f) vaxpy(UbF32(FB_T0), UbF32(FB_T7), -fb.L[3], cReps, 1, 1, 8, 8);
    if (fb.L[4] != 0.0f) vaxpy(UbF32(FB_T1), UbF32(FB_T7), -fb.L[4], cReps, 1, 1, 8, 8);
    if (fb.L[5] != 0.0f) vaxpy(UbF32(FB_T2), UbF32(FB_T7), -fb.L[5], cReps, 1, 1, 8, 8);
    if (fb.anyNeedHalf) {
        vabs(UbF32(FB_T3), UbF32(FB_T3), cReps, 1, 1, 8, 8);
        vabs(UbF32(FB_T4), UbF32(FB_T4), cReps, 1, 1, 8, 8);
        vabs(UbF32(FB_T5), UbF32(FB_T5), cReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    if (fb.L[6] != 0.0f) vaxpy(UbF32(FB_T0), UbF32(FB_T8), -fb.L[6], cReps, 1, 1, 8, 8);
    if (fb.L[7] != 0.0f) vaxpy(UbF32(FB_T1), UbF32(FB_T8), -fb.L[7], cReps, 1, 1, 8, 8);
    if (fb.L[8] != 0.0f) vaxpy(UbF32(FB_T2), UbF32(FB_T8), -fb.L[8], cReps, 1, 1, 8, 8);
    vabs(UbF32(FB_T9), UbF32(FB_T6), cReps, 1, 1, 8, 8);
    vabs(UbF32(FB_T10), UbF32(FB_T7), cReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline bool Stage2GenEvalTric(
    const FastBox& fb, float xi, float yi, float zi, int32_t mCand, uint8_t cReps, uint8_t maskU16Reps)
{
    using namespace s2_ub;
    Stage2GenEvalTricShift(fb, xi, yi, zi, cReps);
    vmul(UbF32(FB_T0), UbF32(FB_T0), UbF32(FB_T0), cReps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32(FB_T1), UbF32(FB_T1), UbF32(FB_T1), cReps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32(FB_T2), UbF32(FB_T2), UbF32(FB_T2), cReps, 1, 1, 1, 8, 8, 8);
    vmax(UbF32(FB_T9), UbF32(FB_T9), UbF32(FB_T10), cReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(FB_T0), UbF32(FB_T0), UbF32(FB_T1), cReps, 1, 1, 1, 8, 8, 8);
    vabs(UbF32(FB_T11), UbF32(FB_T8), cReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(FB_T0), UbF32(FB_T0), UbF32(FB_T2), cReps, 1, 1, 1, 8, 8, 8);
    vmax(UbF32(FB_T9), UbF32(FB_T9), UbF32(FB_T11), cReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(UbU8(CMP0), UbF32(FB_T0), static_cast<float>(fb.rcGuard2), cReps, 1, 1, 8, 8);
    vcmpvs_gt(UbU8(CMP2), UbF32(FB_T9), 1.5f, cReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (fb.anyNeedHalf) {
        uint32_t dfBuf[3] = {FB_T3, FB_T4, FB_T5};
        for (int32_t ax = 0; ax < 3; ++ax) {
            if (fb.needHalf[ax]) {
                vcmpvs_gt(UbU8(CMP1), UbF32(dfBuf[ax]), 0.499f, cReps, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vor(UbU16(CMP0), UbU16(CMP0), UbU16(CMP1), maskU16Reps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
        }
    }
    return Stage2GenCheckBigK(mCand);
}

static __aicore__ __attribute__((always_inline)) inline int32_t Stage2GenFilterAndCompact(
    int32_t origId, int32_t mCand, uint8_t cReps, uint8_t maskU16Reps, bool copyPreK)
{
    using namespace s2_ub;
    vconv_s322f32(UbF32(FB_T4), UbI32(CID), cReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(UbF32(FB_T5), UbF32(FB_T4), -static_cast<float>(origId), cReps, 1, 1, 8, 8);
    vcmpvs_ge(UbU8(CMP1), UbF32(FB_T4), 0.0f, cReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16(CMP0), UbU16(CMP0), UbU16(CMP1), maskU16Reps, 1, 1, 1, 8, 8, 8);
    vabs(UbF32(FB_T5), UbF32(FB_T5), cReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_gt(UbU8(CMP1), UbF32(FB_T5), 0.5f, cReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16(CMP0), UbU16(CMP0), UbU16(CMP1), maskU16Reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(mCand));
    vreducev2(UbU32(S_D2), UbU32(FB_T0), UbU32(CMP0), 1, 1, 0, 8, 0);
    vreducev2(UbU32(S_IDX), UbU32(CID), UbU32(CMP0), 1, 1, 0, 8, 0);
    if (copyPreK) {
        vreducev2(UbU32(FB_S_XJ), UbU32(CX), UbU32(CMP0), 1, 1, 0, 8, 0);
        vreducev2(UbU32(FB_S_YJ), UbU32(CY), UbU32(CMP0), 1, 1, 0, 8, 0);
        vreducev2(UbU32(FB_S_ZJ), UbU32(CZ), UbU32(CMP0), 1, 1, 0, 8, 0);
        vreducev2(UbU32(FB_S_K0), UbU32(FB_T6), UbU32(CMP0), 1, 1, 0, 8, 0);
        vreducev2(UbU32(FB_S_K1), UbU32(FB_T7), UbU32(CMP0), 1, 1, 0, 8, 0);
        vreducev2(UbU32(FB_S_K2), UbU32(FB_T8), UbU32(CMP0), 1, 1, 0, 8, 0);
    }
    set_mask_norm();
    ResetMaskAll();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    return static_cast<int32_t>(get_rsvd_cnt());
}

static __aicore__ __attribute__((always_inline)) inline int32_t Stage2GenRefine48(
    FastBox& fb, float xi, float yi, float zi, int32_t mSurv, int32_t K,
    bool anyBigK, bool padNow, __ubuf__ float* dstD, __ubuf__ int32_t* dstI)
{
    using namespace s2_ub;
    uint8_t sReps = static_cast<uint8_t>((mSurv + 63) >> 6);
    vector_dup(UbF32(FB_F_XI), xi, sReps, 1, 1, 8, 8);
    vector_dup(UbF32(FB_F_YI), yi, sReps, 1, 1, 8, 8);
    vector_dup(UbF32(FB_F_ZI), zi, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    FlatRefineBufs frb = {
        FB_F_XI, FB_F_YI, FB_F_ZI, FB_S_XJ, FB_S_YJ, FB_S_ZJ,
        FB_S_K0, FB_S_K1, FB_S_K2, S_IDX, S_D2, FB_S_K0,
        FB_T0, FB_T1, FB_T2, FB_T3, FB_T4, FB_T5, FB_T6, FB_T7, FB_T8, FB_T9, FB_T10, FB_T11,
        SORT_A, SORT_B, CMP0, CMP1
    };
    RefineFlat48BitPipeV(fb, frb, mSurv, anyBigK);
    vcmpvs_gt(UbU8(CMP0), UbF32(S_D2), -3.4e38f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(mSurv));
    vreducev2(UbU32(FB_T6), UbU32(S_D2), UbU32(CMP0), 1, 1, 0, 8, 0);
    vreducev2(UbU32(FB_T7), UbU32(FB_S_K0), UbU32(CMP0), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    int32_t vCnt = static_cast<int32_t>(get_rsvd_cnt());
    if (vCnt <= 0) {
        if (padNow) FillEmptyRowFast(dstD, dstI, K);
        return 0;
    }
    uint32_t sortedOff = HardwareSortPairs(FB_T6, FB_T7, SORT_A, SORT_B, vCnt);
    RefineLayout rl = {
        S_D2, S_IDX, FB_S_XJ, FB_S_YJ, FB_S_ZJ, FB_S_K0, FB_S_K1, FB_S_K2,
        FB_T0, FB_T1, FB_T2, FB_T3, FB_T4, FB_T5, FB_T6, FB_T7, FB_T8, FB_T9, FB_T10, FB_T11,
        SORT_A, SORT_B, M_EVEN, M_ODD, CMP0, CMP1
    };
    return UnpackExactD32TopK(rl, sortedOff, vCnt, K, dstD, dstI, padNow);
}

static __aicore__ __attribute__((always_inline)) inline int32_t Stage2GenSortFp32(
    FastBox& fb, GM_ADDR posGm, int64_t posBatchByte,
    float oxi, float oyi, float ozi, int32_t mSurv, int32_t K,
    bool padNow, __ubuf__ float* dstD, __ubuf__ int32_t* dstI)
{
    using namespace s2_ub;
    uint8_t sReps = static_cast<uint8_t>((mSurv + 63) >> 6);
    int32_t sPad = (mSurv + 63) & ~63;
    uint8_t sMaskReps = static_cast<uint8_t>(((sPad >> 6) * 4 + 127) >> 7);
    if (sMaskReps == 0) sMaskReps = 1;
    vmaxs(UbF32(FB_T0), UbF32(S_D2), 0.0f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsqrt(UbF32(FB_T1), UbF32(FB_T0), sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32(FB_T0), UbF32(FB_T1), -1.0f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    uint32_t sortedOff = HardwareSortPairs(FB_T0, S_IDX, SORT_A, SORT_B, mSurv);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(mSurv * 2));
    vreducev2(UbU32(FB_T0), UbU32(sortedOff), UbU32(M_EVEN), 1, 1, 0, 8, 0);
    vreducev2(UbU32(FB_T1), UbU32(sortedOff), UbU32(M_ODD), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vmuls(UbF32(FB_T0), UbF32(FB_T0), -1.0f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmaxs(UbF32(FB_T0), UbF32(FB_T0), 0.0f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    float rc = fb.rc;
    float epsCut = rc * 5e-5f + fb.maxL * 1e-6f + 1e-5f;
    float epsTie = fb.isOrtho ? (rc * 4e-7f + fb.maxL * 1e-8f + 5e-7f)
                              : (rc * 2e-6f + fb.maxL * 5e-7f + 2e-6f);
    Stage2DetectCutAndTieMasks(FB_T0, FB_T2, FB_T3, mSurv, sReps, sMaskReps, rc, epsCut, epsTie);
    int32_t vCnt = Stage2ScanAndFixCutTies(fb, posGm, posBatchByte, oxi, oyi, ozi, FB_T0, FB_T1, mSurv);
    int32_t chunkTake = vCnt < K ? vCnt : K;
    WriteRowFast(dstD, dstI, FB_T0, FB_T1, chunkTake, K, padNow);
    return chunkTake;
}

static __aicore__ __attribute__((always_inline)) inline void Stage2GenDispatchEval(
    const FastBox& fb, float xi, float yi, float zi, int32_t mCand,
    uint8_t cReps, uint8_t maskU16Reps, bool preShifted, bool& anyBigK, bool& hasPreK)
{
    anyBigK = false;
    hasPreK = false;
    if (preShifted) {
        Stage2GenEvalPreShifted(fb, xi, yi, zi, cReps);
    } else if (fb.isOrtho) {
        hasPreK = true;
        anyBigK = Stage2GenEvalOrtho(fb, xi, yi, zi, mCand, cReps);
    } else {
        hasPreK = true;
        anyBigK = Stage2GenEvalTric(fb, xi, yi, zi, mCand, cReps, maskU16Reps);
    }
}

__attribute__((noinline)) __aicore__ inline void Stage2ProcessGeneralChunk(
    FastBox& fb, GM_ADDR posGm, int64_t posBatchByte,
    int32_t origId, float xi, float yi, float zi,
    float qShiftX, float qShiftY, float qShiftZ,
    int32_t mCand, bool preShifted, int32_t K, bool singleChunkPad,
    __ubuf__ float* runDist, __ubuf__ int32_t* runIdx, int32_t& runTake)
{
    using namespace s2_ub;
    if (mCand <= 0) {
        if (singleChunkPad) FillEmptyRowFast(runDist, runIdx, K);
        return;
    }
    int32_t cPad = (mCand + 63) & ~63;
    uint8_t cReps = static_cast<uint8_t>(cPad >> 6);
    uint8_t maskU16Reps = static_cast<uint8_t>(((cPad >> 6) * 4 + 127) >> 7);
    if (maskU16Reps == 0) maskU16Reps = 1;
    set_mask_norm();
    ResetMaskAll();
    bool anyBigK = false, hasPreK = false;
    Stage2GenDispatchEval(fb, xi, yi, zi, mCand, cReps, maskU16Reps, preShifted, anyBigK, hasPreK);
    bool use48Refine = (!preShifted) && (!fb.isOrtho || anyBigK);
    int32_t mSurv = Stage2GenFilterAndCompact(origId, mCand, cReps, maskU16Reps, use48Refine && hasPreK);
    if (mSurv <= 0) {
        if (singleChunkPad) FillEmptyRowFast(runDist, runIdx, K);
        return;
    }
    __ubuf__ float* dstD = (runTake == 0) ? runDist : UbF32(FB_CHK_D);
    __ubuf__ int32_t* dstI = (runTake == 0) ? runIdx : UbI32(FB_CHK_I);
    bool padNow = (runTake == 0) && singleChunkPad;
    int32_t chunkTake = use48Refine
        ? Stage2GenRefine48(fb, xi, yi, zi, mSurv, K, anyBigK, padNow, dstD, dstI)
        : Stage2GenSortFp32(fb, posGm, posBatchByte, xi + qShiftX, yi + qShiftY, zi + qShiftZ,
                            mSurv, K, padNow, dstD, dstI);
    if (runTake == 0) {
        runTake = chunkTake;
    } else {
        MergeTopKScalar(runDist, runIdx, runTake, UbF32(FB_CHK_D), UbI32(FB_CHK_I), chunkTake,
                        K, UbF32(FB_MRG_D), UbI32(FB_MRG_I));
    }
    set_mask_norm();
    ResetMaskAll();
}

}  // namespace neighbor_v5
