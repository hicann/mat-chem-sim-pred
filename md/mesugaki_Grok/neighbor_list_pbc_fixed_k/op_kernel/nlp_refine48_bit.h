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

static __aicore__ __attribute__((always_inline)) inline void RefineBitApplyShifts(
    const FastBox& fb, const FlatRefineBufs& b, uint32_t p0, uint32_t p1, uint32_t p2,
    uint8_t sReps, bool anyBigK)
{
    uint32_t dvh[3] = {b.t0, b.t1, b.t2};
    uint32_t dve[3] = {b.t3, b.t4, b.t5};
    uint32_t kArr[3] = {b.fK0, b.fK1, b.fK2};
    if (!anyBigK) {
        Refine48WorkRegs wr = {{b.t0, b.t1, b.t2}, {b.t3, b.t4, b.t5}, {b.fK0, b.fK1, b.fK2},
                               {b.t6, b.t7, b.t8}, {b.t9, b.t10, b.t11}, {p0, p1, p2}};
        Refine48ApplyShifts(fb, wr, sReps);
        return;
    }
    for (int32_t r = 0; r < 3; ++r) {
        for (int32_t ax = 0; ax < 3; ++ax) {
            float Lv = fb.L[r * 3 + ax];
            if (Lv != 0.0f) {
                VecMulScalarW(b.t6, b.t7, kArr[r], -Lv, 0.0f, b.t8, b.t9, b.t10, b.t11, sReps);
                VecAddW(dvh[ax], dve[ax], dvh[ax], dve[ax], b.t6, b.t7, b.t8, b.t9, b.t10, b.t11, sReps);
            }
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void RefineBitCheckHalf(
    const FastBox& fb, const FlatRefineBufs& b, uint8_t sReps, uint8_t sMaskU16Reps)
{
    vector_dup(UbU32(b.cmp1), 0u, 1, 1, 1, 8, 8);
    if (!fb.anyNeedHalf) {
        pipe_barrier(PIPE_V);
        return;
    }
    if (fb.isOrtho) {
        vmuls(UbF32(b.t6), UbF32(b.t0), static_cast<float>(fb.inv[0]), sReps, 1, 1, 8, 8);
        vmuls(UbF32(b.t7), UbF32(b.t1), static_cast<float>(fb.inv[4]), sReps, 1, 1, 8, 8);
        vmuls(UbF32(b.t8), UbF32(b.t2), static_cast<float>(fb.inv[8]), sReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        ComputeTricFracPipeV(fb, b.t0, b.t1, b.t2, b.t6, b.t7, b.t8, sReps);
    }
    vabs(UbF32(b.t6), UbF32(b.t6), sReps, 1, 1, 8, 8);
    vabs(UbF32(b.t7), UbF32(b.t7), sReps, 1, 1, 8, 8);
    vabs(UbF32(b.t8), UbF32(b.t8), sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    uint32_t axBuf[3] = {b.t6, b.t7, b.t8};
    for (int32_t ax = 0; ax < 3; ++ax) {
        if (!fb.needHalf[ax]) continue;
        vcmpvs_gt(UbU8(b.cmp0), UbF32(axBuf[ax]), 0.499f, sReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vor(UbU16(b.cmp1), UbU16(b.cmp1), UbU16(b.cmp0), sMaskU16Reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

static __aicore__ __attribute__((always_inline)) inline void RefineBitEvalRoot(
    const FastBox& fb, const FlatRefineBufs& b, uint32_t p0, uint32_t p1, uint32_t p2,
    uint32_t e0, uint8_t sReps, float& edgeRealEps)
{
    VecSqrW3Parallel(b.t6, b.t7, b.t8, b.t9, b.t10, b.t11,
                     b.t0, b.t3, b.t1, b.t4, b.t2, b.t5,
                     p0, p1, p2, e0, b.fNegD, b.fOutI, sReps);
    VecAddW(b.t0, b.t1, b.t6, b.t7, b.t8, b.t9, p0, p1, p2, b.t2, sReps);
    VecAddW(b.t0, b.t1, b.t0, b.t1, b.t10, b.t11, p0, p1, p2, b.t2, sReps);
    Wide rc2W = MulW(W(fb.rc), W(fb.rc));
    edgeRealEps = rc2W.h * 1e-10f + 1e-12f;
    vector_dup(UbF32(b.t4), -rc2W.h, sReps, 1, 1, 8, 8);
    vector_dup(UbF32(b.t5), -rc2W.l, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    VecAddW(b.t2, b.t3, b.t0, b.t1, b.t4, b.t5, p0, p1, p2, b.t6, sReps);
    vmaxs(UbF32(b.t6), UbF32(b.t0), 0.0f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsqrt(UbF32(b.t7), UbF32(b.t6), sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    VecSqrW(b.t8, b.t9, b.t7, 0xFFFFFFFFu, p0, p1, p2, b.t10, sReps);
    vsub(UbF32(b.t8), UbF32(b.t0), UbF32(b.t8), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(b.t9), UbF32(b.t1), UbF32(b.t9), sReps, 1, 1, 1, 8, 8, 8);
    vmaxs(UbF32(b.t10), UbF32(b.t7), 1e-30f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(b.t8), UbF32(b.t8), UbF32(b.t9), sReps, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32(b.t10), UbF32(b.t10), 2.0f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(UbF32(b.t9), UbF32(b.t8), UbF32(b.t10), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(b.t4), UbF32(b.t7), UbF32(b.t9), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(b.t10), UbF32(b.t4), UbF32(b.t7), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(b.t5), UbF32(b.t9), UbF32(b.t10), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RefineBitFlagAndSelect(
    const FlatRefineBufs& b, uint8_t sReps, uint8_t sMaskU16Reps, float edgeRealEps)
{
    vabs(UbF32(b.t6), UbF32(b.t2), sReps, 1, 1, 8, 8);
    vabs(UbF32(b.t7), UbF32(b.t5), sReps, 1, 1, 8, 8);
    vand(UbU16(b.t8), UbU16(b.t4), UbU16(UB_EXP_MASK), sReps, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vmuls(UbF32(b.t8), UbF32(b.t8), 5.960345e-8f, sReps, 1, 1, 8, 8);
    vcmpvs_lt(UbU8(b.cmp0), UbF32(b.t6), edgeRealEps, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vor(UbU16(b.cmp1), UbU16(b.cmp1), UbU16(b.cmp0), sMaskU16Reps, 1, 1, 1, 8, 8, 8);
    vcmpv_gt(UbU8(b.cmp0), UbF32(b.t7), UbF32(b.t8), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vor(UbU16(b.cmp1), UbU16(b.cmp1), UbU16(b.cmp0), sMaskU16Reps, 1, 1, 1, 8, 8, 8);
    vcmpvs_le(UbU8(b.cmp0), UbF32(b.t0), 0.0f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vor(UbU16(b.cmp1), UbU16(b.cmp1), UbU16(b.cmp0), sMaskU16Reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmaxs(UbF32(b.fNegD), UbF32(b.t4), 0.0f, sReps, 1, 1, 8, 8);
    vcmpvs_lt(UbU8(b.cmp0), UbF32(b.t2), 0.0f, sReps, 1, 1, 8, 8);
    vcmpvs_eq(UbU8(b.t10), UbF32(b.t2), 0.0f, sReps, 1, 1, 8, 8);
    vcmpvs_lt(UbU8(b.t11), UbF32(b.t3), 0.0f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32(b.fNegD), UbF32(b.fNegD), -1.0f, sReps, 1, 1, 8, 8);
    vand(UbU16(b.t10), UbU16(b.t10), UbU16(b.t11), sMaskU16Reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vor(UbU16(b.cmp0), UbU16(b.cmp0), UbU16(b.t10), sMaskU16Reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vector_dup(UbF32(b.t6), NegInfF(), 1, 1, 1, 8, 8);
    vector_dup(UbI32(b.t7), -1, 1, 1, 1, 8, 8);
    vector_dup(UbU32(b.t8), b.cmp0, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_cmpmask(UbU32(b.t8));
    pipe_barrier(PIPE_V);
    vsel(UbF32(b.fNegD), UbF32(b.fNegD), UbF32(b.t6), sReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
    vsel(UbF32(b.fOutI), UbF32(b.fIdx), UbF32(b.t7), sReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RefineBitScalarFixup(
    FastBox& fb, const FlatRefineBufs& b, int32_t M)
{
    const __ubuf__ uint32_t* pFlag = UbU32(b.cmp1);
    const __ubuf__ float* pXi = UbF32(b.fXi);
    const __ubuf__ float* pYi = UbF32(b.fYi);
    const __ubuf__ float* pZi = UbF32(b.fZi);
    const __ubuf__ float* pXj = UbF32(b.fXj);
    const __ubuf__ float* pYj = UbF32(b.fYj);
    const __ubuf__ float* pZj = UbF32(b.fZj);
    const __ubuf__ float* pSeed = UbF32(b.t4);
    const __ubuf__ int32_t* pInIdx = UbI32(b.fIdx);
    __ubuf__ float* pOutNegD = UbF32(b.fNegD);
    __ubuf__ int32_t* pOutI = UbI32(b.fOutI);
    int32_t words = (M + 31) >> 5;
    for (int32_t w = 0; w < words; ++w) {
        uint32_t mask = pFlag[w];
        while (mask != 0u) {
            int32_t bit = __builtin_ctz(mask);
            mask &= (mask - 1u);
            int32_t m = (w << 5) + bit;
            if (m >= M) break;
            float exD = 0.0f;
            bool ok = ExactPairFastRaw(fb, pXi[m], pYi[m], pZi[m], pXj[m], pYj[m], pZj[m], pSeed[m], exD);
            pOutNegD[m] = ok ? -exD : NegInfF();
            pOutI[m] = ok ? pInIdx[m] : -1;
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

__attribute__((noinline)) __aicore__ inline void RefineFlat48BitPipeV(
    FastBox& fb, const FlatRefineBufs& b, int32_t M, bool anyBigK)
{
    if (M <= 0) return;
    set_mask_norm();
    ResetMaskAll();
    uint8_t sReps = static_cast<uint8_t>((M + 63) >> 6);
    int32_t sPad = (M + 63) & ~63;
    uint8_t sMaskU16Reps = static_cast<uint8_t>(((sPad >> 6) * 4 + 127) >> 7);
    if (sMaskU16Reps == 0) sMaskU16Reps = 1;
    uint32_t dH[3] = {b.t0, b.t1, b.t2}, dE[3] = {b.t3, b.t4, b.t5};
    uint32_t aV[3] = {b.fXi, b.fYi, b.fZi}, bV[3] = {b.fXj, b.fYj, b.fZj};
    uint32_t pTmp[3] = {b.t6, b.t7, b.t8}, bTmp[3] = {b.t9, b.t10, b.t11};
    Refine48TwoSub3(dH, dE, aV, bV, pTmp, bTmp, sReps);
    uint32_t halfSortBytes = (b.sortB - b.sortA) >> 1;
    uint32_t p0 = b.sortA, p1 = b.sortA + halfSortBytes, p2 = b.sortB, e0 = b.sortB + halfSortBytes;
    RefineBitApplyShifts(fb, b, p0, p1, p2, sReps, anyBigK);
    RefineBitCheckHalf(fb, b, sReps, sMaskU16Reps);
    float edgeRealEps = 0.0f;
    RefineBitEvalRoot(fb, b, p0, p1, p2, e0, sReps, edgeRealEps);
    RefineBitFlagAndSelect(b, sReps, sMaskU16Reps, edgeRealEps);
    if (Refine48CountFlagged(b.t9, b.fNegD, b.cmp1, M) > 0u) {
        RefineBitScalarFixup(fb, b, M);
    }
}

}  // namespace neighbor_v5
