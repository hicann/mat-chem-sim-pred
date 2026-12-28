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

static __aicore__ __attribute__((always_inline)) inline void RefinePairs48Sqr3(
    const uint32_t hBuf[3], const uint32_t lBuf[3], const uint32_t p[3],
    const uint32_t e[3], const uint32_t s[3], const uint32_t q[3],
    uint32_t nzMag, uint8_t sReps)
{
    for (int32_t k = 0; k < 3; ++k) vmuls(UbF32(s[k]), UbF32(hBuf[k]), 4097.0f, sReps, 1, 1, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vmul(UbF32(p[k]), UbF32(hBuf[k]), UbF32(hBuf[k]), sReps, 1, 1, 1, 8, 8, 8);
    vabs(UbF32(nzMag), UbF32(hBuf[0]), sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(q[k]), UbF32(s[k]), UbF32(hBuf[k]), sReps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vmul(UbF32(lBuf[k]), UbF32(hBuf[k]), UbF32(lBuf[k]), sReps, 1, 1, 1, 8, 8, 8);
    vabs(UbF32(e[0]), UbF32(hBuf[1]), sReps, 1, 1, 8, 8);
    vabs(UbF32(e[1]), UbF32(hBuf[2]), sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(s[k]), UbF32(s[k]), UbF32(q[k]), sReps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(lBuf[k]), UbF32(lBuf[k]), UbF32(lBuf[k]), sReps, 1, 1, 1, 8, 8, 8);
    vmax(UbF32(nzMag), UbF32(nzMag), UbF32(e[0]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(q[k]), UbF32(hBuf[k]), UbF32(s[k]), sReps, 1, 1, 1, 8, 8, 8);
    vmax(UbF32(nzMag), UbF32(nzMag), UbF32(e[1]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vmul(UbF32(e[k]), UbF32(s[k]), UbF32(s[k]), sReps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vmul(UbF32(hBuf[k]), UbF32(s[k]), UbF32(q[k]), sReps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vmul(UbF32(q[k]), UbF32(q[k]), UbF32(q[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(e[k]), UbF32(e[k]), UbF32(p[k]), sReps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(hBuf[k]), UbF32(hBuf[k]), UbF32(hBuf[k]), sReps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(q[k]), UbF32(q[k]), UbF32(lBuf[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(e[k]), UbF32(e[k]), UbF32(hBuf[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(e[k]), UbF32(e[k]), UbF32(q[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RefinePairs48SumSq(
    const uint32_t hBuf[3], const uint32_t lBuf[3], const uint32_t p[3],
    const uint32_t e[3], const uint32_t s[3], const uint32_t q[3], uint8_t sReps)
{
    uint32_t sqH = hBuf[0], qRoot = hBuf[2], qSafe = lBuf[0], q2H = lBuf[2];
    vadd(UbF32(q[0]), UbF32(p[0]), UbF32(p[1]), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(q[1]), UbF32(e[0]), UbF32(e[1]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(s[0]), UbF32(q[0]), UbF32(p[0]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(s[1]), UbF32(q[0]), UbF32(s[0]), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(s[2]), UbF32(p[1]), UbF32(s[0]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(p[0]), UbF32(p[0]), UbF32(s[1]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(p[0]), UbF32(p[0]), UbF32(s[2]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(sqH), UbF32(q[0]), UbF32(p[2]), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(q[1]), UbF32(q[1]), UbF32(p[0]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(s[0]), UbF32(sqH), UbF32(q[0]), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(q[1]), UbF32(q[1]), UbF32(e[2]), sReps, 1, 1, 1, 8, 8, 8);
    vmaxs(UbF32(qSafe), UbF32(sqH), 0.0f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(s[1]), UbF32(sqH), UbF32(s[0]), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(s[2]), UbF32(p[2]), UbF32(s[0]), sReps, 1, 1, 1, 8, 8, 8);
    vsqrt(UbF32(qRoot), UbF32(qSafe), sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(q[0]), UbF32(q[0]), UbF32(s[1]), sReps, 1, 1, 1, 8, 8, 8);
    vmaxs(UbF32(qSafe), UbF32(qRoot), 1e-18f, sReps, 1, 1, 8, 8);
    vmuls(UbF32(p[0]), UbF32(qRoot), 4097.0f, sReps, 1, 1, 8, 8);
    vmul(UbF32(q2H), UbF32(qRoot), UbF32(qRoot), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RefinePairs48EdgeFlags(
    const uint32_t hBuf[3], const uint32_t p[3], const uint32_t e[3], const uint32_t s[3],
    uint32_t nzMag, float edgeRealEps, uint8_t sReps, uint8_t sMaskU16Reps, bool hugeW)
{
    using namespace med128_ub;
    uint32_t sqH = hBuf[0];
    vadd(UbF32(s[0]), UbF32(s[0]), UbF32(s[1]), sReps, 1, 1, 1, 8, 8, 8);
    if (!hugeW) {
        vcmpvs_lt(UbU8(p[0]), UbF32(e[1]), edgeRealEps, sReps, 1, 1, 8, 8);
        vcmpvs_lt(UbU8(p[1]), UbF32(sqH), 1e-30f, sReps, 1, 1, 8, 8);
        vcmpvs_gt(UbU8(p[2]), UbF32(nzMag), 0.0f, sReps, 1, 1, 8, 8);
    }
    vector_dup(UbU32(e[2]), CMP2, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vadd(UbF32(s[0]), UbF32(s[0]), UbF32(s[2]), sReps, 1, 1, 1, 8, 8, 8);
    if (!hugeW) {
        vand(UbU16(p[1]), UbU16(p[1]), UbU16(p[2]), sMaskU16Reps, 1, 1, 1, 8, 8, 8);
        vor(UbU16(CMP_SCR), UbU16(CMP_SCR), UbU16(p[0]), sMaskU16Reps, 1, 1, 1, 8, 8, 8);
    }
    set_cmpmask(UbU32(e[2]));
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RefinePairs48RecAndEdge(
    const FastBox& fb, const uint32_t hBuf[3], const uint32_t lBuf[3], const uint32_t p[3],
    const uint32_t e[3], const uint32_t s[3], const uint32_t q[3],
    uint32_t nzMag, uint8_t sReps, uint8_t sMaskU16Reps, bool hugeW)
{
    using namespace med128_ub;
    Wide rc2W = MulW(W(fb.rc), W(fb.rc));
    float edgeRealEps = rc2W.h * 1e-10f + 1e-12f;
    uint32_t sqH = hBuf[0], sqL = hBuf[1], qRoot = hBuf[2];
    uint32_t qSafe = lBuf[0], invQ = lBuf[1], q2H = lBuf[2];
    vadd(UbF32(q[0]), UbF32(q[0]), UbF32(s[2]), sReps, 1, 1, 1, 8, 8, 8);
    vrec(UbF32(invQ), UbF32(qSafe), sReps, 1, 1, 8, 8);
    vsub(UbF32(p[1]), UbF32(p[0]), UbF32(qRoot), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(e[0]), UbF32(sqH), UbF32(q2H), sReps, 1, 1, 1, 8, 8, 8);
    vadds(UbF32(e[1]), UbF32(sqH), -rc2W.h, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(sqL), UbF32(q[1]), UbF32(q[0]), sReps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32(p[2]), UbF32(qSafe), UbF32(invQ), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(p[0]), UbF32(p[0]), UbF32(p[1]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(UbF32(e[2]), UbF32(sqL), -rc2W.l, sReps, 1, 1, 8, 8);
    vadds(UbF32(p[2]), UbF32(p[2]), -2.0f, sReps, 1, 1, 8, 8);
    vsub(UbF32(p[1]), UbF32(qRoot), UbF32(p[0]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(q[0]), UbF32(e[1]), UbF32(e[2]), sReps, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32(p[2]), UbF32(p[2]), -0.5f, sReps, 1, 1, 8, 8);
    vmul(UbF32(s[0]), UbF32(p[0]), UbF32(p[0]), sReps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32(s[1]), UbF32(p[0]), UbF32(p[1]), sReps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32(s[2]), UbF32(p[1]), UbF32(p[1]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(UbF32(invQ), UbF32(invQ), UbF32(p[2]), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(s[0]), UbF32(s[0]), UbF32(q2H), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(s[1]), UbF32(s[1]), UbF32(s[1]), sReps, 1, 1, 1, 8, 8, 8);
    vabs(UbF32(e[1]), UbF32(q[0]), sReps, 1, 1, 8, 8);
    vcmpvs_lt(UbU8(CMP2), UbF32(q[0]), 0.0f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    RefinePairs48EdgeFlags(hBuf, p, e, s, nzMag, edgeRealEps, sReps, sMaskU16Reps, hugeW);
}

static __aicore__ __attribute__((always_inline)) inline void RefinePairs48NewtonAndFlag(
    const uint32_t hBuf[3], const uint32_t lBuf[3], const uint32_t p[3],
    const uint32_t e[3], const uint32_t s[3], const uint32_t q[3],
    uint8_t sReps, uint8_t sMaskU16Reps, bool hugeW)
{
    using namespace med128_ub;
    uint32_t sqL = hBuf[1], qRoot = hBuf[2], invQ = lBuf[1], q2H = lBuf[2];
    vsub(UbF32(q2H), UbF32(sqL), UbF32(s[0]), sReps, 1, 1, 1, 8, 8, 8);
    if (!hugeW) vor(UbU16(CMP_SCR), UbU16(CMP_SCR), UbU16(p[1]), sMaskU16Reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(e[0]), UbF32(e[0]), UbF32(q2H), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(UbF32(s[0]), UbF32(e[0]), UbF32(invQ), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(s[1]), UbF32(qRoot), UbF32(s[0]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(s[2]), UbF32(s[1]), UbF32(qRoot), sReps, 1, 1, 1, 8, 8, 8);
    vand(UbU16(p[0]), UbU16(s[1]), UbU16(UB_EXP_MASK), sReps, 1, 1, 1, 8, 8, 0);
    vmaxs(UbF32(RF_OUTD), UbF32(s[1]), 0.0f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(e[0]), UbF32(s[0]), UbF32(s[2]), sReps, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32(p[1]), UbF32(p[0]), 5.960345e-8f, sReps, 1, 1, 8, 8);
    vsel(UbF32(RF_OUTD), UbF32(RF_OUTD), UbF32(POSINF), sReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
    pipe_barrier(PIPE_V);
    if (hugeW) {
        vector_dup(UbU32(CMP_SCR), 0xFFFFFFFFu, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        return;
    }
    vabs(UbF32(e[1]), UbF32(e[0]), sReps, 1, 1, 8, 8);
    vcmpv_eq(UbU8(q[0]), UbF32(s[1]), UbF32(p[0]), sReps, 1, 1, 1, 8, 8, 8);
    vcmpvs_lt(UbU8(q[1]), UbF32(e[0]), 0.0f, sReps, 1, 1, 8, 8);
    vmuls(UbF32(p[2]), UbF32(p[1]), 0.5f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16(q[0]), UbU16(q[0]), UbU16(q[1]), sMaskU16Reps, 1, 1, 1, 8, 8, 8);
    vector_dup(UbU32(e[2]), q[0], 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_cmpmask(UbU32(e[2]));
    pipe_barrier(PIPE_V);
    vsel(UbF32(p[1]), UbF32(p[2]), UbF32(p[1]), sReps, 1, 1, 1, 8, 8, 8, VSEL_MODE_TENSOR);
    pipe_barrier(PIPE_V);
    vcmpv_gt(UbU8(q[0]), UbF32(e[1]), UbF32(p[1]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vor(UbU16(CMP_SCR), UbU16(CMP_SCR), UbU16(q[0]), sMaskU16Reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <bool TricNoPreWrap>
__aicore__ __attribute__((always_inline)) inline void RefinePairs48UltraImpl(
    FastBox& fb, int32_t M, bool hadPreWrap48, float halfBand48, bool hugeWrap)
{
    using namespace med128_ub;
    if (M <= 0) return;
    const bool isO = TricNoPreWrap ? false : fb.isOrtho;
    const bool hadP = TricNoPreWrap ? false : hadPreWrap48;
    const bool hugeW = TricNoPreWrap ? false : hugeWrap;
    set_mask_norm();
    ResetMaskAll();
    int32_t sPad = (M + 63) & ~63;
    uint8_t sReps = static_cast<uint8_t>(sPad >> 6);
    uint8_t sMaskU16Reps = 1;
    RefinePairs48PrepIndices(M, sPad, sReps);
    uint32_t hBuf[3];
    uint32_t lBuf[3] = {RF_DXL, RF_DYL, RF_DZL};
    uint32_t nBuf[3] = {RF_A0, RF_A1, RF_A2};
    uint32_t tBuf[3] = {RF_A3, RF_A4, RF_A5};
    uint32_t vBuf[3] = {RF_IBYTE, RF_JBYTE, RF_A6};
    uint32_t qBuf[3];
    if (TricNoPreWrap) {
        RefinePairs48TricNoPreWrapGather(fb, sReps);
        RefinePairs48TricExactShift(fb, sReps);
        hBuf[0] = RF_K0; hBuf[1] = RF_K1; hBuf[2] = RF_K2;
        qBuf[0] = RF_DXH; qBuf[1] = RF_DYH; qBuf[2] = RF_DZH;
    } else {
        hBuf[0] = RF_DXH; hBuf[1] = RF_DYH; hBuf[2] = RF_DZH;
        qBuf[0] = RF_K0; qBuf[1] = RF_K1; qBuf[2] = RF_K2;
        if (!isO) RefinePairs48GeneralFracK(fb, sReps, sMaskU16Reps, hadP, halfBand48);
        RefinePairs48GeneralPosDiff(fb, sReps, isO, hadP);
        RefinePairs48GeneralApplyShift(fb, hBuf, lBuf, nBuf, tBuf, vBuf, sReps, isO);
    }
    RefinePairs48Sqr3(hBuf, lBuf, nBuf, tBuf, vBuf, qBuf, RF_OUTD, sReps);
    RefinePairs48SumSq(hBuf, lBuf, nBuf, tBuf, vBuf, qBuf, sReps);
    RefinePairs48RecAndEdge(fb, hBuf, lBuf, nBuf, tBuf, vBuf, qBuf, RF_OUTD, sReps, sMaskU16Reps, hugeW);
    RefinePairs48NewtonAndFlag(hBuf, lBuf, nBuf, tBuf, vBuf, qBuf, sReps, sMaskU16Reps, hugeW);
    if (Refine48CountFlagged(qBuf[2], RF_OUTD, CMP_SCR, M) > 0u) {
        RefinePairs48ScalarTail(fb, M, vBuf[1], hugeW);
    }
}

__attribute__((noinline)) __aicore__ inline void RefinePairs48Ultra(
    FastBox& fb, int32_t M, bool hadPreWrap48, float halfBand48, bool hugeWrap)
{
    RefinePairs48UltraImpl<false>(fb, M, hadPreWrap48, halfBand48, hugeWrap);
}

__attribute__((noinline)) __aicore__ inline void RefinePairs48TricFast(
    FastBox& fb, int32_t M)
{
    RefinePairs48UltraImpl<true>(fb, M, false, 0.0f, false);
}

}  // namespace neighbor_v5
