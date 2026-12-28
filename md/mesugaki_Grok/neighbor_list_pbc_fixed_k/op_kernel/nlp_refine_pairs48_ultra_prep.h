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

static __aicore__ __attribute__((always_inline)) inline void RefinePairs48PrepIndices(
    int32_t M, int32_t sPad, uint8_t sReps)
{
    using namespace med128_ub;
    if (sPad > M) {
        int32_t lastBlk = sPad - 64;
        uint64_t tailM = (~0ULL) << static_cast<uint32_t>(M - lastBlk);
        set_vector_mask(0ULL, tailM);
        vector_dup(UbI32(RF_FI + static_cast<uint32_t>(lastBlk) * 4u), 0, 1, 1, 1, 8, 8);
        vector_dup(UbI32(RF_FJ + static_cast<uint32_t>(lastBlk) * 4u), 0, 1, 1, 1, 8, 8);
        ResetMaskAll();
        pipe_barrier(PIPE_V);
    }
    vadd(UbI32(RF_IBYTE), UbI32(RF_FI), UbI32(RF_FI), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbI32(RF_JBYTE), UbI32(RF_FJ), UbI32(RF_FJ), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbI32(RF_IBYTE), UbI32(RF_IBYTE), UbI32(RF_IBYTE), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbI32(RF_JBYTE), UbI32(RF_JBYTE), UbI32(RF_JBYTE), sReps, 1, 1, 1, 8, 8, 8);
    vector_dup(UbU32(CMP_SCR), 0u, 1, 1, 1, 8, 8);
    vector_dup(UbI32(UB_EXP_MASK), 0x7f800000, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RefinePairs48TricNoPreWrapGather(
    const FastBox& fb, uint8_t sReps)
{
    using namespace med128_ub;
    const uint32_t uSrc[3] = {UH0, UH1, UH2};
    const uint32_t pSrc[3] = {PXH, PYH, PZH};
    const uint32_t aI[3] = {RF_A0, RF_A1, RF_A2}, aJ[3] = {RF_A3, RF_A4, RF_A5};
    const uint32_t kI[3] = {RF_K0, RF_K1, RF_K2}, dH[3] = {RF_DXH, RF_DYH, RF_DZH};
    const uint32_t dL[3] = {RF_DXL, RF_DYL, RF_DZL}, tmp[3] = {RF_OUTD, RF_A6, RF_IBYTE};
    for (int32_t k = 0; k < 3; ++k) vgather(UbU32(aI[k]), UbU32(RF_IBYTE), uSrc[k], 8, sReps);
    for (int32_t k = 0; k < 3; ++k) vgather(UbU32(aJ[k]), UbU32(RF_JBYTE), uSrc[k], 8, sReps);
    for (int32_t k = 0; k < 3; ++k) vgather(UbU32(kI[k]), UbU32(RF_IBYTE), pSrc[k], 8, sReps);
    for (int32_t k = 0; k < 3; ++k) vgather(UbU32(dL[k]), UbU32(RF_JBYTE), pSrc[k], 8, sReps);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(aI[k]), UbF32(aI[k]), UbF32(aJ[k]), sReps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(dH[k]), UbF32(kI[k]), UbF32(dL[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vconv_f322f32r(UbF32(aJ[k]), UbF32(aI[k]), sReps, 1, 1, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(tmp[k]), UbF32(dH[k]), UbF32(kI[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(aI[k]), UbF32(dH[k]), UbF32(tmp[k]), sReps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(dL[k]), UbF32(dL[k]), UbF32(tmp[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(kI[k]), UbF32(kI[k]), UbF32(aI[k]), sReps, 1, 1, 1, 8, 8, 8);
    if (fb.exactShiftSum) {
        for (int32_t k = 0; k < 3; ++k) vmuls(UbF32(tmp[k]), UbF32(RF_A3), -fb.L[k], sReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RefinePairs48TricExactShift(
    const FastBox& fb, uint8_t sReps)
{
    using namespace med128_ub;
    const uint32_t dH[3] = {RF_DXH, RF_DYH, RF_DZH}, dL[3] = {RF_DXL, RF_DYL, RF_DZL};
    const uint32_t kO[3] = {RF_K0, RF_K1, RF_K2}, tmp[3] = {RF_OUTD, RF_A6, RF_IBYTE};
    const uint32_t aI[3] = {RF_A0, RF_A1, RF_A2}, aJ[3] = {RF_A3, RF_A4, RF_A5};
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(dL[k]), UbF32(kO[k]), UbF32(dL[k]), sReps, 1, 1, 1, 8, 8, 8);
    if (fb.exactShiftSum) {
        for (int32_t k = 0; k < 3; ++k) {
            if (fb.L[3 + k] != 0.0f) vaxpy(UbF32(tmp[k]), UbF32(RF_A4), -fb.L[3 + k], sReps, 1, 1, 8, 8);
        }
    }
    pipe_barrier(PIPE_V);
    if (!fb.exactShiftSum) {
        RefinePairs48ShiftGeneral(fb, sReps);
        return;
    }
    for (int32_t k = 0; k < 3; ++k) {
        if (fb.L[6 + k] != 0.0f) vaxpy(UbF32(tmp[k]), UbF32(RF_A5), -fb.L[6 + k], sReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(kO[k]), UbF32(dH[k]), UbF32(tmp[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(aI[k]), UbF32(kO[k]), UbF32(dH[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(tmp[k]), UbF32(tmp[k]), UbF32(aI[k]), sReps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(aJ[k]), UbF32(kO[k]), UbF32(aI[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(dH[k]), UbF32(dH[k]), UbF32(aJ[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(dH[k]), UbF32(dH[k]), UbF32(tmp[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(dL[k]), UbF32(dL[k]), UbF32(dH[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RefinePairs48GeneralFracK(
    const FastBox& fb, uint8_t sReps, uint8_t sMaskU16Reps, bool hadP, float halfBand48)
{
    using namespace med128_ub;
    vgather(UbU32(RF_A0), UbU32(RF_IBYTE), UH0, 8, sReps);
    vgather(UbU32(RF_A1), UbU32(RF_IBYTE), UH1, 8, sReps);
    vgather(UbU32(RF_A2), UbU32(RF_IBYTE), UH2, 8, sReps);
    vgather(UbU32(RF_A3), UbU32(RF_JBYTE), UH0, 8, sReps);
    vgather(UbU32(RF_A4), UbU32(RF_JBYTE), UH1, 8, sReps);
    vgather(UbU32(RF_A5), UbU32(RF_JBYTE), UH2, 8, sReps);
    pipe_barrier(PIPE_V);
    if (hadP && fb.anyNeedHalf) {
        RefinePairs48HalfK(fb, sReps, sMaskU16Reps, halfBand48);
        return;
    }
    vsub(UbF32(RF_A0), UbF32(RF_A0), UbF32(RF_A3), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_A1), UbF32(RF_A1), UbF32(RF_A4), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_A2), UbF32(RF_A2), UbF32(RF_A5), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f32r(UbF32(RF_K0), UbF32(RF_A0), sReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(RF_K1), UbF32(RF_A1), sReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(RF_K2), UbF32(RF_A2), sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RefinePairs48GeneralPosDiff(
    const FastBox& fb, uint8_t sReps, bool isO, bool hadP)
{
    using namespace med128_ub;
    const uint32_t pSrc[3] = {PXH, PYH, PZH};
    const uint32_t aI[3] = {RF_A0, RF_A1, RF_A2}, aJ[3] = {RF_A3, RF_A4, RF_A5};
    const uint32_t dH[3] = {RF_DXH, RF_DYH, RF_DZH}, dL[3] = {RF_DXL, RF_DYL, RF_DZL};
    const uint32_t kO[3] = {RF_K0, RF_K1, RF_K2}, tmp[3] = {RF_OUTD, RF_A6, RF_IBYTE};
    for (int32_t k = 0; k < 3; ++k) vgather(UbU32(aI[k]), UbU32(RF_IBYTE), pSrc[k], 8, sReps);
    for (int32_t k = 0; k < 3; ++k) vgather(UbU32(aJ[k]), UbU32(RF_JBYTE), pSrc[k], 8, sReps);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(dH[k]), UbF32(aI[k]), UbF32(aJ[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (isO) {
        vmuls(UbF32(RF_K0), UbF32(RF_DXH), static_cast<float>(fb.inv[0]), sReps, 1, 1, 8, 8);
        vmuls(UbF32(RF_K1), UbF32(RF_DYH), static_cast<float>(fb.inv[4]), sReps, 1, 1, 8, 8);
        vmuls(UbF32(RF_K2), UbF32(RF_DZH), static_cast<float>(fb.inv[8]), sReps, 1, 1, 8, 8);
    }
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(dL[k]), UbF32(dH[k]), UbF32(aI[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (isO) {
        for (int32_t k = 0; k < 3; ++k) vconv_f322f32r(UbF32(kO[k]), UbF32(kO[k]), sReps, 1, 1, 8, 8);
    }
    if (hadP) {
        RefinePairs48PreWrapDiff(sReps);
        return;
    }
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(tmp[k]), UbF32(dH[k]), UbF32(dL[k]), sReps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(aJ[k]), UbF32(aJ[k]), UbF32(dL[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(aI[k]), UbF32(aI[k]), UbF32(tmp[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(dL[k]), UbF32(aI[k]), UbF32(aJ[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RefinePairs48GeneralApplyShift(
    const FastBox& fb, uint32_t hBuf[3], uint32_t lBuf[3], uint32_t nBuf[3],
    uint32_t tBuf[3], uint32_t vBuf[3], uint8_t sReps, bool isO)
{
    using namespace med128_ub;
    if (isO) {
        vmuls(UbF32(tBuf[0]), UbF32(RF_K0), -fb.L[0], sReps, 1, 1, 8, 8);
        vmuls(UbF32(tBuf[1]), UbF32(RF_K1), -fb.L[4], sReps, 1, 1, 8, 8);
        vmuls(UbF32(tBuf[2]), UbF32(RF_K2), -fb.L[8], sReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        const float ones[3] = {1.0f, 1.0f, 1.0f};
        RefinePairs48TwoSumRow(ones, hBuf, lBuf, nBuf, tBuf, vBuf, sReps);
        pipe_barrier(PIPE_V);
        return;
    }
    const uint32_t kArr[3] = {RF_K0, RF_K1, RF_K2};
    RefinePairs48ShiftTricLoop(fb, hBuf, lBuf, nBuf, tBuf, vBuf, kArr, sReps);
}

}  // namespace neighbor_v5
