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

static __aicore__ __attribute__((always_inline)) inline void RefinePairs48HalfKGatherDiff(uint8_t sReps)
{
    using namespace med128_ub;
    vgather(UbU32(RF_DXH), UbU32(RF_IBYTE), UL0, 8, sReps);
    vgather(UbU32(RF_DYH), UbU32(RF_IBYTE), UL1, 8, sReps);
    vgather(UbU32(RF_DZH), UbU32(RF_IBYTE), UL2, 8, sReps);
    vgather(UbU32(RF_DXL), UbU32(RF_JBYTE), UL0, 8, sReps);
    vgather(UbU32(RF_DYL), UbU32(RF_JBYTE), UL1, 8, sReps);
    vgather(UbU32(RF_DZL), UbU32(RF_JBYTE), UL2, 8, sReps);
    vsub(UbF32(RF_K0), UbF32(RF_A0), UbF32(RF_A3), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_K1), UbF32(RF_A1), UbF32(RF_A4), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_K2), UbF32(RF_A2), UbF32(RF_A5), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(RF_OUTD), UbF32(RF_K0), UbF32(RF_A0), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_A6), UbF32(RF_K1), UbF32(RF_A1), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_DXH), UbF32(RF_DXH), UbF32(RF_DXL), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_DYH), UbF32(RF_DYH), UbF32(RF_DYL), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_DZH), UbF32(RF_DZH), UbF32(RF_DZL), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(RF_DXL), UbF32(RF_K2), UbF32(RF_A2), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_DYL), UbF32(RF_K0), UbF32(RF_OUTD), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_DZL), UbF32(RF_K1), UbF32(RF_A6), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(RF_A3), UbF32(RF_A3), UbF32(RF_OUTD), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(RF_A4), UbF32(RF_A4), UbF32(RF_A6), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(RF_OUTD), UbF32(RF_K2), UbF32(RF_DXL), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(RF_A5), UbF32(RF_A5), UbF32(RF_DXL), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_A0), UbF32(RF_A0), UbF32(RF_DYL), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_A1), UbF32(RF_A1), UbF32(RF_DZL), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(RF_A2), UbF32(RF_A2), UbF32(RF_OUTD), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_A0), UbF32(RF_A0), UbF32(RF_A3), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_A1), UbF32(RF_A1), UbF32(RF_A4), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__attribute__((noinline)) __aicore__ inline void RefinePairs48HalfK(
    const FastBox& fb, uint8_t sReps, uint8_t sMaskU16Reps, float halfBand48)
{
    using namespace med128_ub;
    RefinePairs48HalfKGatherDiff(sReps);
    vsub(UbF32(RF_A2), UbF32(RF_A2), UbF32(RF_A5), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(RF_A0), UbF32(RF_A0), UbF32(RF_DXH), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(RF_A1), UbF32(RF_A1), UbF32(RF_DYH), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(RF_A2), UbF32(RF_A2), UbF32(RF_DZH), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(RF_A3), UbF32(RF_K0), UbF32(RF_A0), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(RF_A4), UbF32(RF_K1), UbF32(RF_A1), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(RF_A5), UbF32(RF_K2), UbF32(RF_A2), sReps, 1, 1, 1, 8, 8, 8);
    vconv_f322f32r(UbF32(RF_K0), UbF32(RF_A3), sReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(RF_K1), UbF32(RF_A4), sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f32r(UbF32(RF_K2), UbF32(RF_A5), sReps, 1, 1, 8, 8);
    vsub(UbF32(RF_A3), UbF32(RF_A3), UbF32(RF_K0), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_A4), UbF32(RF_A4), UbF32(RF_K1), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(RF_A5), UbF32(RF_A5), UbF32(RF_K2), sReps, 1, 1, 1, 8, 8, 8);
    vabs(UbF32(RF_A3), UbF32(RF_A3), sReps, 1, 1, 8, 8);
    vabs(UbF32(RF_A4), UbF32(RF_A4), sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vabs(UbF32(RF_A5), UbF32(RF_A5), sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    float halfLim = 0.5f - halfBand48;
    uint32_t rfBuf[3] = {RF_A3, RF_A4, RF_A5};
    for (int32_t ax = 0; ax < 3; ++ax) {
        if (!fb.needHalf[ax]) continue;
        vcmpvs_gt(UbU8(CMP2), UbF32(rfBuf[ax]), halfLim, sReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vor(UbU16(CMP_SCR), UbU16(CMP_SCR), UbU16(CMP2), sMaskU16Reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__attribute__((noinline)) __aicore__ inline void RefinePairs48ScalarTail(
    FastBox& fb, int32_t M, uint32_t seedOff, bool hugeWrap)
{
    using namespace med128_ub;
    const __ubuf__ uint32_t* pFlag = UbU32(CMP_SCR);
    const __ubuf__ int32_t* pFI = UbI32(RF_FI);
    const __ubuf__ int32_t* pFJ = UbI32(RF_FJ);
    const __ubuf__ float* pSeed = UbF32(seedOff);
    const __ubuf__ float* pRaw = UbF32(RAW_POS);
    __ubuf__ float* pOutD = UbF32(RF_OUTD);
    int32_t words = (M + 31) >> 5;
    for (int32_t w = 0; w < words; ++w) {
        uint32_t mask = pFlag[w];
        while (mask != 0u) {
            int32_t bit = FastCtz32(mask);
            mask &= (mask - 1u);
            int32_t m = (w << 5) + bit;
            if (m >= M) break;
            int32_t ai = pFI[m], aj = pFJ[m];
            float xi = pRaw[ai * 3 + 0], yi = pRaw[ai * 3 + 1], zi = pRaw[ai * 3 + 2];
            float xj = pRaw[aj * 3 + 0], yj = pRaw[aj * 3 + 1], zj = pRaw[aj * 3 + 2];
            float exD = 0.0f;
            bool ok = hugeWrap
                ? ExactPairRealRaw(fb.L, fb.isOrtho, fb.rc, fb.realReady, xi, yi, zi, xj, yj, zj, pSeed[m], exD)
                : ExactPairFastRaw(fb, xi, yi, zi, xj, yj, zj, pSeed[m], exD);
            pOutD[m] = ok ? exD : PosInfF();
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

__attribute__((noinline)) __aicore__ inline void RefinePairs48PreWrapDiff(uint8_t sReps)
{
    using namespace med128_ub;
    vsub(UbF32(RF_OUTD), UbF32(RF_DXH), UbF32(RF_DXL), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_A6), UbF32(RF_DYH), UbF32(RF_DYL), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(RF_A3), UbF32(RF_A3), UbF32(RF_DXL), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(RF_A4), UbF32(RF_A4), UbF32(RF_DYL), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(RF_A5), UbF32(RF_A5), UbF32(RF_DZL), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(RF_A0), UbF32(RF_A0), UbF32(RF_OUTD), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_A1), UbF32(RF_A1), UbF32(RF_A6), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_OUTD), UbF32(RF_DZH), UbF32(RF_DZL), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(RF_A2), UbF32(RF_A2), UbF32(RF_OUTD), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_DXL), UbF32(RF_A0), UbF32(RF_A3), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_DYL), UbF32(RF_A1), UbF32(RF_A4), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(RF_DZL), UbF32(RF_A2), UbF32(RF_A5), sReps, 1, 1, 1, 8, 8, 8);
    vgather(UbU32(RF_A0), UbU32(RF_IBYTE), PXL, 8, sReps);
    vgather(UbU32(RF_A1), UbU32(RF_IBYTE), PYL, 8, sReps);
    vgather(UbU32(RF_A2), UbU32(RF_IBYTE), PZL, 8, sReps);
    vgather(UbU32(RF_A3), UbU32(RF_JBYTE), PXL, 8, sReps);
    vgather(UbU32(RF_A4), UbU32(RF_JBYTE), PYL, 8, sReps);
    vgather(UbU32(RF_A5), UbU32(RF_JBYTE), PZL, 8, sReps);
    pipe_barrier(PIPE_V);
    vsub(UbF32(RF_A0), UbF32(RF_A0), UbF32(RF_A3), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_A1), UbF32(RF_A1), UbF32(RF_A4), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(RF_A2), UbF32(RF_A2), UbF32(RF_A5), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(RF_DXL), UbF32(RF_DXL), UbF32(RF_A0), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(RF_DYL), UbF32(RF_DYL), UbF32(RF_A1), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(RF_DZL), UbF32(RF_DZL), UbF32(RF_A2), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RefinePairs48TwoSumRow(
    const float Lv[3], uint32_t hBuf[3], uint32_t lBuf[3],
    uint32_t nBuf[3], uint32_t tBuf[3], uint32_t vBuf[3], uint8_t sReps)
{
    for (int32_t ax = 0; ax < 3; ++ax) {
        if (Lv[ax] != 0.0f) vadd(UbF32(nBuf[ax]), UbF32(hBuf[ax]), UbF32(tBuf[ax]), sReps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (int32_t ax = 0; ax < 3; ++ax) {
        if (Lv[ax] != 0.0f) vsub(UbF32(vBuf[ax]), UbF32(nBuf[ax]), UbF32(hBuf[ax]), sReps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (int32_t ax = 0; ax < 3; ++ax) {
        if (Lv[ax] != 0.0f) {
            vsub(UbF32(tBuf[ax]), UbF32(tBuf[ax]), UbF32(vBuf[ax]), sReps, 1, 1, 1, 8, 8, 8);
            vsub(UbF32(vBuf[ax]), UbF32(nBuf[ax]), UbF32(vBuf[ax]), sReps, 1, 1, 1, 8, 8, 8);
        }
    }
    pipe_barrier(PIPE_V);
    for (int32_t ax = 0; ax < 3; ++ax) {
        if (Lv[ax] != 0.0f) vsub(UbF32(hBuf[ax]), UbF32(hBuf[ax]), UbF32(vBuf[ax]), sReps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (int32_t ax = 0; ax < 3; ++ax) {
        if (Lv[ax] != 0.0f) vadd(UbF32(hBuf[ax]), UbF32(hBuf[ax]), UbF32(tBuf[ax]), sReps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (int32_t ax = 0; ax < 3; ++ax) {
        if (Lv[ax] != 0.0f) {
            vadd(UbF32(lBuf[ax]), UbF32(lBuf[ax]), UbF32(hBuf[ax]), sReps, 1, 1, 1, 8, 8, 8);
            uint32_t tmp = hBuf[ax]; hBuf[ax] = nBuf[ax]; nBuf[ax] = tmp;
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void RefinePairs48ScaleRow(
    const float Lv[3], uint32_t kOff, const uint32_t tBuf[3], uint8_t sReps)
{
    for (int32_t ax = 0; ax < 3; ++ax) {
        if (Lv[ax] != 0.0f) vmuls(UbF32(tBuf[ax]), UbF32(kOff), -Lv[ax], sReps, 1, 1, 8, 8);
    }
}

static __aicore__ __attribute__((always_inline)) inline void RefinePairs48ShiftTricLoop(
    const FastBox& fb, uint32_t hBuf[3], uint32_t lBuf[3], uint32_t nBuf[3],
    uint32_t tBuf[3], uint32_t vBuf[3], const uint32_t kArr[3], uint8_t sReps)
{
    bool tPreloaded = false;
    for (int32_t r = 0; r < 3; ++r) {
        float Lv[3] = {fb.L[r * 3 + 0], fb.L[r * 3 + 1], fb.L[r * 3 + 2]};
        if (Lv[0] == 0.0f && Lv[1] == 0.0f && Lv[2] == 0.0f) continue;
        if (!tPreloaded) {
            RefinePairs48ScaleRow(Lv, kArr[r], tBuf, sReps);
            pipe_barrier(PIPE_V);
        }
        tPreloaded = false;
        RefinePairs48TwoSumRow(Lv, hBuf, lBuf, nBuf, tBuf, vBuf, sReps);
        if (r + 1 < 3) {
            float Nv[3] = {fb.L[(r + 1) * 3 + 0], fb.L[(r + 1) * 3 + 1], fb.L[(r + 1) * 3 + 2]};
            if (Nv[0] != 0.0f || Nv[1] != 0.0f || Nv[2] != 0.0f) {
                RefinePairs48ScaleRow(Nv, kArr[r + 1], tBuf, sReps);
                tPreloaded = true;
            }
        }
        pipe_barrier(PIPE_V);
    }
}

__attribute__((noinline)) __aicore__ inline void RefinePairs48ShiftGeneral(
    const FastBox& fb, uint8_t sReps)
{
    using namespace med128_ub;
    uint32_t hBuf[3] = {RF_DXH, RF_DYH, RF_DZH};
    uint32_t lBuf[3] = {RF_DXL, RF_DYL, RF_DZL};
    uint32_t nBuf[3] = {RF_K0, RF_K1, RF_K2};
    uint32_t tBuf[3] = {RF_OUTD, RF_A6, RF_IBYTE};
    uint32_t vBuf[3] = {RF_A0, RF_A1, RF_A2};
    uint32_t kArr[3] = {RF_A3, RF_A4, RF_A5};
    RefinePairs48ShiftTricLoop(fb, hBuf, lBuf, nBuf, tBuf, vBuf, kArr, sReps);
    uint32_t finalH[3] = {RF_K0, RF_K1, RF_K2};
    bool anyCopy = false;
    for (int32_t ax = 0; ax < 3; ++ax) {
        if (hBuf[ax] != finalH[ax]) {
            vadds(UbF32(finalH[ax]), UbF32(hBuf[ax]), 0.0f, sReps, 1, 1, 8, 8);
            anyCopy = true;
        }
    }
    if (anyCopy) pipe_barrier(PIPE_V);
}

}  // namespace neighbor_v5
