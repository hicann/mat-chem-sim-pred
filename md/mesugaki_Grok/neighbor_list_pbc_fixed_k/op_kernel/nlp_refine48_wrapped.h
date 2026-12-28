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

static __aicore__ __attribute__((always_inline)) inline void RefineWrappedGatherHalfK(
    const WrappedRefineBufs& b, uint32_t iByte, uint32_t jByte,
    uint32_t p0, uint32_t p1, uint32_t p2, uint8_t sReps)
{
    vgather(UbU32(b.t6), UbU32(iByte), b.ul0, 8, sReps);
    vgather(UbU32(b.t7), UbU32(iByte), b.ul1, 8, sReps);
    vgather(UbU32(b.t8), UbU32(iByte), b.ul2, 8, sReps);
    vgather(UbU32(b.t9), UbU32(jByte), b.ul0, 8, sReps);
    vgather(UbU32(b.t10), UbU32(jByte), b.ul1, 8, sReps);
    vgather(UbU32(b.t11), UbU32(jByte), b.ul2, 8, sReps);
    vsub(UbF32(b.fK0), UbF32(b.t0), UbF32(b.t3), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(b.fK1), UbF32(b.t1), UbF32(b.t4), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(b.fK2), UbF32(b.t2), UbF32(b.t5), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(p0), UbF32(b.fK0), UbF32(b.t0), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(p1), UbF32(b.fK1), UbF32(b.t1), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(p2), UbF32(b.fK2), UbF32(b.t2), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(b.t6), UbF32(b.t6), UbF32(b.t9), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(b.t7), UbF32(b.t7), UbF32(b.t10), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(b.t8), UbF32(b.t8), UbF32(b.t11), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(b.t9), UbF32(b.fK0), UbF32(p0), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(b.t10), UbF32(b.fK1), UbF32(p1), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(b.t11), UbF32(b.fK2), UbF32(p2), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(b.t3), UbF32(b.t3), UbF32(p0), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(b.t4), UbF32(b.t4), UbF32(p1), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(b.t5), UbF32(b.t5), UbF32(p2), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(b.t0), UbF32(b.t0), UbF32(b.t9), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(b.t1), UbF32(b.t1), UbF32(b.t10), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(b.t2), UbF32(b.t2), UbF32(b.t11), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(b.t0), UbF32(b.t0), UbF32(b.t3), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(b.t1), UbF32(b.t1), UbF32(b.t4), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(b.t2), UbF32(b.t2), UbF32(b.t5), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(b.t0), UbF32(b.t0), UbF32(b.t6), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(b.t1), UbF32(b.t1), UbF32(b.t7), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(b.t2), UbF32(b.t2), UbF32(b.t8), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(b.t3), UbF32(b.fK0), UbF32(b.t0), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(b.t4), UbF32(b.fK1), UbF32(b.t1), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(b.t5), UbF32(b.fK2), UbF32(b.t2), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RefineWrappedHalfCheck(
    const FastBox& fb, const WrappedRefineBufs& b, uint8_t sReps, uint8_t sMaskU16Reps, float halfBand48)
{
    vconv_f322f32r(UbF32(b.fK0), UbF32(b.t3), sReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(b.fK1), UbF32(b.t4), sReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(b.fK2), UbF32(b.t5), sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(b.t3), UbF32(b.t3), UbF32(b.fK0), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(b.t4), UbF32(b.t4), UbF32(b.fK1), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(b.t5), UbF32(b.t5), UbF32(b.fK2), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vabs(UbF32(b.t3), UbF32(b.t3), sReps, 1, 1, 8, 8);
    vabs(UbF32(b.t4), UbF32(b.t4), sReps, 1, 1, 8, 8);
    vabs(UbF32(b.t5), UbF32(b.t5), sReps, 1, 1, 8, 8);
    vector_dup(UbU32(b.cmp1), 0u, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    float halfLim = 0.5f - halfBand48;
    uint32_t rfBuf[3] = {b.t3, b.t4, b.t5};
    for (int32_t ax = 0; ax < 3; ++ax) {
        if (!fb.needHalf[ax]) continue;
        vcmpvs_gt(UbU8(b.cmp0), UbF32(rfBuf[ax]), halfLim, sReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vor(UbU16(b.cmp1), UbU16(b.cmp1), UbU16(b.cmp0), sMaskU16Reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

static __aicore__ __attribute__((always_inline)) inline void RefineWrappedComputeK(
    const FastBox& fb, const WrappedRefineBufs& b, uint32_t iByte, uint32_t jByte,
    uint32_t p0, uint32_t p1, uint32_t p2, uint8_t sReps, uint8_t sMaskU16Reps,
    bool hadPreWrap48, float halfBand48)
{
    vgather(UbU32(b.t0), UbU32(iByte), b.uh0, 8, sReps);
    vgather(UbU32(b.t1), UbU32(iByte), b.uh1, 8, sReps);
    vgather(UbU32(b.t2), UbU32(iByte), b.uh2, 8, sReps);
    vgather(UbU32(b.t3), UbU32(jByte), b.uh0, 8, sReps);
    vgather(UbU32(b.t4), UbU32(jByte), b.uh1, 8, sReps);
    vgather(UbU32(b.t5), UbU32(jByte), b.uh2, 8, sReps);
    pipe_barrier(PIPE_V);
    if (hadPreWrap48 && fb.anyNeedHalf) {
        RefineWrappedGatherHalfK(b, iByte, jByte, p0, p1, p2, sReps);
        RefineWrappedHalfCheck(fb, b, sReps, sMaskU16Reps, halfBand48);
        return;
    }
    vsub(UbF32(b.t0), UbF32(b.t0), UbF32(b.t3), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(b.t1), UbF32(b.t1), UbF32(b.t4), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(b.t2), UbF32(b.t2), UbF32(b.t5), sReps, 1, 1, 1, 8, 8, 8);
    vector_dup(UbU32(b.cmp1), 0u, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f32r(UbF32(b.fK0), UbF32(b.t0), sReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(b.fK1), UbF32(b.t1), sReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(b.fK2), UbF32(b.t2), sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RefineWrappedPosDiff(
    const WrappedRefineBufs& b, uint32_t iByte, uint32_t jByte,
    uint32_t p0, uint32_t p1, uint32_t p2, uint8_t sReps, bool hadPreWrap48)
{
    vgather(UbU32(b.t6), UbU32(iByte), b.pxh, 8, sReps);
    vgather(UbU32(b.t7), UbU32(iByte), b.pyh, 8, sReps);
    vgather(UbU32(b.t8), UbU32(iByte), b.pzh, 8, sReps);
    vgather(UbU32(b.t9), UbU32(jByte), b.pxh, 8, sReps);
    vgather(UbU32(b.t10), UbU32(jByte), b.pyh, 8, sReps);
    vgather(UbU32(b.t11), UbU32(jByte), b.pzh, 8, sReps);
    pipe_barrier(PIPE_V);
    uint32_t dH[3] = {b.t0, b.t1, b.t2}, dE[3] = {b.t3, b.t4, b.t5};
    uint32_t aV[3] = {b.t6, b.t7, b.t8}, bV[3] = {b.t9, b.t10, b.t11};
    uint32_t pV[3] = {p0, p1, p2};
    Refine48TwoSub3(dH, dE, aV, bV, pV, bV, sReps);
    if (!hadPreWrap48) return;
    vgather(UbU32(b.t6), UbU32(iByte), b.pxl, 8, sReps);
    vgather(UbU32(b.t7), UbU32(iByte), b.pyl, 8, sReps);
    vgather(UbU32(b.t8), UbU32(iByte), b.pzl, 8, sReps);
    vgather(UbU32(b.t9), UbU32(jByte), b.pxl, 8, sReps);
    vgather(UbU32(b.t10), UbU32(jByte), b.pyl, 8, sReps);
    vgather(UbU32(b.t11), UbU32(jByte), b.pzl, 8, sReps);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(aV[k]), UbF32(aV[k]), UbF32(bV[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(dE[k]), UbF32(dE[k]), UbF32(aV[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RefineWrappedSqr3(
    const WrappedRefineBufs& b, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t e0, uint8_t sReps)
{
    const uint32_t xH[3] = {b.t0, b.t1, b.t2};
    const uint32_t xL[3] = {b.t3, b.t4, b.t5};
    const uint32_t sqH[3] = {b.t6, b.t8, b.t10};
    const uint32_t sqL[3] = {b.t7, b.t9, b.t11};
    const uint32_t spH[3] = {s0, s1, s2};
    const uint32_t spL[3] = {b.fK1, b.fK2, e0};
    for (int32_t k = 0; k < 3; ++k) vmuls(UbF32(spH[k]), UbF32(xH[k]), 4097.0f, sReps, 1, 1, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vmul(UbF32(sqH[k]), UbF32(xH[k]), UbF32(xH[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(spL[k]), UbF32(spH[k]), UbF32(xH[k]), sReps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vmul(UbF32(xL[k]), UbF32(xH[k]), UbF32(xL[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(spH[k]), UbF32(spH[k]), UbF32(spL[k]), sReps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(xL[k]), UbF32(xL[k]), UbF32(xL[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(spL[k]), UbF32(xH[k]), UbF32(spH[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vmul(UbF32(sqL[k]), UbF32(spH[k]), UbF32(spH[k]), sReps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vmul(UbF32(xH[k]), UbF32(spH[k]), UbF32(spL[k]), sReps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vmul(UbF32(spL[k]), UbF32(spL[k]), UbF32(spL[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(sqL[k]), UbF32(sqL[k]), UbF32(sqH[k]), sReps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(xH[k]), UbF32(xH[k]), UbF32(xH[k]), sReps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(spL[k]), UbF32(spL[k]), UbF32(xL[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(sqL[k]), UbF32(sqL[k]), UbF32(xH[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(sqL[k]), UbF32(sqL[k]), UbF32(spL[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RefineWrappedSumSq3(
    const WrappedRefineBufs& b, uint32_t s0, uint32_t s1, uint32_t s2, uint8_t sReps)
{
    vadd(UbF32(b.t2), UbF32(b.t6), UbF32(b.t8), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(b.t3), UbF32(b.t7), UbF32(b.t9), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(s0), UbF32(b.t2), UbF32(b.t6), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(s1), UbF32(b.t2), UbF32(s0), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(s2), UbF32(b.t8), UbF32(s0), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(b.t6), UbF32(b.t6), UbF32(s1), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(b.t6), UbF32(b.t6), UbF32(s2), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(b.t0), UbF32(b.t2), UbF32(b.t10), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(b.t3), UbF32(b.t3), UbF32(b.t6), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(s0), UbF32(b.t0), UbF32(b.t2), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(b.t3), UbF32(b.t3), UbF32(b.t11), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(s1), UbF32(b.t0), UbF32(s0), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(s2), UbF32(b.t10), UbF32(s0), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(b.t2), UbF32(b.t2), UbF32(s1), sReps, 1, 1, 1, 8, 8, 8);
    vmaxs(UbF32(b.t6), UbF32(b.t0), 0.0f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(b.t2), UbF32(b.t2), UbF32(s2), sReps, 1, 1, 1, 8, 8, 8);
    vsqrt(UbF32(b.t7), UbF32(b.t6), sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RefineWrappedSqrtSeed(
    const FastBox& fb, const WrappedRefineBufs& b, uint32_t s0, uint32_t s1, uint32_t s2,
    uint32_t e0, uint8_t sReps, uint8_t sMaskU16Reps, bool hugeWrap)
{
    Wide rc2W = MulW(W(fb.rc), W(fb.rc));
    float edgeRealEps = rc2W.h * 1e-10f + 1e-12f;
    vadd(UbF32(b.t1), UbF32(b.t3), UbF32(b.t2), sReps, 1, 1, 1, 8, 8, 8);
    vadds(UbF32(b.t8), UbF32(b.t0), -rc2W.h, sReps, 1, 1, 8, 8);
    vmuls(UbF32(s0), UbF32(b.t7), 4097.0f, sReps, 1, 1, 8, 8);
    vmul(UbF32(b.t9), UbF32(b.t7), UbF32(b.t7), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(UbF32(b.t3), UbF32(b.t1), -rc2W.l, sReps, 1, 1, 8, 8);
    vsub(UbF32(s1), UbF32(s0), UbF32(b.t7), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(b.t10), UbF32(b.t0), UbF32(b.t9), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(b.t2), UbF32(b.t8), UbF32(b.t3), sReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(s0), UbF32(s0), UbF32(s1), sReps, 1, 1, 1, 8, 8, 8);
    vmaxs(UbF32(b.t11), UbF32(b.t7), 1e-30f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(s1), UbF32(b.t7), UbF32(s0), sReps, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32(b.t11), UbF32(b.t11), 2.0f, sReps, 1, 1, 8, 8);
    vabs(UbF32(b.t6), UbF32(b.t2), sReps, 1, 1, 8, 8);
    vcmpvs_lt(UbU8(b.cmp0), UbF32(b.t2), 0.0f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(UbF32(s2), UbF32(s0), UbF32(s0), sReps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32(e0), UbF32(s0), UbF32(s1), sReps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32(s1), UbF32(s1), UbF32(s1), sReps, 1, 1, 1, 8, 8, 8);
    if (!hugeWrap) vcmpvs_lt(UbU8(b.t8), UbF32(b.t6), edgeRealEps, sReps, 1, 1, 8, 8);
    vector_dup(UbF32(b.t3), NegInfF(), 1, 1, 1, 8, 8);
    vector_dup(UbI32(b.t5), -1, 1, 1, 1, 8, 8);
    vector_dup(UbU32(b.t2), b.cmp0, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vsub(UbF32(s2), UbF32(s2), UbF32(b.t9), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(e0), UbF32(e0), UbF32(e0), sReps, 1, 1, 1, 8, 8, 8);
    if (!hugeWrap) vor(UbU16(b.cmp1), UbU16(b.cmp1), UbU16(b.t8), sMaskU16Reps, 1, 1, 1, 8, 8, 8);
    set_cmpmask(UbU32(b.t2));
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RefineWrappedNewtonSelect(
    const WrappedRefineBufs& b, uint32_t s1, uint32_t s2, uint32_t e0, uint8_t sReps)
{
    vadd(UbF32(s2), UbF32(s2), UbF32(e0), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(s2), UbF32(s2), UbF32(s1), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(b.t9), UbF32(b.t1), UbF32(s2), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(b.t10), UbF32(b.t10), UbF32(b.t9), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(UbF32(b.t9), UbF32(b.t10), UbF32(b.t11), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(b.t4), UbF32(b.t7), UbF32(b.t9), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(b.t10), UbF32(b.t4), UbF32(b.t7), sReps, 1, 1, 1, 8, 8, 8);
    vand(UbU16(b.t8), UbU16(b.t4), UbU16(UB_EXP_MASK), sReps, 1, 1, 1, 8, 8, 0);
    vmaxs(UbF32(b.fNegD), UbF32(b.t4), 0.0f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(b.t6), UbF32(b.t9), UbF32(b.t10), sReps, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32(b.t8), UbF32(b.t8), 5.960345e-8f, sReps, 1, 1, 8, 8);
    vmuls(UbF32(b.fNegD), UbF32(b.fNegD), -1.0f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vabs(UbF32(b.t7), UbF32(b.t6), sReps, 1, 1, 8, 8);
    vsel(UbF32(b.fNegD), UbF32(b.fNegD), UbF32(b.t3), sReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
    vsel(UbF32(b.fOutI), UbF32(b.fJ), UbF32(b.t5), sReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RefineWrappedFlagUncertain(
    const WrappedRefineBufs& b, uint8_t sReps, uint8_t sMaskU16Reps, bool hugeWrap)
{
    if (hugeWrap) {
        vector_dup(UbU32(b.cmp1), 0xFFFFFFFFu, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        return;
    }
    vand(UbU16(b.t10), UbU16(b.t4), UbU16(UB_EXP_MASK), sReps, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vcmpv_eq(UbU8(b.t2), UbF32(b.t4), UbF32(b.t10), sReps, 1, 1, 1, 8, 8, 8);
    vcmpvs_lt(UbU8(b.cmp0), UbF32(b.t6), 0.0f, sReps, 1, 1, 8, 8);
    vmuls(UbF32(b.t10), UbF32(b.t8), 0.5f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16(b.t2), UbU16(b.t2), UbU16(b.cmp0), sMaskU16Reps, 1, 1, 1, 8, 8, 8);
    vector_dup(UbU32(b.t3), b.t2, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_cmpmask(UbU32(b.t3));
    pipe_barrier(PIPE_V);
    vsel(UbF32(b.t8), UbF32(b.t10), UbF32(b.t8), sReps, 1, 1, 1, 8, 8, 8, VSEL_MODE_TENSOR);
    pipe_barrier(PIPE_V);
    vcmpv_gt(UbU8(b.t2), UbF32(b.t7), UbF32(b.t8), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vor(UbU16(b.cmp1), UbU16(b.cmp1), UbU16(b.t2), sMaskU16Reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RefineWrappedFixOnePair(
    FastBox& fb, const WrappedRefineBufs& b, int32_t m, bool hugeWrap,
    uint32_t origX, uint32_t origY, uint32_t origZ, GM_ADDR posGm, int64_t posBatchByte)
{
    int32_t ai = UbI32(b.fI)[m];
    int32_t aj = UbI32(b.fJ)[m];
    float xi, yi, zi, xj, yj, zj;
    if (origX != 0xFFFFFFFFu) {
        xi = UbF32(origX)[ai]; yi = UbF32(origY)[ai]; zi = UbF32(origZ)[ai];
        xj = UbF32(origX)[aj]; yj = UbF32(origY)[aj]; zj = UbF32(origZ)[aj];
    } else {
        CopyGmToUbBytes(posGm, posBatchByte + static_cast<int64_t>(ai) * 12LL, b.t6, 12u);
        CopyGmToUbBytes(posGm, posBatchByte + static_cast<int64_t>(aj) * 12LL, b.t7, 12u);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        xi = UbF32(b.t6)[0]; yi = UbF32(b.t6)[1]; zi = UbF32(b.t6)[2];
        xj = UbF32(b.t7)[0]; yj = UbF32(b.t7)[1]; zj = UbF32(b.t7)[2];
    }
    float exD = 0.0f;
    float seed = UbF32(b.t4)[m];
    bool ok = hugeWrap
        ? ExactPairRealRaw(fb.L, fb.isOrtho, fb.rc, fb.realReady, xi, yi, zi, xj, yj, zj, seed, exD)
        : ExactPairFastRaw(fb, xi, yi, zi, xj, yj, zj, seed, exD);
    UbF32(b.fNegD)[m] = ok ? -exD : NegInfF();
    UbI32(b.fOutI)[m] = ok ? aj : -1;
}

static __aicore__ __attribute__((always_inline)) inline void RefineWrappedScalarFixup(
    FastBox& fb, const WrappedRefineBufs& b, int32_t M, bool hugeWrap,
    uint32_t origX, uint32_t origY, uint32_t origZ, GM_ADDR posGm, int64_t posBatchByte)
{
    const __ubuf__ uint32_t* pFlag = UbU32(b.cmp1);
    int32_t words = (M + 31) >> 5;
    for (int32_t w = 0; w < words; ++w) {
        uint32_t mask = pFlag[w];
        while (mask != 0u) {
            int32_t bit = __builtin_ctz(mask);
            mask &= (mask - 1u);
            int32_t m = (w << 5) + bit;
            if (m >= M) break;
            RefineWrappedFixOnePair(fb, b, m, hugeWrap, origX, origY, origZ, posGm, posBatchByte);
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

__attribute__((noinline)) __aicore__ inline void RefineFlat48WrappedPipeV(
    FastBox& fb, const WrappedRefineBufs& b, int32_t M,
    bool hadPreWrap48, float halfBand48, bool hugeWrap,
    uint32_t origX, uint32_t origY, uint32_t origZ,
    GM_ADDR posGm, int64_t posBatchByte)
{
    if (M <= 0) return;
    set_mask_norm();
    ResetMaskAll();
    uint8_t sReps = static_cast<uint8_t>((M + 63) >> 6);
    int32_t sPad = (M + 63) & ~63;
    uint8_t sMaskU16Reps = static_cast<uint8_t>(((sPad >> 6) * 4 + 127) >> 7);
    if (sMaskU16Reps == 0) sMaskU16Reps = 1;
    uint32_t halfSortBytes = (b.sortB - b.sortA) >> 1;
    uint32_t iByte = b.sortA, jByte = b.sortA + halfSortBytes;
    uint32_t p0 = b.sortB, p1 = b.sortB + halfSortBytes, p2 = b.fNegD;
    vadd(UbI32(iByte), UbI32(b.fI), UbI32(b.fI), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbI32(jByte), UbI32(b.fJ), UbI32(b.fJ), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbI32(iByte), UbI32(iByte), UbI32(iByte), sReps, 1, 1, 1, 8, 8, 8);
    vadd(UbI32(jByte), UbI32(jByte), UbI32(jByte), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    RefineWrappedComputeK(fb, b, iByte, jByte, p0, p1, p2, sReps, sMaskU16Reps, hadPreWrap48, halfBand48);
    RefineWrappedPosDiff(b, iByte, jByte, p0, p1, p2, sReps, hadPreWrap48);
    uint32_t s0 = b.sortA, s1 = b.sortA + halfSortBytes, s2 = b.sortB, e0 = b.sortB + halfSortBytes;
    Refine48WorkRegs wr = {{b.t0, b.t1, b.t2}, {b.t3, b.t4, b.t5}, {b.fK0, b.fK1, b.fK2},
                           {b.t6, b.t7, b.t8}, {b.t9, b.t10, b.t11}, {s0, s1, s2}};
    Refine48ApplyShifts(fb, wr, sReps);
    RefineWrappedSqr3(b, s0, s1, s2, e0, sReps);
    RefineWrappedSumSq3(b, s0, s1, s2, sReps);
    RefineWrappedSqrtSeed(fb, b, s0, s1, s2, e0, sReps, sMaskU16Reps, hugeWrap);
    RefineWrappedNewtonSelect(b, s1, s2, e0, sReps);
    RefineWrappedFlagUncertain(b, sReps, sMaskU16Reps, hugeWrap);
    if (Refine48CountFlagged(b.t9, b.fNegD, b.cmp1, M) > 0u) {
        RefineWrappedScalarFixup(fb, b, M, hugeWrap, origX, origY, origZ, posGm, posBatchByte);
    }
}

}  // namespace neighbor_v5
