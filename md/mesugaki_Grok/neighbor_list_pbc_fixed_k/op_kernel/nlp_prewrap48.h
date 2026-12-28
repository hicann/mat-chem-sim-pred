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

struct PreWrapBufs {
    uint32_t x, y, z;
    uint32_t pxh, pyh, pzh;
    uint32_t pxl, pyl, pzl;
    uint32_t uh0, uh1, uh2;
    uint32_t ul0, ul1, ul2;
    uint32_t m0, m1, m2;
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, t8;
    uint32_t cmp0;
};

static __aicore__ __attribute__((always_inline)) inline void PreWrapFracOrthoSplit(
    const FastBox& fb, const uint32_t posArr[3], const uint32_t ta[3],
    const uint32_t tb[3], const uint32_t tc[3], float bhi[3], float blo[3], uint8_t nReps)
{
    float bh[3] = {fb.inv[0], fb.inv[4], fb.inv[8]};
    for (int32_t k = 0; k < 3; ++k) {
        float cb = 4097.0f * bh[k];
        bhi[k] = cb - (cb - bh[k]);
        blo[k] = bh[k] - bhi[k];
    }
    for (int32_t k = 0; k < 3; ++k) {
        vmuls(UbF32(ta[k]), UbF32(posArr[k]), 4097.0f, nReps, 1, 1, 8, 8);
        vmuls(UbF32(tb[k]), UbF32(posArr[k]), bh[k], nReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(tc[k]), UbF32(ta[k]), UbF32(posArr[k]), nReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(ta[k]), UbF32(ta[k]), UbF32(tc[k]), nReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(tc[k]), UbF32(posArr[k]), UbF32(ta[k]), nReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void PreWrapFracOrtho(
    const FastBox& fb, const uint32_t posArr[3], const uint32_t uhArr[3], const uint32_t ulArr[3],
    const uint32_t mArr[3], const uint32_t ta[3], const uint32_t tb[3], const uint32_t tc[3], uint8_t nReps)
{
    float bl[3] = {fb.invL[0], fb.invL[4], fb.invL[8]};
    float bhi[3], blo[3];
    PreWrapFracOrthoSplit(fb, posArr, ta, tb, tc, bhi, blo, nReps);
    for (int32_t k = 0; k < 3; ++k) {
        vmuls(UbF32(mArr[k]), UbF32(ta[k]), bhi[k], nReps, 1, 1, 8, 8);
        vmuls(UbF32(ulArr[k]), UbF32(ta[k]), blo[k], nReps, 1, 1, 8, 8);
        vmuls(UbF32(uhArr[k]), UbF32(tc[k]), bhi[k], nReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) {
        vsub(UbF32(mArr[k]), UbF32(mArr[k]), UbF32(tb[k]), nReps, 1, 1, 1, 8, 8, 8);
        vmuls(UbF32(ta[k]), UbF32(tc[k]), blo[k], nReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) {
        vadd(UbF32(mArr[k]), UbF32(mArr[k]), UbF32(ulArr[k]), nReps, 1, 1, 1, 8, 8, 8);
        vadd(UbF32(uhArr[k]), UbF32(uhArr[k]), UbF32(ta[k]), nReps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) {
        vadd(UbF32(mArr[k]), UbF32(mArr[k]), UbF32(uhArr[k]), nReps, 1, 1, 1, 8, 8, 8);
        vmuls(UbF32(ta[k]), UbF32(posArr[k]), bl[k], nReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(mArr[k]), UbF32(mArr[k]), UbF32(ta[k]), nReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(uhArr[k]), UbF32(tb[k]), UbF32(mArr[k]), nReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(tb[k]), UbF32(uhArr[k]), UbF32(tb[k]), nReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(ulArr[k]), UbF32(mArr[k]), UbF32(tb[k]), nReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void PreWrapFracTric(
    const FastBox& fb, const PreWrapBufs& b, const uint32_t uhArr[3], const uint32_t ulArr[3],
    const uint32_t plArr[3], const uint32_t mArr[3], const uint32_t tb[3], const uint32_t tc[3], uint8_t nReps)
{
    float bh0[3] = {fb.inv[0], fb.inv[1], fb.inv[2]};
    float bl0[3] = {fb.invL[0], fb.invL[1], fb.invL[2]};
    VecMul1x3ScalarW(uhArr, ulArr, b.x, bh0, bl0, b.t0, b.t1, tb, tc, nReps);
    float bh1[3] = {fb.inv[3], fb.inv[4], fb.inv[5]};
    float bl1[3] = {fb.invL[3], fb.invL[4], fb.invL[5]};
    VecMul1x3ScalarW(mArr, plArr, b.y, bh1, bl1, b.t0, b.t1, tb, tc, nReps);
    VecAdd3WInPlace(uhArr, ulArr, mArr, plArr, tc, nReps);
    float bh2[3] = {fb.inv[6], fb.inv[7], fb.inv[8]};
    float bl2[3] = {fb.invL[6], fb.invL[7], fb.invL[8]};
    VecMul1x3ScalarW(mArr, plArr, b.z, bh2, bl2, b.t0, b.t1, tb, tc, nReps);
    VecAdd3WInPlace(uhArr, ulArr, mArr, plArr, tc, nReps);
}

static __aicore__ __attribute__((always_inline)) inline bool PreWrapAnyOverThresh(
    const PreWrapBufs& b, int32_t N, uint8_t nReps, float thresh, bool geMode)
{
    if (geMode) vcmpvs_ge(UbU8(b.cmp0), UbF32(b.t0), thresh, nReps, 1, 1, 8, 8);
    else vcmpvs_gt(UbU8(b.cmp0), UbF32(b.t0), thresh, nReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(N));
    vreducev2(UbU32(b.t1), UbU32(b.t0), UbU32(b.cmp0), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    return (get_rsvd_cnt() > 0u);
}

static __aicore__ __attribute__((always_inline)) inline bool PreWrapRoundAndCheck(
    const FastBox& fb, const PreWrapBufs& b, int32_t N, uint8_t nReps,
    float& outHalfBand48, bool& outHugeWrap)
{
    vabs(UbF32(b.t0), UbF32(b.uh0), nReps, 1, 1, 8, 8);
    vabs(UbF32(b.t1), UbF32(b.uh1), nReps, 1, 1, 8, 8);
    vabs(UbF32(b.t2), UbF32(b.uh2), nReps, 1, 1, 8, 8);
    vmuls(UbF32(b.m0), UbF32(b.uh0), 0.5f, nReps, 1, 1, 8, 8);
    vmuls(UbF32(b.m1), UbF32(b.uh1), 0.5f, nReps, 1, 1, 8, 8);
    vmuls(UbF32(b.m2), UbF32(b.uh2), 0.5f, nReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(UbF32(b.t0), UbF32(b.t0), UbF32(b.t1), nReps, 1, 1, 1, 8, 8, 8);
    vconv_f322f32r(UbF32(b.m0), UbF32(b.m0), nReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(b.m1), UbF32(b.m1), nReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(b.m2), UbF32(b.m2), nReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(UbF32(b.t0), UbF32(b.t0), UbF32(b.t2), nReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(b.m0), UbF32(b.m0), UbF32(b.m0), nReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(b.m1), UbF32(b.m1), UbF32(b.m1), nReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(b.m2), UbF32(b.m2), UbF32(b.m2), nReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    bool bigWrap = PreWrapAnyOverThresh(b, N, nReps, 2048.0f, false);
    outHugeWrap = bigWrap ? PreWrapAnyOverThresh(b, N, nReps, 4194304.0f, true) : false;
    float cScale = fb.condEst * 0.01f;
    if (cScale < 1.0f) cScale = 1.0f;
    outHalfBand48 = bigWrap ? (1e-3f * cScale) : (1e-5f * cScale);
    if (outHalfBand48 > 0.02f) outHalfBand48 = 0.02f;
    return bigWrap;
}

static __aicore__ __attribute__((always_inline)) inline void PreWrapShiftVecRow(
    const uint32_t phArr[3], const uint32_t plArr[3], const uint32_t mSrc[3], const float lv[3],
    const uint32_t ta[3], const uint32_t tb[3], const uint32_t tc[3], uint8_t nReps)
{
    for (int32_t k = 0; k < 3; ++k) {
        float c = 4097.0f * lv[k];
        float lhi = c - (c - lv[k]);
        float llo = lv[k] - lhi;
        vmuls(UbF32(ta[k]), UbF32(mSrc[k]), static_cast<float>(lv[k]), nReps, 1, 1, 8, 8);
        vmuls(UbF32(tb[k]), UbF32(mSrc[k]), lhi, nReps, 1, 1, 8, 8);
        vmuls(UbF32(tc[k]), UbF32(mSrc[k]), llo, nReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(tb[k]), UbF32(tb[k]), UbF32(ta[k]), nReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(tb[k]), UbF32(tb[k]), UbF32(tc[k]), nReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    VecAdd3WInPlace(phArr, plArr, ta, tb, tc, nReps);
}

static __aicore__ __attribute__((always_inline)) inline void PreWrapApplyShifts(
    const FastBox& fb, const PreWrapBufs& b, const uint32_t phArr[3], const uint32_t plArr[3],
    const uint32_t mArr[3], const uint32_t ta[3], const uint32_t tb[3], const uint32_t tc[3],
    uint8_t nReps, bool bigWrap)
{
    if (!bigWrap) {
        if (fb.isOrtho) {
            float lv[3] = {-fb.L[0], -fb.L[4], -fb.L[8]};
            PreWrapShiftVecRow(phArr, plArr, mArr, lv, ta, tb, tc, nReps);
            return;
        }
        for (int32_t r = 0; r < 3; ++r) {
            float lv[3] = {-fb.L[r * 3 + 0], -fb.L[r * 3 + 1], -fb.L[r * 3 + 2]};
            if (lv[0] == 0.0f && lv[1] == 0.0f && lv[2] == 0.0f) continue;
            uint32_t mRep[3] = {mArr[r], mArr[r], mArr[r]};
            PreWrapShiftVecRow(phArr, plArr, mRep, lv, ta, tb, tc, nReps);
        }
        return;
    }
    for (int32_t r = 0; r < 3; ++r) {
        for (int32_t ax = 0; ax < 3; ++ax) {
            float Lv = fb.L[r * 3 + ax];
            if (Lv != 0.0f) {
                VecMulScalarW(b.t4, b.t5, mArr[r], -Lv, 0.0f, b.t0, b.t1, b.t2, b.t3, nReps);
                VecAddW(phArr[ax], plArr[ax], phArr[ax], plArr[ax], b.t4, b.t5, b.t0, b.t1, b.t2, b.t3, nReps);
            }
        }
    }
}

__attribute__((noinline)) __aicore__ inline void PreWrapAtoms48PipeV(
    FastBox& fb, const PreWrapBufs& b, int32_t N, uint8_t nReps,
    float& outHalfBand48, bool& outHugeWrap)
{
    EnsureBoxInvW(fb);
    set_mask_norm();
    ResetMaskAll();
    uint32_t posArr[3] = {b.x, b.y, b.z};
    uint32_t uhArr[3] = {b.uh0, b.uh1, b.uh2};
    uint32_t ulArr[3] = {b.ul0, b.ul1, b.ul2};
    uint32_t phArr[3] = {b.pxh, b.pyh, b.pzh};
    uint32_t plArr[3] = {b.pxl, b.pyl, b.pzl};
    uint32_t mArr[3] = {b.m0, b.m1, b.m2};
    uint32_t ta[3] = {b.t0, b.t1, b.t2};
    uint32_t tb[3] = {b.t3, b.t4, b.t5};
    uint32_t tc[3] = {b.t6, b.t7, b.t8};
    if (fb.isOrtho) PreWrapFracOrtho(fb, posArr, uhArr, ulArr, mArr, ta, tb, tc, nReps);
    else PreWrapFracTric(fb, b, uhArr, ulArr, plArr, mArr, tb, tc, nReps);
    bool bigWrap = PreWrapRoundAndCheck(fb, b, N, nReps, outHalfBand48, outHugeWrap);
    for (int32_t k = 0; k < 3; ++k) {
        vmuls(UbF32(ta[k]), UbF32(mArr[k]), -1.0f, nReps, 1, 1, 8, 8);
        vector_dup(UbF32(tb[k]), 0.0f, nReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    VecAdd3WInPlace(uhArr, ulArr, ta, tb, tc, nReps);
    if (b.pxh != b.x) {
        vadds(UbF32(b.pxh), UbF32(b.x), 0.0f, nReps, 1, 1, 8, 8);
        vadds(UbF32(b.pyh), UbF32(b.y), 0.0f, nReps, 1, 1, 8, 8);
        vadds(UbF32(b.pzh), UbF32(b.z), 0.0f, nReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vector_dup(UbF32(b.pxl), 0.0f, nReps, 1, 1, 8, 8);
    vector_dup(UbF32(b.pyl), 0.0f, nReps, 1, 1, 8, 8);
    vector_dup(UbF32(b.pzl), 0.0f, nReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    PreWrapApplyShifts(fb, b, phArr, plArr, mArr, ta, tb, tc, nReps, bigWrap);
}

}  // namespace neighbor_v5
