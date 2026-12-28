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

struct WrappedRefineBufs {
    uint32_t pxh, pyh, pzh;
    uint32_t pxl, pyl, pzl;
    uint32_t uh0, uh1, uh2;
    uint32_t ul0, ul1, ul2;
    uint32_t fI, fJ;
    uint32_t fNegD, fOutI;
    uint32_t fK0, fK1, fK2;
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11;
    uint32_t sortA, sortB;
    uint32_t cmp0, cmp1;
};

struct FlatRefineBufs {
    uint32_t fXi, fYi, fZi;
    uint32_t fXj, fYj, fZj;
    uint32_t fK0, fK1, fK2;
    uint32_t fIdx;
    uint32_t fNegD, fOutI;
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11;
    uint32_t sortA, sortB;
    uint32_t cmp0, cmp1;
};

struct Refine48WorkRegs {
    uint32_t dvh[3];
    uint32_t dve[3];
    uint32_t kArr[3];
    uint32_t tmpA[3];
    uint32_t tmpB[3];
    uint32_t p[3];
};

static __aicore__ __attribute__((always_inline)) inline void Refine48TwoSub3(
    const uint32_t dstH[3], const uint32_t dstE[3],
    const uint32_t aVec[3], const uint32_t bVec[3],
    const uint32_t p[3], const uint32_t bTmp[3], uint8_t sReps)
{
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(dstH[k]), UbF32(aVec[k]), UbF32(bVec[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(p[k]), UbF32(dstH[k]), UbF32(aVec[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(dstE[k]), UbF32(dstH[k]), UbF32(p[k]), sReps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(bTmp[k]), UbF32(bVec[k]), UbF32(p[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(dstE[k]), UbF32(aVec[k]), UbF32(dstE[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(dstE[k]), UbF32(dstE[k]), UbF32(bTmp[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void Refine48ApplyOrthoShift(
    const FastBox& fb, const Refine48WorkRegs& r, uint8_t sReps)
{
    vmuls(UbF32(r.tmpA[0]), UbF32(r.kArr[0]), -fb.L[0], sReps, 1, 1, 8, 8);
    vmuls(UbF32(r.tmpA[1]), UbF32(r.kArr[1]), -fb.L[4], sReps, 1, 1, 8, 8);
    vmuls(UbF32(r.tmpA[2]), UbF32(r.kArr[2]), -fb.L[8], sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(r.tmpB[k]), UbF32(r.dvh[k]), UbF32(r.tmpA[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(r.p[k]), UbF32(r.tmpB[k]), UbF32(r.dvh[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) {
        vsub(UbF32(r.tmpA[k]), UbF32(r.tmpA[k]), UbF32(r.p[k]), sReps, 1, 1, 1, 8, 8, 8);
        vsub(UbF32(r.p[k]), UbF32(r.tmpB[k]), UbF32(r.p[k]), sReps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(r.dvh[k]), UbF32(r.dvh[k]), UbF32(r.p[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(r.dvh[k]), UbF32(r.dvh[k]), UbF32(r.tmpA[k]), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(r.dve[k]), UbF32(r.dve[k]), UbF32(r.dvh[k]), sReps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vadds(UbF32(r.dvh[k]), UbF32(r.tmpB[k]), 0.0f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void Refine48ApplyTricShiftRow(
    const Refine48WorkRegs& r, uint32_t kOff, const float lv[3], uint8_t sReps)
{
    for (int32_t k = 0; k < 3; ++k) {
        if (lv[k] != 0.0f) vmuls(UbF32(r.tmpA[k]), UbF32(kOff), -lv[k], sReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) {
        if (lv[k] != 0.0f) vadd(UbF32(r.tmpB[k]), UbF32(r.dvh[k]), UbF32(r.tmpA[k]), sReps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) {
        if (lv[k] != 0.0f) vsub(UbF32(r.p[k]), UbF32(r.tmpB[k]), UbF32(r.dvh[k]), sReps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) {
        if (lv[k] != 0.0f) {
            vsub(UbF32(r.tmpA[k]), UbF32(r.tmpA[k]), UbF32(r.p[k]), sReps, 1, 1, 1, 8, 8, 8);
            vsub(UbF32(r.p[k]), UbF32(r.tmpB[k]), UbF32(r.p[k]), sReps, 1, 1, 1, 8, 8, 8);
        }
    }
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) {
        if (lv[k] != 0.0f) vsub(UbF32(r.dvh[k]), UbF32(r.dvh[k]), UbF32(r.p[k]), sReps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) {
        if (lv[k] != 0.0f) vadd(UbF32(r.dvh[k]), UbF32(r.dvh[k]), UbF32(r.tmpA[k]), sReps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) {
        if (lv[k] != 0.0f) {
            vadd(UbF32(r.dve[k]), UbF32(r.dve[k]), UbF32(r.dvh[k]), sReps, 1, 1, 1, 8, 8, 8);
            vadds(UbF32(r.dvh[k]), UbF32(r.tmpB[k]), 0.0f, sReps, 1, 1, 8, 8);
        }
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void Refine48ApplyShifts(
    const FastBox& fb, const Refine48WorkRegs& r, uint8_t sReps)
{
    if (fb.isOrtho) {
        Refine48ApplyOrthoShift(fb, r, sReps);
        return;
    }
    for (int32_t row = 0; row < 3; ++row) {
        float lv[3] = {fb.L[row * 3 + 0], fb.L[row * 3 + 1], fb.L[row * 3 + 2]};
        if (lv[0] == 0.0f && lv[1] == 0.0f && lv[2] == 0.0f) continue;
        Refine48ApplyTricShiftRow(r, r.kArr[row], lv, sReps);
    }
}

static __aicore__ __attribute__((always_inline)) inline uint32_t Refine48CountFlagged(
    uint32_t tmpOutOff, uint32_t srcOff, uint32_t cmpFlagOff, int32_t M)
{
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(M));
    vreducev2(UbU32(tmpOutOff), UbU32(srcOff), UbU32(cmpFlagOff), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    return get_rsvd_cnt();
}

}  // namespace neighbor_v5
