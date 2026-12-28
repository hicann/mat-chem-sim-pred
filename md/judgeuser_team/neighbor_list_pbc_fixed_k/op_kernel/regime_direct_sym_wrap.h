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

namespace NsDirectSym {

__aicore__ inline void SymWrapOrthoShift(
    __ubuf__ float* nA[3], __ubuf__ float* shA[3], __ubuf__ float* seA[3],
    float* Bh, float* Bl, uint8_t repN)
{
    float bh0 = Bh[0], bl0 = Bl[0];
    float bh4 = Bh[4], bl4 = Bl[4];
    float bh8 = Bh[8], bl8 = Bl[8];
    vmuls(shA[0], nA[0], bh0, repN, 1U, 1U, 8U, 8U);
    vmuls(seA[0], nA[0], bl0, repN, 1U, 1U, 8U, 8U);
    vmuls(shA[1], nA[1], bh4, repN, 1U, 1U, 8U, 8U);
    vmuls(seA[1], nA[1], bl4, repN, 1U, 1U, 8U, 8U);
    vmuls(shA[2], nA[2], bh8, repN, 1U, 1U, 8U, 8U);
    vmuls(seA[2], nA[2], bl8, repN, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void SymWrapLowerTriShift(
    uint64_t ubBase, uint32_t scratchOff, uint32_t scratchStride, uint32_t strN,
    __ubuf__ float* nA[3], __ubuf__ float* shA[3], __ubuf__ float* seA[3],
    float* Bh, float* Bl, uint8_t repN)
{
    __ubuf__ float* t0 = UbPtr<float>(ubBase, scratchOff + 5U * scratchStride);
    __ubuf__ float* t1 = UbPtr<float>(ubBase, scratchOff + 6U * scratchStride);
    __ubuf__ float* t2 = UbPtr<float>(ubBase, scratchOff + 7U * scratchStride);
    __ubuf__ float* t3 = UbPtr<float>(ubBase, scratchOff + 8U * scratchStride);
    __ubuf__ float* t4 = UbPtr<float>(ubBase, scratchOff + 9U * scratchStride);
    __ubuf__ float* q00 = UbPtr<float>(ubBase, scratchOff + 10U * scratchStride);
    __ubuf__ float* q11 = q00 + strN;
    __ubuf__ float* q8 = q11 + strN;
    __ubuf__ float* q9 = t0 + strN;
    __ubuf__ float* q10 = t1 + strN;
    __ubuf__ float* u0 = t2 + strN;
    __ubuf__ float* u1 = t3 + strN;
    __ubuf__ float* u2 = t4 + strN;
    __ubuf__ float* u3 = t0 + 2U * strN;
    VecLowerTriShiftDSMul(nA, shA[2], seA, q00, q11, t0, t1, t2, t3, t4, u3, Bh, Bl, repN);
    VecLowerTriShiftDSAccum(shA, seA, q00, q11, q8, q9, q10, t0, t1, t2, t3, t4, u0, u1, u2, u3, repN);
}

static __aicore__ __attribute__((noinline)) void ComputeGeneralShiftPhase0(
    uint64_t ubBase, uint32_t scratchOff, uint32_t scratchStride,
    uint32_t strN, uint8_t repN, float* Bh, float* Bl)
{
    __ubuf__ float* nBase = UbPtr<float>(ubBase, scratchOff + 2U * scratchStride);
    __ubuf__ float* shBase = UbPtr<float>(ubBase, scratchOff + 3U * scratchStride);
    __ubuf__ float* seBase = UbPtr<float>(ubBase, scratchOff + 4U * scratchStride);
    __ubuf__ float* t0 = UbPtr<float>(ubBase, scratchOff + 5U * scratchStride);
    __ubuf__ float* t1 = UbPtr<float>(ubBase, scratchOff + 6U * scratchStride);
    __ubuf__ float* t2 = UbPtr<float>(ubBase, scratchOff + 7U * scratchStride);
    __ubuf__ float* t3 = UbPtr<float>(ubBase, scratchOff + 8U * scratchStride);
    __ubuf__ float* t4 = UbPtr<float>(ubBase, scratchOff + 9U * scratchStride);
    __ubuf__ float* nA[3] = {nBase, nBase + strN, nBase + 2U * strN};
    __ubuf__ float* shA[3] = {shBase, shBase + strN, shBase + 2U * strN};
    __ubuf__ float* seA[3] = {seBase, seBase + strN, seBase + 2U * strN};
    __ubuf__ float* w[10] = {t0, t1, t2, t2 + strN, t2 + 2U * strN, t3, t3 + strN, t3 + 2U * strN, t4, t4 + strN};
    VecGeneralShiftDS(nA, shA, seA, w, Bh, Bl, repN);
}

__aicore__ inline void SymWrapFinishPwlAndBrcb(
    uint64_t ubBase, uint32_t scratchOff, uint32_t scratchStride,
    uint32_t strN, uint8_t rep3N, uint64_t brcPack, BoxMeta& meta)
{
    const uint32_t brcPwhOff = static_cast<uint32_t>(brcPack & 0xFFFFFFFFULL);
    const uint32_t brcbBase = static_cast<uint32_t>((brcPack >> 32U) & 0xFFFFULL);
    const uint8_t brcbReps = static_cast<uint8_t>(brcPack >> 48U);
    __ubuf__ float* pwhDst = UbPtr<float>(ubBase, H_PWH);
    __ubuf__ float* pwlDst = UbPtr<float>(ubBase, H_PWL);
    __ubuf__ float* shBase = UbPtr<float>(ubBase, scratchOff + 3U * scratchStride);
    __ubuf__ float* seBase = UbPtr<float>(ubBase, scratchOff + 4U * scratchStride);
    __ubuf__ float* t0 = UbPtr<float>(ubBase, scratchOff + 5U * scratchStride);
    __ubuf__ float* t1 = UbPtr<float>(ubBase, scratchOff + 6U * scratchStride);
    __ubuf__ float* t2 = UbPtr<float>(ubBase, scratchOff + 7U * scratchStride);
    __ubuf__ float* t3 = UbPtr<float>(ubBase, scratchOff + 8U * scratchStride);

    VecTwoDiff(t0, t1, pwhDst, shBase, t2, t3, rep3N);
    vsub(t1, t1, seBase, rep3N, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    VecFastTwoSum(pwhDst, pwlDst, t0, t1, rep3N);
    vabs(t0, pwlDst, rep3N, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    float tinyZero = 1e-30f;
    vcmpvs_ge(UbPtr<uint8_t>(ubBase, H_MASK0), t0, tinyZero, rep3N, 1U, 1U, 8U, 8U);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    if (brcPwhOff != 0U) {
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            vbrcb(UbPtr<uint32_t>(ubBase, brcPwhOff + static_cast<uint32_t>(a) * 1024U),
                  reinterpret_cast<__ubuf__ uint32_t*>(pwhDst + static_cast<uint32_t>(a) * strN + brcbBase),
                  1U, 8U, brcbReps);
        }
    }
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    __ubuf__ uint64_t* mLo64 = UbPtr<uint64_t>(ubBase, H_MASK0);
    uint64_t anyLo = 0ULL;
    for (uint32_t k = 0U; k < static_cast<uint32_t>(rep3N); ++k) {
        anyLo |= mLo64[k];
    }
    meta.pwlAllZero = (anyLo == 0ULL);
    if (brcPwhOff != 0U) {
        pipe_barrier(PIPE_V);
    }
}

static __aicore__ __attribute__((noinline)) void PrepareBatchWrapCold(
    uint64_t ubBase, uint32_t scratchOff, uint32_t N_pad, uint64_t brcPack, BoxMeta* pMeta)
{
    BoxMeta& meta = *pMeta;
    const uint8_t repN = static_cast<uint8_t>(N_pad >> 6U);
    const uint8_t rep3N = static_cast<uint8_t>(repN * 3U);
    constexpr uint32_t scratchStride = 2048U;
    __ubuf__ float* pwhDst = UbPtr<float>(ubBase, H_PWH);
    __ubuf__ float* fBase = UbPtr<float>(ubBase, scratchOff + 1U * scratchStride);
    __ubuf__ float* nBase = UbPtr<float>(ubBase, scratchOff + 2U * scratchStride);
    __ubuf__ float* shBase = UbPtr<float>(ubBase, scratchOff + 3U * scratchStride);
    __ubuf__ float* seBase = UbPtr<float>(ubBase, scratchOff + 4U * scratchStride);
    __ubuf__ float* t0 = UbPtr<float>(ubBase, scratchOff + 5U * scratchStride);
    __ubuf__ float* nA[3] = {nBase, nBase + N_pad, nBase + 2U * N_pad};
    __ubuf__ float* shA[3] = {shBase, shBase + N_pad, shBase + 2U * N_pad};
    __ubuf__ float* seA[3] = {seBase, seBase + N_pad, seBase + 2U * N_pad};

    if (meta.isOrtho) {
        VecMatMul3(fBase, pwhDst, t0, N_pad, meta.inv32, true, true, repN);
    }
    float Bh[9], Bl[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        SplitScalarF32(meta.B[k], Bh[k], Bl[k]);
    }
    vconv_f322f32r(nBase, fBase, rep3N, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    if (meta.isOrtho) {
        SymWrapOrthoShift(nA, shA, seA, Bh, Bl, repN);
    } else if (meta.isLowerTri) {
        SymWrapLowerTriShift(ubBase, scratchOff, scratchStride, N_pad, nA, shA, seA, Bh, Bl, repN);
    } else {
        ComputeGeneralShiftPhase0(ubBase, scratchOff, scratchStride, N_pad, repN, Bh, Bl);
    }
    SymWrapFinishPwlAndBrcb(ubBase, scratchOff, scratchStride, N_pad, rep3N, brcPack, meta);
}

__aicore__ inline void Stage1WrappedPbcInline(
    uint64_t ubBase, BoxMeta& meta, uint32_t arenaOff, uint32_t grpStride,
    uint32_t e0Off, uint32_t maskOutOff, uint32_t repsU)
{
    const uint8_t reps = static_cast<uint8_t>(repsU);
    const uint8_t rep3 = static_cast<uint8_t>(reps * 3U);
    const uint32_t strF = repsU * 64U;
    __ubuf__ float* G0 = UbPtr<float>(ubBase, arenaOff + 0U * grpStride);
    __ubuf__ float* G1 = UbPtr<float>(ubBase, arenaOff + 1U * grpStride);
    __ubuf__ float* G2 = UbPtr<float>(ubBase, arenaOff + 2U * grpStride);
    __ubuf__ float* G3 = UbPtr<float>(ubBase, arenaOff + 3U * grpStride);
    __ubuf__ float* E0 = UbPtr<float>(ubBase, e0Off);

    VecMatMul3(G1, G0, G3, strF, meta.inv32, meta.isOrtho, meta.isLowerTri, reps);
    vconv_f322f32r(G2, G1, rep3, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    if (meta.gMask != 0U) {
        const uint8_t gm = meta.gMask;
        bool hasAcc = false;
        for (uint32_t a = 0U; a < 3U; ++a) {
            if (((gm >> a) & 1U) == 0U) {
                continue;
            }
            __ubuf__ float* dstA = hasAcc ? G3 : E0;
            vsub(dstA, G1 + a * strF, G2 + a * strF, reps, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vabs(dstA, dstA, reps, 1U, 1U, 8U, 8U);
            pipe_barrier(PIPE_V);
            if (hasAcc) {
                vmax(E0, E0, G3, reps, 1U, 1U, 1U, 8U, 8U, 8U);
                pipe_barrier(PIPE_V);
            }
            hasAcc = true;
        }
        float halfLim = 0.49998f;
        vcmpvs_ge(UbPtr<uint8_t>(ubBase, maskOutOff), E0, halfLim, reps, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }
    VecMatMul3(G1, G2, G3, strF, meta.B, meta.isOrtho, meta.isLowerTri, reps);
    vsub(G0, G0, G1, rep3, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

} // namespace NsDirectSym
