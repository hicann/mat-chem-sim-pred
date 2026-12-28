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

namespace NsDirectTile {

__aicore__ inline void TileWrapOrthoShift(
    __ubuf__ float* nA[3], __ubuf__ float* shA[3], __ubuf__ float* seA[3],
    float* Bh, float* Bl, uint8_t repN)
{
    vmuls(shA[0], nA[0], Bh[0], repN, 1U, 1U, 8U, 8U);
    vmuls(seA[0], nA[0], Bl[0], repN, 1U, 1U, 8U, 8U);
    vmuls(shA[1], nA[1], Bh[4], repN, 1U, 1U, 8U, 8U);
    vmuls(seA[1], nA[1], Bl[4], repN, 1U, 1U, 8U, 8U);
    vmuls(shA[2], nA[2], Bh[8], repN, 1U, 1U, 8U, 8U);
    vmuls(seA[2], nA[2], Bl[8], repN, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void TileWrapLowerTriShift(
    uint64_t ubBase, __ubuf__ float* nA[3], __ubuf__ float* shA[3], __ubuf__ float* seA[3],
    float* Bh, float* Bl, uint8_t repN)
{
    __ubuf__ float* t0 = UbPtr<float>(ubBase, WsOff(5));
    __ubuf__ float* t1 = UbPtr<float>(ubBase, WsOff(6));
    __ubuf__ float* t2 = UbPtr<float>(ubBase, WsOff(7));
    __ubuf__ float* t3 = UbPtr<float>(ubBase, WsOff(8));
    __ubuf__ float* t4 = UbPtr<float>(ubBase, WsOff(9));
    __ubuf__ float* t6 = UbPtr<float>(ubBase, WsOff(11));
    __ubuf__ float* t7 = UbPtr<float>(ubBase, WsOff(12));
    __ubuf__ float* t8 = UbPtr<float>(ubBase, WsOff(13));
    __ubuf__ float* t9 = UbPtr<float>(ubBase, WsOff(14));
    __ubuf__ float* t10 = UbPtr<float>(ubBase, WsOff(15));
    __ubuf__ float* u0 = UbPtr<float>(ubBase, WsOff(16));
    __ubuf__ float* u1 = UbPtr<float>(ubBase, WsOff(17));
    __ubuf__ float* u2 = UbPtr<float>(ubBase, WsOff(18));
    __ubuf__ float* u3 = UbPtr<float>(ubBase, WsOff(19));
    VecLowerTriShiftDSMul(nA, shA[2], seA, t6, t7, t0, t1, t2, t3, t4, u3, Bh, Bl, repN);
    VecLowerTriShiftDSAccum(shA, seA, t6, t7, t8, t9, t10, t0, t1, t2, t3, t4, u0, u1, u2, u3, repN);
}

__aicore__ inline void TileWrapGeneralShift(
    uint64_t ubBase, __ubuf__ float* nA[3], __ubuf__ float* shA[3], __ubuf__ float* seA[3],
    float* Bh, float* Bl, uint8_t repN)
{
    __ubuf__ float* w[10] = {
        UbPtr<float>(ubBase, WsOff(5)), UbPtr<float>(ubBase, WsOff(6)),
        UbPtr<float>(ubBase, WsOff(11)), UbPtr<float>(ubBase, WsOff(12)),
        UbPtr<float>(ubBase, WsOff(13)), UbPtr<float>(ubBase, WsOff(14)),
        UbPtr<float>(ubBase, WsOff(15)), UbPtr<float>(ubBase, WsOff(16)),
        UbPtr<float>(ubBase, WsOff(17)), UbPtr<float>(ubBase, WsOff(18))
    };
    VecGeneralShiftDS(nA, shA, seA, w, Bh, Bl, repN);
}

__aicore__ inline void TileWrapCheckPwlAndBrcb(
    uint64_t ubBase, uint32_t strN, uint8_t repN, uint8_t rep3N,
    uint32_t brcbBase, uint8_t brcbReps, BoxMeta& meta)
{
    __ubuf__ float* pwhDst = UbPtr<float>(ubBase, OFF_PWH);
    __ubuf__ float* pwlDst = UbPtr<float>(ubBase, OFF_PWL);
    __ubuf__ float* wDst = UbPtr<float>(ubBase, OFF_W);
    __ubuf__ float* shBase = UbPtr<float>(ubBase, WsOff(3));
    __ubuf__ float* seBase = UbPtr<float>(ubBase, WsOff(4));
    __ubuf__ float* t0 = UbPtr<float>(ubBase, WsOff(5));
    __ubuf__ float* t1 = UbPtr<float>(ubBase, WsOff(6));
    __ubuf__ float* t2 = UbPtr<float>(ubBase, WsOff(7));
    __ubuf__ float* t3 = UbPtr<float>(ubBase, WsOff(8));
    __ubuf__ float* pwhA[3] = {pwhDst, pwhDst + strN, pwhDst + 2U * strN};
    __ubuf__ float* wA[3] = {wDst, wDst + strN, wDst + 2U * strN};

    VecTwoDiff(t0, t1, pwhDst, shBase, t2, t3, rep3N);
    vsub(t1, t1, seBase, rep3N, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    VecFastTwoSum(pwhDst, pwlDst, t0, t1, rep3N);
    VecMatMul3(wA, pwhA, t0, t1, t2, meta.inv32, meta.isOrtho, meta.isUpperZero, repN);
    vabs(t0, pwlDst, rep3N, 1U, 1U, 8U, 8U);
    for (int a = 0; a < 3; ++a) {
        vbrcb(UbPtr<uint32_t>(ubBase, OFF_BRCB_PWH + static_cast<uint32_t>(a) * BRCB_AXIS_BYTES),
              reinterpret_cast<__ubuf__ uint32_t*>(pwhA[a] + brcbBase), 1U, 8U, brcbReps);
        vbrcb(UbPtr<uint32_t>(ubBase, OFF_BRCB_W + static_cast<uint32_t>(a) * BRCB_AXIS_BYTES),
              reinterpret_cast<__ubuf__ uint32_t*>(wA[a] + brcbBase), 1U, 8U, brcbReps);
    }
    pipe_barrier(PIPE_V);
    float tinyZero = 1e-30f;
    float bigPwl = 1.5e-6f * ((meta.maxB > 1.0f) ? meta.maxB : 1.0f);
    vcmpvs_ge(UbPtr<uint8_t>(ubBase, OFF_AUX_MASK), t0, tinyZero, rep3N, 1U, 1U, 8U, 8U);
    vcmpvs_ge(UbPtr<uint8_t>(ubBase, OFF_AUX_MASK2), t0, bigPwl, rep3N, 1U, 1U, 8U, 8U);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    __ubuf__ uint64_t* mLo64 = UbPtr<uint64_t>(ubBase, OFF_AUX_MASK);
    __ubuf__ uint64_t* mBig64 = UbPtr<uint64_t>(ubBase, OFF_AUX_MASK2);
    uint64_t anyLo = 0ULL, anyBigLo = 0ULL;
    for (uint32_t k = 0U; k < static_cast<uint32_t>(rep3N); ++k) {
        anyLo |= mLo64[k];
        anyBigLo |= mBig64[k];
    }
    meta.pwlAllZero = (anyLo == 0ULL);
    if (anyBigLo != 0ULL) {
        meta.batchForceDS = true;
    }
}

static __aicore__ __attribute__((noinline)) void PrepareBatchWrap(
    uint64_t ubBase, int32_t N_pad, uint8_t repN, uint32_t brcbBase, uint8_t brcbReps, BoxMeta* pMeta)
{
    BoxMeta& meta = *pMeta;
    float Bh[9], Bl[9];
    for (int k = 0; k < 9; ++k) {
        SplitScalarF32(meta.B[k], Bh[k], Bl[k]);
    }
    const uint8_t rep3N = static_cast<uint8_t>(repN * 3U);
    const uint32_t strN = static_cast<uint32_t>(N_pad);
    __ubuf__ float* nBase = UbPtr<float>(ubBase, WsOff(2));
    __ubuf__ float* shBase = UbPtr<float>(ubBase, WsOff(3));
    __ubuf__ float* seBase = UbPtr<float>(ubBase, WsOff(4));
    __ubuf__ float* nA[3] = {nBase, nBase + strN, nBase + 2U * strN};
    __ubuf__ float* shA[3] = {shBase, shBase + strN, shBase + 2U * strN};
    __ubuf__ float* seA[3] = {seBase, seBase + strN, seBase + 2U * strN};

    vconv_f322f32r(nBase, UbPtr<float>(ubBase, OFF_W), rep3N, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    if (meta.isOrtho) {
        TileWrapOrthoShift(nA, shA, seA, Bh, Bl, repN);
    } else if (meta.isUpperZero) {
        TileWrapLowerTriShift(ubBase, nA, shA, seA, Bh, Bl, repN);
    } else {
        TileWrapGeneralShift(ubBase, nA, shA, seA, Bh, Bl, repN);
    }
    TileWrapCheckPwlAndBrcb(ubBase, strN, repN, rep3N, brcbBase, brcbReps, meta);
}

__aicore__ inline void TileInitBatchConstants(uint64_t ubBase, int32_t N, int32_t N_pad)
{
    set_mask_count();
    set_vector_mask(0ULL, 8ULL);
    vector_dup(UbPtr<float>(ubBase, OFF_CONST_NINF), -__builtin_inff(), 1U, 1U, 1U, 8U, 8U);
    vector_dup(UbPtr<int32_t>(ubBase, OFF_CONST_M1), static_cast<int32_t>(-1), 1U, 1U, 1U, 8U, 8U);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    __ubuf__ uint64_t* ms1 = UbPtr<uint64_t>(ubBase, OFF_MASK_SHIFT1);
    ms1[0] = 0xFFFFFFFFFFFFFFFEULL;
    ms1[1] = 0xFFFFFFFFFFFFFFFFULL;
    InitDeintAndRampBase(ubBase, OFF_MASK_DEINT, OFF_IDX_RAMP, N > 64);
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    BuildIdxRampVec(ubBase, OFF_IDX_RAMP, N_pad > 64);
}

__aicore__ inline void TileLoadBoxMeta(uint64_t ubBase, BoxMeta& meta)
{
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    __ubuf__ float* pBox = UbPtr<float>(ubBase, OFF_BOX);
    float maxB = 0.0f;
    for (int k = 0; k < 9; ++k) {
        float v = pBox[k];
        meta.B[k] = v;
        float av = (v < 0.0f) ? -v : v;
        if (av > maxB) { maxB = av; }
    }
    meta.maxB = maxB;
    meta.isUpperZero = (meta.B[1] == 0.0f && meta.B[2] == 0.0f && meta.B[5] == 0.0f);
    meta.isOrtho = meta.isUpperZero && (meta.B[3] == 0.0f && meta.B[6] == 0.0f && meta.B[7] == 0.0f);
    if (meta.isUpperZero) {
        ComputeLowerTriInv3(meta.B, meta.inv32);
    } else {
        ComputeGeneralInv3(meta.B, meta.inv32);
    }
}

__aicore__ inline void TileComputeSpanBounds(uint64_t ubBase, const BoxMeta& meta, float& maxSpan, float& maxAbsF)
{
    __ubuf__ float* pRed = UbPtr<float>(ubBase, OFF_REDUCE_TMP);
    maxSpan = 0.0f; maxAbsF = 0.0f;
    for (int a = 0; a < 3; ++a) {
        float fMax = pRed[a], fMin = pRed[8 + a];
        float invA = (meta.inv32[a * 4] < 0.0f) ? -meta.inv32[a * 4] : meta.inv32[a * 4];
        float scale = meta.isOrtho ? invA : 1.0f;
        float sp = (fMax - fMin) * scale;
        if (sp > maxSpan) { maxSpan = sp; }
        float aMax = ((fMax < 0.0f) ? -fMax : fMax) * scale;
        float aMin = ((fMin < 0.0f) ? -fMin : fMin) * scale;
        if (aMax > maxAbsF) { maxAbsF = aMax; }
        if (aMin > maxAbsF) { maxAbsF = aMin; }
    }
}

__aicore__ inline void TileFinalizeSpanMeta(
    uint64_t ubBase, int32_t N_pad, uint8_t repN, uint32_t brcbBase, uint8_t brcbReps,
    float r_cut, BoxMeta& meta)
{
    float maxSpan = 0.0f, maxAbsF = 0.0f;
    TileComputeSpanBounds(ubBase, meta, maxSpan, maxAbsF);
    const bool noWrap = (maxSpan < 0.495f && maxAbsF < 64.0f);
    float eps_d = noWrap ? (1e-5f * r_cut) : (4e-6f * meta.maxB);
    float minEps = noWrap ? 2e-5f : 1e-4f;
    if (eps_d < minEps) { eps_d = minEps; }
    float r_hi = r_cut + eps_d, r_lo = (r_cut > eps_d) ? (r_cut - eps_d) : 0.0f;
    meta.r_hi2 = r_hi * r_hi; meta.r_lo2 = r_lo * r_lo;
    float tie_eps = noWrap ? (1.5e-6f * r_cut) : ((meta.maxB > 80.0f) ? 2e-5f : (2e-6f * meta.maxB));
    float minTie = noWrap ? 5e-6f : 8e-6f;
    if (tie_eps < minTie) { tie_eps = minTie; }
    meta.tie_d2_eps = 2.0f * r_hi * tie_eps;
    meta.noWrap = noWrap;
    if (noWrap) { meta.pwlAllZero = true; meta.batchForceDS = (r_cut > 1e11f); return; }
    const uint32_t strN = static_cast<uint32_t>(N_pad);
    __ubuf__ float* pwhDst = UbPtr<float>(ubBase, OFF_PWH), *wDst = UbPtr<float>(ubBase, OFF_W);
    __ubuf__ float* pwhA[3] = {pwhDst, pwhDst + strN, pwhDst + 2U * strN};
    __ubuf__ float* wA[3] = {wDst, wDst + strN, wDst + 2U * strN};
    if (meta.isOrtho) { VecMatMul3(wA, pwhA, nullptr, nullptr, nullptr, meta.inv32, true, true, repN); }
    if (maxSpan < 1.98f && maxAbsF < 2.0f) {
        meta.pwlAllZero = true; meta.batchForceDS = (r_cut > 1e11f);
        for (int a = 0; a < 3; ++a) {
            vbrcb(UbPtr<uint32_t>(ubBase, OFF_BRCB_W + static_cast<uint32_t>(a) * BRCB_AXIS_BYTES),
                  reinterpret_cast<__ubuf__ uint32_t*>(wA[a] + brcbBase), 1U, 8U, brcbReps);
        }
        pipe_barrier(PIPE_V);
        return;
    }
    meta.batchForceDS = (!meta.isOrtho && maxAbsF >= 4096.0f) || (r_cut > 1e11f);
    PrepareBatchWrap(ubBase, N_pad, repN, brcbBase, brcbReps, &meta);
}

__aicore__ inline void TileReduceSpan(
    uint64_t ubBase, int32_t N_pad, uint8_t repN, uint64_t validMask1, BoxMeta& meta)
{
    const uint32_t strN = static_cast<uint32_t>(N_pad);
    __ubuf__ float* pwhDst = UbPtr<float>(ubBase, OFF_PWH), *wDst = UbPtr<float>(ubBase, OFF_W);
    __ubuf__ float* pwhA[3] = {pwhDst, pwhDst + strN, pwhDst + 2U * strN};
    __ubuf__ float* wA[3] = {wDst, wDst + strN, wDst + 2U * strN};
    __ubuf__ float* redSrc = pwhDst;
    if (!meta.isOrtho) {
        VecMatMul3(wA, pwhA, UbPtr<float>(ubBase, WsOff(5)), UbPtr<float>(ubBase, WsOff(6)),
                   UbPtr<float>(ubBase, WsOff(7)), meta.inv32, false, meta.isUpperZero, repN);
        redSrc = wDst;
    }
    __ubuf__ float* pRed = UbPtr<float>(ubBase, OFF_REDUCE_TMP);
    vcmax(pRed, redSrc, 3U, 1U, 1U, 16U, Order_t::ONLY_VALUE);
    vcmin(pRed + 8, redSrc, 3U, 1U, 1U, 16U, Order_t::ONLY_VALUE);
    set_vector_mask(0ULL, validMask1);
    vcmax(pRed + 16, redSrc + 64, 3U, 1U, 1U, 16U, Order_t::ONLY_VALUE);
    vcmin(pRed + 24, redSrc + 64, 3U, 1U, 1U, 16U, Order_t::ONLY_VALUE);
    set_vector_mask(0ULL, 0xFFULL); pipe_barrier(PIPE_V);
    vmax(pRed, pRed, pRed + 16, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmin(pRed + 8, pRed + 8, pRed + 24, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    set_vector_mask(~0ULL, ~0ULL);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
}

__aicore__ inline void PrepareBatch(
    uint64_t ubBase, __gm__ float* posGmB, __gm__ float* boxGmB,
    int32_t N, int32_t N_pad, uint8_t repN, uint64_t validMask1,
    uint32_t brcbBase, uint8_t brcbReps, float r_cut, bool firstBatch, BoxMeta& meta)
{
    LoadGmToUb(UbPtr<void>(ubBase, OFF_BOX), reinterpret_cast<__gm__ void*>(boxGmB), 36U);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    LoadGmToUb(UbPtr<void>(ubBase, OFF_POS_RAW), reinterpret_cast<__gm__ void*>(posGmB),
               static_cast<uint32_t>(N * 12));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    if (firstBatch) { TileInitBatchConstants(ubBase, N, N_pad); }
    TileLoadBoxMeta(ubBase, meta);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    const uint32_t strN = static_cast<uint32_t>(N_pad);
    __ubuf__ float* pwhDst = UbPtr<float>(ubBase, OFF_PWH);
    __ubuf__ float* pwhA[3] = {pwhDst, pwhDst + strN, pwhDst + 2U * strN};
    if (N < N_pad) { vector_dup(pwhDst, 0.0f, static_cast<uint8_t>(repN * 3U), 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V); }
    set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(N * 3));
    CompactB32(pwhA[0], UbPtr<void>(ubBase, OFF_POS_RAW), UbPtr<uint32_t>(ubBase, OFF_MASK_DEINT + 0U));
    CompactB32(pwhA[1], UbPtr<void>(ubBase, OFF_POS_RAW), UbPtr<uint32_t>(ubBase, OFF_MASK_DEINT + 64U));
    CompactB32(pwhA[2], UbPtr<void>(ubBase, OFF_POS_RAW), UbPtr<uint32_t>(ubBase, OFF_MASK_DEINT + 128U));
    set_mask_norm(); set_vector_mask(~0ULL, ~0ULL); pipe_barrier(PIPE_V);
    for (int a = 0; a < 3; ++a) {
        vbrcb(UbPtr<uint32_t>(ubBase, OFF_BRCB_PWH + static_cast<uint32_t>(a) * BRCB_AXIS_BYTES),
              reinterpret_cast<__ubuf__ uint32_t*>(pwhA[a] + brcbBase), 1U, 8U, brcbReps);
    }
    TileReduceSpan(ubBase, N_pad, repN, validMask1, meta);
    TileFinalizeSpanMeta(ubBase, N_pad, repN, brcbBase, brcbReps, r_cut, meta);
}

} // namespace NsDirectTile
