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

static __aicore__ __attribute__((always_inline)) inline void MedAllPairsInitStaticTables(
    int32_t N, int32_t nPad)
{
    using namespace med_ub;
    set_mask_norm();
    ResetMaskAll();
    vector_dup(UbI32(UB_EXP_MASK), 0x7f800000, 1, 1, 1, 8, 8);
    vector_dup(UbI32(M_EVEN), 0x55555555, 2, 1, 1, 8, 8);
    vector_dup(UbI32(M_ODD), static_cast<int32_t>(0xAAAAAAAAu), 2, 1, 1, 8, 8);
    vector_dup(UbF32(POSINF), PosInfF(), 1, 1, 1, 8, 8);
    vector_dup(UbF32(NEGINF), NegInfF(), 1, 1, 1, 8, 8);
    vector_dup(UbI32(NEG1), -1, 1, 1, 1, 8, 8);
    __ubuf__ uint64_t* pSh = UbU64(SHIFT1);
    pSh[0] = 0xFFFFFFFFFFFFFFFEULL;
    for (int32_t k = 1; k < 16; ++k) pSh[k] = 0xFFFFFFFFFFFFFFFFULL;
    __ubuf__ uint64_t* ms = UbU64(UB_M_SHIFT1);
    ms[0] = 0xFFFFFFFFFFFFFFFEULL;
    ms[1] = 0xFFFFFFFFFFFFFFFFULL;
    ms[2] = 0xFFFFFFFFFFFFFFFFULL;
    ms[3] = 0xFFFFFFFFFFFFFFFFULL;
    BuildStride3Masks(M0, M1, M2, N);
    BuildIotaI32AndF32(IDX_I32, 0xFFFFFFFFu, nPad);
}

static __aicore__ __attribute__((always_inline)) inline bool MedAllPairsTryOrthoPreWrap(
    const FastBox& fb, int32_t nPad, uint8_t nReps)
{
    using namespace med_ub;
    float l0h, l0l, l4h, l4l, l8h, l8l;
    Split12F(-2.0f * fb.L[0], l0h, l0l);
    Split12F(-2.0f * fb.L[4], l4h, l4l);
    Split12F(-2.0f * fb.L[8], l8h, l8l);
    if (l0l != 0.0f || l4l != 0.0f || l8l != 0.0f) return false;
    vcmpvs_gt(UbU8(CMP0), UbF32(T0), 2048.0f, nReps, 1, 1, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    uint64_t uHuge = 0ULL;
    for (int32_t w = 0; w < (nPad >> 6); ++w) uHuge |= UbU64(CMP0)[w];
    if (uHuge != 0ULL) return false;
    vmuls(UbF32(T3), UbF32(PXH), fb.inv[0] * 0.5f, nReps, 1, 1, 8, 8);
    vmuls(UbF32(T4), UbF32(PYH), fb.inv[4] * 0.5f, nReps, 1, 1, 8, 8);
    vmuls(UbF32(T5), UbF32(PZH), fb.inv[8] * 0.5f, nReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f32r(UbF32(T3), UbF32(T3), nReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(T4), UbF32(T4), nReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(T5), UbF32(T5), nReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vaxpy(UbF32(PXH), UbF32(T3), l0h, nReps, 1, 1, 8, 8);
    vaxpy(UbF32(PYH), UbF32(T4), l4h, nReps, 1, 1, 8, 8);
    vaxpy(UbF32(PZH), UbF32(T5), l8h, nReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32(NPXH), UbF32(PXH), -1.0f, nReps, 1, 1, 8, 8);
    vmuls(UbF32(NPYH), UbF32(PYH), -1.0f, nReps, 1, 1, 8, 8);
    vmuls(UbF32(NPZH), UbF32(PZH), -1.0f, nReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    return true;
}

static __aicore__ __attribute__((always_inline)) inline bool MedAllPairsPrepFastOob(
    const FastBox& fb, int32_t nPad, uint8_t nReps)
{
    using namespace med_ub;
    if (fb.isOrtho) {
        vmuls(UbF32(T0), UbF32(PXH), static_cast<float>(fb.inv[0]), nReps, 1, 1, 8, 8);
        vmuls(UbF32(T1), UbF32(PYH), static_cast<float>(fb.inv[4]), nReps, 1, 1, 8, 8);
        vmuls(UbF32(T2), UbF32(PZH), static_cast<float>(fb.inv[8]), nReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vabs(UbF32(T0), UbF32(T0), nReps, 1, 1, 8, 8);
        vabs(UbF32(T1), UbF32(T1), nReps, 1, 1, 8, 8);
        vabs(UbF32(T2), UbF32(T2), nReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        ComputeTricFracPipeV(fb, PXH, PYH, PZH, UH0, UH1, UH2, nReps);
        vabs(UbF32(T0), UbF32(UH0), nReps, 1, 1, 8, 8);
        vabs(UbF32(T1), UbF32(UH1), nReps, 1, 1, 8, 8);
        vabs(UbF32(T2), UbF32(UH2), nReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vmax(UbF32(T0), UbF32(T0), UbF32(T1), nReps, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32(NPXH), UbF32(PXH), -1.0f, nReps, 1, 1, 8, 8);
    vmuls(UbF32(NPYH), UbF32(PYH), -1.0f, nReps, 1, 1, 8, 8);
    vmuls(UbF32(NPZH), UbF32(PZH), -1.0f, nReps, 1, 1, 8, 8);
    if (!fb.isOrtho) {
        vmuls(UbF32(NUH0), UbF32(UH0), -1.0f, nReps, 1, 1, 8, 8);
        vmuls(UbF32(NUH1), UbF32(UH1), -1.0f, nReps, 1, 1, 8, 8);
        vmuls(UbF32(NUH2), UbF32(UH2), -1.0f, nReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vmax(UbF32(T0), UbF32(T0), UbF32(T2), nReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_gt(UbU8(CMP0), UbF32(T0), 1.05f, nReps, 1, 1, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    uint64_t uOob = 0ULL;
    for (int32_t w = 0; w < (nPad >> 6); ++w) uOob |= UbU64(CMP0)[w];
    if (uOob != 0ULL && fb.isOrtho && MedAllPairsTryOrthoPreWrap(fb, nPad, nReps)) {
        uOob = 0ULL;
    }
    return (uOob == 0ULL);
}

static __aicore__ __attribute__((always_inline)) inline void MedAllPairsFallbackTric48(
    FastBox& fb, GM_ADDR posGm, int64_t posBatchByte,
    GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t b, int32_t N, int32_t K, int32_t nPad, uint8_t nReps, int32_t qBatchMax,
    int32_t nextI, int32_t i1, bool vecPackK, int32_t maxOutAtoms, int64_t& bufBaseG, int32_t& bufCnt)
{
    using namespace med_ub;
    float halfBand48 = 1e-5f;
    bool hugeWrap = false;
    PreWrapBufs pwb = {
        PXH, PYH, PZH, PXH, PYH, PZH, PXL, PYL, PZL,
        UH0, UH1, UH2, UL0, UL1, UL2,
        T0, T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11, CMP0
    };
    PreWrapAtoms48PipeV(fb, pwb, N, nReps, halfBand48, hugeWrap);
    vmuls(UbF32(NPXH), UbF32(PXH), -1.0f, nReps, 1, 1, 8, 8);
    vmuls(UbF32(NPYH), UbF32(PYH), -1.0f, nReps, 1, 1, 8, 8);
    vmuls(UbF32(NPZH), UbF32(PZH), -1.0f, nReps, 1, 1, 8, 8);
    vmuls(UbF32(NUH0), UbF32(UH0), -1.0f, nReps, 1, 1, 8, 8);
    vmuls(UbF32(NUH1), UbF32(UH1), -1.0f, nReps, 1, 1, 8, 8);
    vmuls(UbF32(NUH2), UbF32(UH2), -1.0f, nReps, 1, 1, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    MedTric48Range(fb, posGm, posBatchByte, idxGm, distGm, numGm,
                   b, N, K, nPad, nReps, qBatchMax, nextI, i1,
                   true, halfBand48, hugeWrap, vecPackK, maxOutAtoms, bufBaseG, bufCnt);
}

static __aicore__ __attribute__((always_inline)) inline void MedAllPairsRunBatch(
    GM_ADDR posGm, GM_ADDR boxGm, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t b, int32_t bStart, int32_t N, int32_t K, float rc, int32_t nPad, uint8_t nReps,
    int32_t qBatchMax, int32_t i0, int32_t i1, bool vecPackK,
    int32_t maxOutAtoms, int64_t& bufBaseG, int32_t& bufCnt)
{
    using namespace med_ub;
    int64_t posBatchByte = static_cast<int64_t>(b) * N * 12LL;
    if (b > bStart) {
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0); WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        CopyGmToUbBytes(boxGm, static_cast<int64_t>(b) * 36LL, BOX, 36u);
        CopyGmToUbBytes(posGm, posBatchByte, RAW_POS, static_cast<uint32_t>(N) * 12u);
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    FastBox fb;
    InitFastBox(fb, UbF32(BOX), rc);
    ZeroPadAndDeinterleavePos3(RAW_POS, PXH, PYH, PZH, M0, M1, M2, N, nPad, nReps);
    int32_t nextI = i0;
    if (fb.condEst <= 128.0f && !fb.highCond && (fb.isOrtho || !fb.anyNeedHalf) &&
        MedAllPairsPrepFastOob(fb, nPad, nReps)) {
        nextI = MedFastAllPairsRange(fb, idxGm, distGm, numGm, b, N, K, nPad, nReps,
                                     qBatchMax, i0, i1, vecPackK, maxOutAtoms, bufBaseG, bufCnt);
    }
    if (nextI < i1) {
        MedAllPairsFallbackTric48(fb, posGm, posBatchByte, idxGm, distGm, numGm,
                                  b, N, K, nPad, nReps, qBatchMax, nextI, i1,
                                  vecPackK, maxOutAtoms, bufBaseG, bufCnt);
    }
}

__aicore__ inline void neighbor_med_allpairs_kernel_impl(
    GM_ADDR posGm, GM_ADDR boxGm, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t B, int32_t N, int32_t K, float rc, int32_t atomUnit, int32_t coresPerBatch)
{
    using namespace med_ub;
    set_atomic_none();
    int64_t g0 = 0, g1 = 0;
    int32_t bStart = 0, bEnd = 0;
    if (!ComputeTier1WorkRange(B, N, atomUnit, coresPerBatch, g0, g1, bStart, bEnd)) return;
    copy_gm_to_ubuf_align_b32(UbF32(BOX),
                              reinterpret_cast<__gm__ float*>(reinterpret_cast<__gm__ uint8_t*>(boxGm) + static_cast<int64_t>(bStart) * 36LL),
                              0, 1, 36u, 0, 0, 0, 0);
    CopyGmToUbBytes(posGm, static_cast<int64_t>(bStart) * N * 12LL, RAW_POS, static_cast<uint32_t>(N) * 12u);
    int32_t nPad = (N + 63) & ~63;
    uint8_t nReps = static_cast<uint8_t>(nPad >> 6);
    int32_t qBatchMax = 1024 / nPad;
    if (qBatchMax > 8) qBatchMax = 8;
    if (qBatchMax < 1) qBatchMax = 1;
    bool vecPackK = (K == 8 || K == 16 || K == 32 || K == 64 || K == 128);
    MedAllPairsInitStaticTables(N, nPad);
    int32_t maxOutAtoms = 2048 / K;
    if (maxOutAtoms > 512) maxOutAtoms = 512;
    if (maxOutAtoms < 1) maxOutAtoms = 1;
    int64_t bufBaseG = g0;
    int32_t bufCnt = 0;
    for (int32_t b = bStart; b <= bEnd; ++b) {
        int32_t i0 = (b == bStart) ? static_cast<int32_t>(g0 - static_cast<int64_t>(b) * N) : 0;
        int32_t i1 = (b == bEnd) ? static_cast<int32_t>(g1 - static_cast<int64_t>(b) * N) : N;
        if (i0 >= i1) continue;
        MedAllPairsRunBatch(posGm, boxGm, idxGm, distGm, numGm, b, bStart, N, K, rc,
                            nPad, nReps, qBatchMax, i0, i1, vecPackK, maxOutAtoms, bufBaseG, bufCnt);
    }
    FlushTier1Out(idxGm, distGm, numGm, OUT_IDX, OUT_DIST, OUT_NUM, K, bufBaseG, bufCnt, g1);
    PipeBarrier<PIPE_ALL>();
}

}  // namespace neighbor_v5
