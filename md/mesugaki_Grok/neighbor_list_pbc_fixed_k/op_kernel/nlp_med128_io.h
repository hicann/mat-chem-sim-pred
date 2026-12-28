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

static __aicore__ __attribute__((always_inline)) inline void Med128BrcbPosAndU(
    bool isOrtho, int32_t nPad)
{
    using namespace med128_ub;
    uint8_t bReps = static_cast<uint8_t>(nPad >> 3);
    set_mask_norm();
    ResetMaskAll();
    vbrcb(UbU32(NPXH), UbU32(PXH), 1, 8, bReps);
    vbrcb(UbU32(NPYH), UbU32(PYH), 1, 8, bReps);
    vbrcb(UbU32(NPZH), UbU32(PZH), 1, 8, bReps);
    if (!isOrtho) {
        vbrcb(UbU32(NUH0), UbU32(UH0), 1, 8, bReps);
        vbrcb(UbU32(NUH1), UbU32(UH1), 1, 8, bReps);
        vbrcb(UbU32(NUH2), UbU32(UH2), 1, 8, bReps);
    }
}

__attribute__((noinline)) __aicore__ inline void Med128FlushOut(
    GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t K, int64_t& bufBaseG, int32_t& bufCnt, int64_t nextBaseG)
{
    using namespace med128_ub;
    FlushTier1Out(idxGm, distGm, numGm, OUT_IDX, OUT_DIST, OUT_NUM, K, bufBaseG, bufCnt, nextBaseG);
}

__attribute__((noinline)) __aicore__ inline void Med128EmptyStripFill(
    GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t b, int32_t N, int32_t K, int32_t iBase, int32_t qb,
    int32_t maxOutAtoms, int64_t& bufBaseG, int32_t& bufCnt)
{
    using namespace med128_ub;
    for (int32_t q = 0; q < qb; ++q) {
        if (bufCnt == maxOutAtoms) {
            Med128FlushOut(idxGm, distGm, numGm, K, bufBaseG, bufCnt, static_cast<int64_t>(b) * N + iBase + q);
        }
        FillEmptyRowFast(UbF32(OUT_DIST) + bufCnt * K, UbI32(OUT_IDX) + bufCnt * K, K);
        UbI32(OUT_NUM)[bufCnt] = 0;
        ++bufCnt;
    }
    if (bufCnt == maxOutAtoms) {
        Med128FlushOut(idxGm, distGm, numGm, K, bufBaseG, bufCnt, static_cast<int64_t>(b) * N + iBase + qb);
    }
}

__attribute__((noinline)) __aicore__ inline void Med128ScalarPackStrip(
    GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t b, int32_t N, int32_t K, int32_t iBase, int32_t qb, int32_t rowStride,
    int32_t maxOutAtoms, int64_t& bufBaseG, int32_t& bufCnt)
{
    using namespace med128_ub;
    const __ubuf__ int32_t* rowVCnt = UbI32(UB_ROW_VCNT);
    const __ubuf__ float* pSD = UbF32(W0);
    const __ubuf__ int32_t* pSI = UbI32(W1);
    float pinf = PosInfF();
    for (int32_t q = 0; q < qb; ++q) {
        if (bufCnt == maxOutAtoms) {
            Med128FlushOut(idxGm, distGm, numGm, K, bufBaseG, bufCnt, static_cast<int64_t>(b) * N + iBase + q);
        }
        int32_t vc = rowVCnt[q];
        int32_t take = vc < K ? vc : K;
        __ubuf__ int32_t* oI = UbI32(OUT_IDX) + bufCnt * K;
        __ubuf__ float* oD = UbF32(OUT_DIST) + bufCnt * K;
        const __ubuf__ int32_t* si = pSI + q * rowStride;
        const __ubuf__ float* sd = pSD + q * rowStride;
        for (int32_t k = 0; k < take; ++k) { oI[k] = si[k]; oD[k] = sd[k]; }
        for (int32_t k = take; k < K; ++k) { oI[k] = -1; oD[k] = pinf; }
        UbI32(OUT_NUM)[bufCnt] = take;
        ++bufCnt;
    }
}

__attribute__((noinline)) __aicore__ inline void Med128ReloadBatch(
    GM_ADDR boxGm, GM_ADDR posGm, int32_t b, int32_t N)
{
    using namespace med128_ub;
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    CopyGmToUbBytes(boxGm, static_cast<int64_t>(b) * 36LL, BOX, 36u);
    CopyGmToUbBytes(posGm, static_cast<int64_t>(b) * N * 12LL, RAW_POS, static_cast<uint32_t>(N) * 12u);
}

__attribute__((noinline)) __aicore__ inline bool Med128MaybeTinyRaw(
    FastBox& fb, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t b, int32_t N, int32_t K, int32_t iBase, int32_t i1,
    int32_t maxOutAtoms, int64_t& bufBaseG, int32_t& bufCnt)
{
    using namespace med128_ub;
    if (fb.L[0] >= 3.01f * fb.rc && fb.L[4] >= 3.01f * fb.rc &&
        fb.L[8] >= 3.01f * fb.rc && MedHasOnlyTinyRaw(RAW_POS, N)) {
        MedTinyRawRangeGen(fb, idxGm, distGm, numGm, b, N, K, iBase, i1,
                           RAW_POS, W0, W1, W2, OUT_IDX, OUT_DIST, OUT_NUM,
                           maxOutAtoms, bufBaseG, bufCnt);
        return true;
    }
    return false;
}

static __aicore__ __attribute__((always_inline)) inline void Med128UnpackAndDetectTies(
    uint32_t sortedOff, uint32_t dstD, uint32_t dstI, uint32_t shOff,
    int32_t sSlots, uint8_t sReps, uint8_t sMaskReps, bool doSqrt, float tieEps)
{
    using namespace med128_ub;
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(sSlots * 2));
    vreducev2(UbU32(dstD), UbU32(sortedOff), UbU32(M_EVEN), 1, 1, 0, 8, 0);
    vreducev2(UbU32(dstI), UbU32(sortedOff), UbU32(M_ODD), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vabs(UbF32(dstD), UbF32(dstD), sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(UbU8(CMP1), UbF32(dstD), 3.4e38f, sReps, 1, 1, 8, 8);
    if (doSqrt) vsqrt(UbF32(dstD), UbF32(dstD), sReps, 1, 1, 8, 8);
    if (doSqrt) pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(sSlots));
    vreducev2(UbU32(shOff), UbU32(dstD), UbU32(SHIFT1), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vsub(UbF32(shOff), UbF32(shOff), UbF32(dstD), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (doSqrt) vcmpvs_lt(UbU8(CMP0), UbF32(shOff), tieEps, sReps, 1, 1, 8, 8);
    else vcmpvs_le(UbU8(CMP0), UbF32(shOff), 0.0f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16(CMP0), UbU16(CMP0), UbU16(CMP1), sMaskReps, 1, 1, 1, 8, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void Med128ReadValidAndTieRow(
    int32_t rowIdx, int32_t stride, int32_t& outVCnt, bool& hasTie)
{
    using namespace med128_ub;
    uint64_t t0 = 0ULL, t1 = 0ULL;
    if (stride == 32) {
        uint32_t vw = UbU32(CMP1)[rowIdx];
        outVCnt = (vw == 0xFFFFFFFFu) ? 32 : FastCtz32(~vw);
        t0 = static_cast<uint64_t>(UbU32(CMP0)[rowIdx] & 0x7FFFFFFFu);
    } else if (stride == 64) {
        outVCnt = PrefixOnes64(UbU64(CMP1)[rowIdx]);
        t0 = UbU64(CMP0)[rowIdx] & 0x7FFFFFFFFFFFFFFFULL;
    } else {
        uint64_t v0 = UbU64(CMP1)[rowIdx * 2 + 0];
        outVCnt = (v0 != 0xFFFFFFFFFFFFFFFFULL) ? FastCtz64(~v0) : (64 + PrefixOnes64(UbU64(CMP1)[rowIdx * 2 + 1]));
        t0 = UbU64(CMP0)[rowIdx * 2 + 0];
        t1 = UbU64(CMP0)[rowIdx * 2 + 1] & 0x7FFFFFFFFFFFFFFFULL;
    }
    hasTie = ((t0 | t1) != 0ULL && outVCnt > 1);
}

}  // namespace neighbor_v5
