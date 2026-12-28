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

#include "sgemm_fp16_cube_ub_ops.h"

namespace sgemm_v10 {

__aicore__ __attribute__((always_inline)) inline void RunScalar1x1(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    float sa, float sb, float sc)
{
    __ubuf__ float* ubA = reinterpret_cast<__ubuf__ float*>(0x0000u);
    __ubuf__ float* ubB = reinterpret_cast<__ubuf__ float*>(0x0100u);
    __ubuf__ float* ubC = reinterpret_cast<__ubuf__ float*>(0x0200u);
    copy_gm_to_ubuf_align_b32(ubA, const_cast<__gm__ float*>(aGm), 0, 1, 4u, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(ubB, const_cast<__gm__ float*>(bGm), 0, 1, 4u, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    float a0 = ubA[0] * sa;
    float b0 = ubB[0] * sb;
    float aH = static_cast<float>(static_cast<half>(a0));
    float bH = static_cast<float>(static_cast<half>(b0));
    float aL = static_cast<float>(static_cast<half>(a0 - aH));
    float bL = static_cast<float>(static_cast<half>(b0 - bH));
    ubC[0] = ((aH * bH + aH * bL) + aL * bH) * sc;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(cGm, ubC, 0, 1, 4u, 0, 0, 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void K1EmitOuterRowsUnrolled4(
    __ubuf__ float* ubOut, __ubuf__ float* ubBH, __ubuf__ float* ubBL,
    __ubuf__ float* ubASum, __ubuf__ float* ubAH, uint32_t rc, uint32_t nStride, uint8_t nReps)
{
    uint32_t r = 0u;
    for (; r + 4u <= rc; r += 4u) {
        float s0 = ubASum[r], s1 = ubASum[r + 1u], s2 = ubASum[r + 2u], s3 = ubASum[r + 3u];
        vmuls(ubOut + (r + 0u) * nStride, ubBH, s0, nReps, 1, 1, 8, 8);
        vmuls(ubOut + (r + 1u) * nStride, ubBH, s1, nReps, 1, 1, 8, 8);
        vmuls(ubOut + (r + 2u) * nStride, ubBH, s2, nReps, 1, 1, 8, 8);
        vmuls(ubOut + (r + 3u) * nStride, ubBH, s3, nReps, 1, 1, 8, 8);
    }
    for (; r < rc; ++r) {
        float sv = ubASum[r];
        vmuls(ubOut + r * nStride, ubBH, sv, nReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    r = 0u;
    for (; r + 4u <= rc; r += 4u) {
        float h0 = ubAH[r], h1 = ubAH[r + 1u], h2 = ubAH[r + 2u], h3 = ubAH[r + 3u];
        vaxpy(ubOut + (r + 0u) * nStride, ubBL, h0, nReps, 1, 1, 8, 8);
        vaxpy(ubOut + (r + 1u) * nStride, ubBL, h1, nReps, 1, 1, 8, 8);
        vaxpy(ubOut + (r + 2u) * nStride, ubBL, h2, nReps, 1, 1, 8, 8);
        vaxpy(ubOut + (r + 3u) * nStride, ubBL, h3, nReps, 1, 1, 8, 8);
    }
    for (; r < rc; ++r) {
        float hv = ubAH[r];
        vaxpy(ubOut + r * nStride, ubBL, hv, nReps, 1, 1, 8, 8);
    }
}

static __aicore__ __attribute__((always_inline)) inline void RunK1SingleBatchFast(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    const TinyArgs& t, uint32_t rStart, uint32_t rc, uint32_t nStride, uint8_t nReps)
{
    __ubuf__ float* ubBsrc = reinterpret_cast<__ubuf__ float*>(0x00000u);
    __ubuf__ float* ubBH = reinterpret_cast<__ubuf__ float*>(0x02100u);
    __ubuf__ float* ubBL = reinterpret_cast<__ubuf__ float*>(0x04300u);
    __ubuf__ half* ubTmpH = reinterpret_cast<__ubuf__ half*>(0x06400u);
    __ubuf__ float* ubAsrc = reinterpret_cast<__ubuf__ float*>(0x07600u);
    __ubuf__ float* ubAH = reinterpret_cast<__ubuf__ float*>(0x09800u);
    __ubuf__ float* ubAL = reinterpret_cast<__ubuf__ float*>(0x0BA00u);
    __ubuf__ float* ubASum = reinterpret_cast<__ubuf__ float*>(0x0DC00u);
    __ubuf__ half* ubTmpHA = reinterpret_cast<__ubuf__ half*>(0x0EE00u);
    __ubuf__ float* ubOut = reinterpret_cast<__ubuf__ float*>(0x10000u);
    uint8_t aReps = static_cast<uint8_t>(Align64(rc) >> 6);
    Load1DContigToUb(ubBsrc, bGm, t.N);
    Load1DContigToUb(ubAsrc, aGm + rStart, rc);
    SyncMte2ToV(EVENT_ID0);
    DekkerSplitDualF32InUb(
        ubAsrc, ubAH, ubAL, ubTmpHA, ubBsrc, ubBH, ubBL, ubTmpH, ubASum,
        aReps, nReps, t.sa, t.sb, (t.flags & 4u) != 0u, (t.flags & 8u) != 0u);
    if ((t.flags & 16u) != 0u) {
        pipe_barrier(PIPE_V);
        float scVal = t.sc;
        vmuls(ubASum, ubASum, scVal, aReps, 1, 1, 8, 8);
        vmuls(ubAH, ubAH, scVal, aReps, 1, 1, 8, 8);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    K1EmitOuterRowsUnrolled4(ubOut, ubBH, ubBL, ubASum, ubAH, rc, nStride, nReps);
    SyncVToMte3(EVENT_ID0);
    Store2DFromUb(cGm + static_cast<uint64_t>(rStart) * t.N, ubOut, rc, t.N, t.N, nStride);
}

static __aicore__ __attribute__((always_inline)) inline void K1ScaleAndEmitGeneralRows(
    __ubuf__ float* ubOut, __ubuf__ float* ubBH, __ubuf__ float* ubBL,
    __ubuf__ float* ubAH, __ubuf__ float* ubAL, __ubuf__ float* ubASum,
    uint32_t rc, uint8_t aReps, uint32_t nStride, uint8_t nReps, float sc, bool needScaleC)
{
    vadd(ubASum, ubAH, ubAL, aReps, 1, 1, 1, 8, 8, 8);
    if (needScaleC) {
        pipe_barrier(PIPE_V);
        vmuls(ubASum, ubASum, sc, aReps, 1, 1, 8, 8);
        vmuls(ubAH, ubAH, sc, aReps, 1, 1, 8, 8);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    for (uint32_t r = 0u; r < rc; ++r) {
        float sv = ubASum[r];
        vmuls(ubOut + r * nStride, ubBH, sv, nReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (uint32_t r = 0u; r < rc; ++r) {
        float hv = ubAH[r];
        vaxpy(ubOut + r * nStride, ubBL, hv, nReps, 1, 1, 8, 8);
    }
}

static __aicore__ __attribute__((always_inline)) inline void K1GeneralStep(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    const TinyArgs& t, uint32_t b, uint32_t m0, uint32_t rc, uint32_t nStride, uint8_t nReps, uint32_t& curB)
{
    __ubuf__ float* ubOut = reinterpret_cast<__ubuf__ float*>(0x10000u);
    __ubuf__ float* ubBH = reinterpret_cast<__ubuf__ float*>(0x02100u);
    __ubuf__ float* ubBL = reinterpret_cast<__ubuf__ float*>(0x04300u);
    __ubuf__ half* ubTmpH = reinterpret_cast<__ubuf__ half*>(0x06400u);
    __ubuf__ float* ubAsrc = reinterpret_cast<__ubuf__ float*>(0x07600u);
    __ubuf__ float* ubAH = reinterpret_cast<__ubuf__ float*>(0x09800u);
    __ubuf__ float* ubAL = reinterpret_cast<__ubuf__ float*>(0x0BA00u);
    __ubuf__ float* ubASum = reinterpret_cast<__ubuf__ float*>(0x0DC00u);
    if (b != curB) {
        if (curB != 0xFFFFFFFFu) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
        }
        __ubuf__ float* ubBsrc = reinterpret_cast<__ubuf__ float*>(0x00000u);
        Load1DContigToUb(ubBsrc, bGm + static_cast<uint64_t>(b) * t.N, t.N);
        SyncMte2ToV(EVENT_ID2);
        DekkerSplitF32InUb(ubBH, ubBL, ubBsrc, ubTmpH, nStride, t.sb, (t.flags & 8u) != 0u);
        curB = b;
    }
    uint32_t rcPad64 = Align64(rc);
    Load1DContigToUb(ubAsrc, aGm + static_cast<uint64_t>(b) * t.M + m0, rc);
    SyncMte2ToV(EVENT_ID2);
    DekkerSplitF32InUb(ubAH, ubAL, ubAsrc, ubTmpH, rcPad64, t.sa, (t.flags & 4u) != 0u);
    K1ScaleAndEmitGeneralRows(
        ubOut, ubBH, ubBL, ubAH, ubAL, ubASum, rc, static_cast<uint8_t>(rcPad64 >> 6),
        nStride, nReps, t.sc, (t.flags & 16u) != 0u);
    SyncVToMte3(EVENT_ID0);
    Store2DFromUb(cGm + (static_cast<uint64_t>(b) * t.M + m0) * t.N, ubOut, rc, t.N, t.N, nStride);
}

__aicore__ __attribute__((always_inline)) inline void RunK1Aiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm, const TinyArgs& t)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    uint32_t blkNum = static_cast<uint32_t>(get_block_num());
    const uint32_t safeBlkNum = (blkNum > 0u) ? blkNum : 1u;
    uint32_t totalRows = t.batch * t.M;
    uint32_t rStart = (totalRows * cid) / safeBlkNum;
    uint32_t rEnd = (totalRows * (cid + 1u)) / safeBlkNum;
    if (rStart >= rEnd) {
        return;
    }
    PreloadIcache(4);
    ResetMaskNormFull();
    uint32_t nStride = Align64(t.N);
    const uint32_t safeNStride = (nStride > 0u) ? nStride : 64u;
    uint8_t nReps = static_cast<uint8_t>(nStride >> 6);
    uint32_t maxRowsPerOut = (32768u / safeNStride) > 0u ? (32768u / safeNStride) : 1u;
    if (maxRowsPerOut > 2048u) {
        maxRowsPerOut = 2048u;
    }
    uint32_t totalMyRows = rEnd - rStart;
    if (t.batch == 1u && totalMyRows <= maxRowsPerOut && totalMyRows <= 2048u) {
        RunK1SingleBatchFast(aGm, bGm, cGm, t, rStart, totalMyRows, nStride, nReps);
        return;
    }
    uint32_t curB = 0xFFFFFFFFu;
    for (uint32_t flat = rStart; flat < rEnd;) {
        uint32_t b = 0u, m0 = 0u, rc = 0u;
        CalcChunk2D(flat, rEnd, t.M, maxRowsPerOut, b, m0, rc);
        K1GeneralStep(aGm, bGm, cGm, t, b, m0, rc, nStride, nReps, curB);
        flat += rc;
        if (flat < rEnd) {
            SyncMte3ToMte2AndV(EVENT_ID0);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void TinyLeanLoadAndTranspose(
    __gm__ const float* aGm, __gm__ const float* bGm,
    uint32_t b, uint32_t m0, uint32_t n0, uint32_t rc, uint32_t nc,
    uint32_t M, uint32_t N, uint32_t K)
{
    __ubuf__ float* ubTmpB0 = reinterpret_cast<__ubuf__ float*>(0x10400u);
    __ubuf__ float* ubTmpB1 = reinterpret_cast<__ubuf__ float*>(0x14500u);
    __ubuf__ float* ubTmpA0 = reinterpret_cast<__ubuf__ float*>(0x18600u);
    __ubuf__ float* ubTmpA1 = reinterpret_cast<__ubuf__ float*>(0x1C700u);
    const __gm__ float* bMat = bGm + static_cast<uint64_t>(b) * K * N;
    const __gm__ float* aPtr = aGm + (static_cast<uint64_t>(b) * M + m0) * K;
    copy_gm_to_ubuf((N == 64u) ? ubTmpB1 : ubTmpB0, const_cast<__gm__ float*>(bMat), 0, 1, static_cast<uint16_t>((K * N) >> 3), 0, 0);
    copy_gm_to_ubuf((K == 64u) ? ubTmpA0 : ubTmpA1, const_cast<__gm__ float*>(aPtr), 0, 1, static_cast<uint16_t>((rc * K) >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (K < 64u) {
        vector_dup(ubTmpA0, 0.0f, static_cast<uint8_t>(rc), 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (N < 64u) {
        copy_ubuf_to_ubuf(
            ubTmpB1, ubTmpB0 + n0, 0, static_cast<uint16_t>(K), static_cast<uint16_t>(nc >> 3),
            static_cast<uint16_t>((N - nc) >> 3), static_cast<uint16_t>((64u - nc) >> 3));
    }
    if (K < 64u) {
        copy_ubuf_to_ubuf(
            ubTmpA0, ubTmpA1, 0, static_cast<uint16_t>(rc), static_cast<uint16_t>(K >> 3),
            0, static_cast<uint16_t>((64u - K) >> 3));
    }
    if (N < 64u || K < 64u) {
        pipe_barrier(PIPE_V);
    }
    if (K < 64u) {
        uint32_t kPad16 = Align16(K);
        if (K < kPad16) {
            vector_dup(ubTmpB1 + K * 64u, 0.0f, static_cast<uint8_t>(kPad16 - K), 1, 1, 8, 0);
        }
        if (kPad16 < 64u) {
            vector_dup(ubTmpB0, 0.0f, static_cast<uint8_t>(Align16(nc)), 1, 1, 8, 0);
        }
        pipe_barrier(PIPE_V);
    }
    Transpose64InUb(ubTmpB0, (N == 64u) ? (ubTmpB1 + n0) : ubTmpB1, K, nc);
}

static __aicore__ __attribute__((always_inline)) inline void TinyLeanComputeAndStore(
    __gm__ float* cDst, uint32_t rc, uint32_t nc, uint32_t N, const TinyArgs& t)
{
    __ubuf__ float* ubBH = reinterpret_cast<__ubuf__ float*>(0x00000u);
    __ubuf__ float* ubBL = reinterpret_cast<__ubuf__ float*>(0x04100u);
    __ubuf__ float* ubAH = reinterpret_cast<__ubuf__ float*>(0x08200u);
    __ubuf__ float* ubASum = reinterpret_cast<__ubuf__ float*>(0x0C300u);
    DekkerSplitDualF32InUb(
        reinterpret_cast<__ubuf__ float*>(0x18600u), ubAH, reinterpret_cast<__ubuf__ float*>(0x24A00u),
        reinterpret_cast<__ubuf__ half*>(0x22900u), reinterpret_cast<__ubuf__ float*>(0x10400u),
        ubBH, ubBL, reinterpret_cast<__ubuf__ half*>(0x20800u), ubASum,
        static_cast<uint8_t>(rc), static_cast<uint8_t>(nc),
        t.sa, t.sb, (t.flags & 4u) != 0u, (t.flags & 8u) != 0u);
    pipe_barrier(PIPE_V);
    __ubuf__ float* ubProd = reinterpret_cast<__ubuf__ float*>(0x10400u);
    __ubuf__ float* ubRed = reinterpret_cast<__ubuf__ float*>(0x20500u);
    __ubuf__ float* ubOut = reinterpret_cast<__ubuf__ float*>(0x22600u);
    uint32_t totV = rc * nc;
    uint32_t rowStride = nc << 6;
    uint8_t bReps = static_cast<uint8_t>(nc);
    for (uint32_t j = 0u; j < rc; ++j) {
        vmul(ubProd + j * rowStride, ubASum + (j << 6), ubBH, bReps, 1, 1, 1, 8, 0, 8);
    }
    pipe_barrier(PIPE_V);
    for (uint32_t j = 0u; j < rc; ++j) {
        vmla(ubProd + j * rowStride, ubAH + (j << 6), ubBL, bReps, 1, 1, 1, 8, 0, 8);
    }
    pipe_barrier(PIPE_V);
    if (totV <= 255u) {
        vcgadd(ubRed, ubProd, static_cast<uint8_t>(totV), 1, 1, 8);
    } else {
        vcgadd(ubRed, ubProd, 255, 1, 1, 8);
        vcgadd(ubRed + 255u * 8u, ubProd + 255u * 64u, 1, 1, 1, 8);
    }
    pipe_barrier(PIPE_V);
    vcgadd(ubOut, ubRed, static_cast<uint8_t>(totV >> 3), 1, 1, 8);
    if ((t.flags & 16u) != 0u) {
        pipe_barrier(PIPE_V);
        float scVal = t.sc;
        vmuls(ubOut, ubOut, scVal, static_cast<uint8_t>((totV + 63u) >> 6), 1, 1, 8, 8);
    }
    SyncVToMte3(EVENT_ID0);
    CopyRectUbToGm(cDst, ubOut, rc, nc, N);
}

__aicore__ __attribute__((always_inline)) inline void RunTinyLeanNNAiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm, const TinyArgs& t)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    uint32_t mt = t.mTiles, nt = t.nTiles;
    uint32_t cpb = mt * nt;
    uint32_t b = cid / cpb;
    if (b >= t.batch) {
        return;
    }
    uint32_t loc = cid - b * cpb;
    uint32_t mi = loc / nt, ni = loc - mi * nt;
    uint32_t m0 = (t.M * mi) / mt;
    uint32_t rc = (t.M * (mi + 1u)) / mt - m0;
    uint32_t nc = t.N / nt;
    uint32_t n0 = ni * nc;
    if (rc == 0u || nc == 0u) {
        return;
    }
    ResetMaskNormFull();
    TinyLeanLoadAndTranspose(aGm, bGm, b, m0, n0, rc, nc, t.M, t.N, t.K);
    __gm__ float* cDst = cGm + (static_cast<uint64_t>(b) * t.M + m0) * t.N + n0;
    TinyLeanComputeAndStore(cDst, rc, nc, t.N, t);
}

}  // namespace sgemm_v10
