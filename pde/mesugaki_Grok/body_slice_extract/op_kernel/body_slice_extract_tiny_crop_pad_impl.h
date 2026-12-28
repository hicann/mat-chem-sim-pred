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

#include "body_slice_extract_cold_crop.h"

namespace body_v6 {

#if !defined(BODY_CPU_MODE) && !defined(__DAV_C220_CUBE__)

static __aicore__ __attribute__((always_inline)) inline void Tiny1Crop2DFastVred(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm,
    const PackedDims& d, const PackedSlice& s,
    int32_t sx, int32_t sy, int32_t sz, int32_t tx, int32_t ty,
    uint32_t tzU, uint32_t spanElems, uint32_t spanBytes, uint32_t myRows, uint32_t myBytes)
{
    constexpr uint32_t UB_OUT = 0u, UB_MASK = 2304u, UB_IN = 3072u;
    uint32_t yGap = (s.s1 == 1u) ? 0u : static_cast<uint32_t>((static_cast<uint64_t>(d.d2) * static_cast<uint64_t>(ty) - spanElems) * 4ULL);
    int64_t xStrideB = static_cast<int64_t>(tx) * d.d1 * d.d2 * 4LL;
    int64_t sOff = static_cast<int64_t>(SrcElemOff4(d.d0, d.d1, d.d2, 0u, sx, sy, sz) * 4ULL);
    uint32_t ubOff = UB_IN;
#pragma clang loop unroll(disable)
    for (uint32_t k = 0u; k < s.s0; ++k) {
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint8_t*>(ubOff),
                                  const_cast<__gm__ uint8_t*>(xGm + sOff),
                                  0, static_cast<uint16_t>(s.s1), spanBytes, 0, 0, yGap, 0);
        ubOff += s.s1 * 32u;
        sOff += xStrideB;
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    uint32_t rm = 0u;
#pragma clang loop unroll(disable)
    for (uint32_t k = 0u; k < s.s2; ++k) {
        rm |= (1u << (k * tzU));
    }
    uint32_t pat = rm | (rm << 8) | (rm << 16) | (rm << 24);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    uint8_t mReps = static_cast<uint8_t>((myRows + 255u) >> 8);
    mReps = (mReps == 0u) ? 1u : mReps;
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(UB_MASK), static_cast<int32_t>(pat), mReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(myRows) << 3);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(UB_OUT),
              reinterpret_cast<__ubuf__ uint32_t*>(UB_IN),
              reinterpret_cast<__ubuf__ uint32_t*>(UB_MASK), 1, 1, 0, 8, 0);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    CopyUbToGm1DF32(yGm, UB_OUT, myBytes);
}

static __aicore__ __attribute__((always_inline)) inline void Tiny1Crop2DF32Impl(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y, uint64_t d012, uint64_t s012)
{
    PackedDims d = UnpackD012(d012);
    PackedSlice s = UnpackS012(s012);
    constexpr uint32_t UB_ST = 2048u, UB_STEP = 2080u;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ int32_t*>(UB_ST),
                    reinterpret_cast<__gm__ int32_t*>(starts), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ int32_t*>(UB_STEP),
                    reinterpret_cast<__gm__ int32_t*>(steps), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    __gm__ const uint8_t* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    __gm__ uint8_t* yGm = reinterpret_cast<__gm__ uint8_t*>(y);
    uint32_t myRows = s.s0 * s.s1, myBytes = myRows * s.s2 * 4u;

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    __ubuf__ const int32_t* stUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_ST);
    __ubuf__ const int32_t* stepUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_STEP);
    int32_t tx = stepUb[0u], ty = stepUb[1u], tz = stepUb[2u];
    int32_t sx = 0, sy = 0, sz = 0;
    CropStart3(stUb[0u], stUb[1u], stUb[2u], tx, ty, tz, d.d0, d.d1, d.d2, sx, sy, sz);
    uint32_t tzU = (tz > 0) ? static_cast<uint32_t>(tz) : 1u;
    uint32_t spanElems = (s.s2 - 1u) * tzU + 1u;
    uint32_t spanBytes = spanElems * 4u;
    bool fastOk = (tz > 0) && (spanBytes <= 32u) &&
                  (s.s1 == 1u || (ty > 0 && static_cast<uint64_t>(d.d2) * static_cast<uint64_t>(ty) * 4ULL <= 0xFFFFFFFFULL));
    if (__builtin_expect(fastOk, 1)) {
        Tiny1Crop2DFastVred(xGm, yGm, d, s, sx, sy, sz, tx, ty, tzU, spanElems, spanBytes, myRows, myBytes);
        return;
    }
    Tiny1Crop2DFallback(xGm, yGm, d.d0, d.d1, d.d2, s.s0, s.s1, s.s2, sx, sy, sz, tx, ty, tz, myBytes);
}

static __aicore__ __attribute__((always_inline)) inline void TinyCropNat32FastVred(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm,
    const PackedDims& d, const PackedSliceBF& s, uint32_t b0, uint32_t x0,
    uint32_t pStart, uint32_t pCnt, int32_t sx, int32_t sy, int32_t sz,
    int32_t tx, uint32_t misE, uint32_t rowBlks, uint32_t yStrideBlks,
    uint32_t myRows, uint32_t rowBytes, uint32_t myBytes)
{
    constexpr uint32_t UB_OUT = 0u, UB_MASK = 2048u, UB_IN = 3072u;
    int32_t szAl = sz - static_cast<int32_t>(misE);
    uint16_t rBlk16 = static_cast<uint16_t>(rowBlks);
    uint16_t gapBlk = (s.s1 == 1u) ? 0u : static_cast<uint16_t>(yStrideBlks - rowBlks);
    int64_t xStrideB = static_cast<int64_t>(tx) * d.d1 * d.d2 * 4LL;
    int64_t sOff = static_cast<int64_t>(SrcElemOff4(d.d0, d.d1, d.d2, b0, sx + static_cast<int32_t>(x0) * tx, sy, szAl) * 4ULL);
    uint32_t ubOff = UB_IN, planeUb = s.s1 * (rowBlks << 5);
#pragma clang loop unroll(disable)
    for (uint32_t k = 0u; k < pCnt; ++k) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(ubOff),
                        const_cast<__gm__ uint8_t*>(xGm + sOff), 0, static_cast<uint16_t>(s.s1), rBlk16, gapBlk, 0);
        ubOff += planeUb;
        sOff += xStrideB;
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    uint32_t rm = ((1u << s.s2) - 1u) << misE;
    uint32_t pat = (rowBlks == 1u) ? (rm | (rm << 8) | (rm << 16) | (rm << 24)) : (rm | (rm << 16));
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    uint8_t mReps = static_cast<uint8_t>((myRows * rowBlks + 255u) >> 8);
    mReps = (mReps == 0u) ? 1u : mReps;
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(UB_MASK), static_cast<int32_t>(pat), mReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(myRows) * (rowBlks << 3));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(UB_OUT),
              reinterpret_cast<__ubuf__ uint32_t*>(UB_IN),
              reinterpret_cast<__ubuf__ uint32_t*>(UB_MASK), 1, 1, 0, 8, 0);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    CopyUbToGm1DF32(yGm + static_cast<uint64_t>(pStart) * s.s1 * rowBytes, UB_OUT, myBytes);
}

static __aicore__ __attribute__((always_inline)) inline void TinyCropNat322DF32Impl(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work)
{
    WorkSlice32 ws = SplitWork16(work, static_cast<uint32_t>(AscendC::GetBlockIdx()));
    if (ws.cnt == 0u) {
        return;
    }
    PackedSliceBF s = UnpackS012BF(s012bf);
    constexpr uint32_t UB_ST = 2560u, UB_STEP = 2816u;
    LoadMetaFast32(UB_ST, UB_STEP, starts, steps, s.b);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    uint32_t b0 = 0u, bLast = 0u, x0 = 0u;
    ResolvePlaneBatchRange(s.b, s.s0, ws.start, ws.cnt, b0, bLast, x0);
    uint32_t myRows = ws.cnt * s.s1, rowBytes = s.s2 * 4u, myBytes = myRows * rowBytes;
    bool singleBatch = (x0 + ws.cnt <= s.s0);
    __gm__ const uint8_t* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    __gm__ uint8_t* yGm = reinterpret_cast<__gm__ uint8_t*>(y);
    bool xAl32 = ((reinterpret_cast<uint64_t>(xGm) & 31ULL) == 0ULL);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    PackedDims d = UnpackD012(d012);
    __ubuf__ const int32_t* stUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_ST);
    __ubuf__ const int32_t* stepUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_STEP);

    if (__builtin_expect(singleBatch, 1)) {
        uint32_t j = b0 * 3u;
        int32_t tx = stepUb[j + 0u], ty = stepUb[j + 1u], tz = stepUb[j + 2u];
        int32_t sx = 0, sy = 0, sz = 0;
        CropStart3(stUb[j + 0u], stUb[j + 1u], stUb[j + 2u], tx, ty, tz, d.d0, d.d1, d.d2, sx, sy, sz);
        uint32_t misE = static_cast<uint32_t>(sz) & 7u;
        uint32_t rowBlks = ((misE + s.s2) * 4u + 31u) >> 5;
        uint32_t yStrideBlks = (ty > 0) ? ((d.d2 * static_cast<uint32_t>(ty)) >> 3) : 0u;
        bool fastNat = xAl32 && tz == 1 && (rowBlks == 1u || rowBlks == 2u) &&
                       (s.s1 == 1u || (ty > 0 && yStrideBlks >= rowBlks && (yStrideBlks - rowBlks) <= 65535u)) &&
                       (static_cast<uint64_t>(myRows) * (rowBlks << 5) <= 184320ULL);
        if (__builtin_expect(fastNat, 1)) {
            TinyCropNat32FastVred(xGm, yGm, d, s, b0, x0, ws.start, ws.cnt, sx, sy, sz, tx,
                                  misE, rowBlks, yStrideBlks, myRows, rowBytes, myBytes);
            return;
        }
    }
    TinyCropScalarGmToUbLeaf(xGm, yGm, d.d0, d.d1, d.d2, s.s0, s.s1, s.s2, 4u, ws.start, ws.cnt, b0, x0, stUb, stepUb);
}

static __aicore__ __attribute__((always_inline)) inline bool CheckTinyCropGenFast(
    __ubuf__ const int32_t* stepUb, uint32_t B, uint32_t D2, uint32_t S1, uint32_t elemBytes, int32_t firstTz)
{
    if (firstTz <= 0) {
        return false;
    }
    for (uint32_t bi = 0u; bi < B; ++bi) {
        uint32_t j = bi * 3u;
        int32_t tyi = stepUb[j + 1u];
        if (stepUb[j + 2u] != firstTz) {
            return false;
        }
        if (S1 > 1u && (tyi <= 0 || static_cast<uint64_t>(D2) * static_cast<uint64_t>(tyi) * elemBytes > 0xFFFFFFFFULL)) {
            return false;
        }
    }
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void PackTinyCropGenVred(
    __gm__ uint8_t* dstPtr, uint32_t myRows, uint32_t myBytes, uint32_t S2, uint32_t tzU, uint32_t elemBytes)
{
    constexpr uint32_t UB_MASK = 33536u, UB_PACKED = 65536u;
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    uint32_t rm = 0u;
    for (uint32_t k = 0u; k < S2; ++k) {
        rm |= (1u << (k * tzU));
    }
    uint32_t pat = (elemBytes == 4u) ? (rm | (rm << 8) | (rm << 16) | (rm << 24)) : (rm | (rm << 16));
    uint8_t mReps = static_cast<uint8_t>((((elemBytes == 4u) ? myRows : (myRows << 1)) + 255u) >> 8);
    mReps = (mReps == 0u) ? 1u : mReps;
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(UB_MASK), static_cast<int32_t>(pat), mReps, 1, 1, 8, 8);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);
    RunVreduceV2Count<true>(UB_PACKED, 0u, UB_MASK, static_cast<uint64_t>(myRows) << ((elemBytes == 4u) ? 3u : 4u), elemBytes);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    CopyUbToGm1D(dstPtr, UB_PACKED, myBytes, elemBytes);
}

static __aicore__ __attribute__((always_inline)) inline void RunTinyCropGenFastPath(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm,
    __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    const PackedDims& d, const PackedSliceBF& s, uint32_t b0, uint32_t x0,
    uint32_t pStart, uint32_t pCnt, uint32_t elemBytes, int32_t firstTz,
    uint32_t tzU, uint32_t spanElems, uint32_t spanBytes, bool fastDirect, bool fastStrided)
{
    uint32_t myRows = pCnt * s.s1, rowBytes = s.s2 * elemBytes, myBytes = myRows * rowBytes;
    uint32_t loadBytes = fastDirect ? rowBytes : spanBytes, loadElems = fastDirect ? s.s2 : spanElems;
    uint32_t ubPitch = fastDirect ? Align32(rowBytes) : 32u;
    uint32_t b = b0, cx = x0, ubOff = 0u, remP = pCnt;
    while (remP > 0u) {
        uint32_t takeX = (s.s0 - cx < remP) ? (s.s0 - cx) : remP;
        uint32_t j = b * 3u;
        int32_t tx = stepUb[j + 0u], ty = stepUb[j + 1u], sx = 0, sy = 0, sz = 0;
        CropStart3(stUb[j + 0u], stUb[j + 1u], stUb[j + 2u], tx, ty, firstTz, d.d0, d.d1, d.d2, sx, sy, sz);
        uint32_t yGap = (s.s1 == 1u) ? 0u : static_cast<uint32_t>((static_cast<uint64_t>(d.d2) * static_cast<uint64_t>(ty) - loadElems) * elemBytes);
        int64_t xStrideB = static_cast<int64_t>(tx) * d.d1 * d.d2 * elemBytes;
        int64_t sOff = static_cast<int64_t>(SrcElemOff4(d.d0, d.d1, d.d2, b, sx + static_cast<int32_t>(cx) * tx, sy, sz) * elemBytes);
        for (uint32_t k = 0u; k < takeX; ++k) {
            CopyGmToUbAlign2D(ubOff, xGm + sOff, static_cast<uint16_t>(s.s1), loadBytes, yGap, elemBytes);
            ubOff += s.s1 * ubPitch;
            sOff += xStrideB;
        }
        remP -= takeX; cx = 0u; ++b;
    }
    __gm__ uint8_t* dstPtr = yGm + static_cast<uint64_t>(pStart) * s.s1 * rowBytes;
    if (__builtin_expect(fastStrided || (rowBytes < 32u && myRows >= 4u), 1)) {
        PackTinyCropGenVred(dstPtr, myRows, myBytes, s.s2, tzU, elemBytes);
        return;
    }
    StoreTinyRowsNoVredCold(dstPtr, myRows, rowBytes, myBytes, elemBytes);
}

static __aicore__ __attribute__((always_inline)) inline void TinyCropGenImpl(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work)
{
    PackedDims d = UnpackD012(d012);
    PackedSliceBF s = UnpackS012BF(s012bf);
    WorkSlice32 ws = SplitWork16(work, static_cast<uint32_t>(AscendC::GetBlockIdx()));
    if (ws.cnt == 0u) {
        return;
    }
    uint32_t elemBytes = (s.flags & 2u) ? 2u : 4u;
    __gm__ const uint8_t* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    __gm__ uint8_t* yGm = reinterpret_cast<__gm__ uint8_t*>(y);

    constexpr uint32_t UB_ST = 192000u, UB_STEP = 192256u;
    LoadMetaNat32(UB_ST, UB_STEP, starts, steps, s.b);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    uint32_t b0 = 0u, bLast = 0u, x0 = 0u;
    ResolvePlaneBatchRange(s.b, s.s0, ws.start, ws.cnt, b0, bLast, x0);
    uint32_t myRows = ws.cnt * s.s1;

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    __ubuf__ const int32_t* stUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_ST);
    __ubuf__ const int32_t* stepUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_STEP);

    int32_t firstTz = stepUb[2u];
    bool fastOk = CheckTinyCropGenFast(stepUb, s.b, d.d2, s.s1, elemBytes, firstTz);
    uint32_t tzU = fastOk ? static_cast<uint32_t>(firstTz) : 1u;
    uint32_t spanElems = (s.s2 - 1u) * tzU + 1u;
    uint32_t spanBytes = spanElems * elemBytes;
    bool fastDirect = fastOk && (firstTz == 1);
    bool fastStrided = fastOk && (firstTz > 1) && (spanBytes <= 32u) && (myRows >= 4u);
    if (__builtin_expect(fastDirect || fastStrided, 1)) {
        RunTinyCropGenFastPath(xGm, yGm, stUb, stepUb, d, s, b0, x0, ws.start, ws.cnt,
                               elemBytes, firstTz, tzU, spanElems, spanBytes, fastDirect, fastStrided);
        return;
    }
    TinyCropScalarGmToUbLeaf(xGm, yGm, d.d0, d.d1, d.d2, s.s0, s.s1, s.s2, elemBytes, ws.start, ws.cnt, b0, x0, stUb, stepUb);
}

static __aicore__ __attribute__((always_inline)) inline void Tiny1LargeXPadF32Impl(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012, uint32_t nBlksReps, uint32_t padWord)
{
    PackedDims d = UnpackD012(d012);
    PackedSlice s = UnpackS012(s012);
    constexpr uint32_t UB_OUT = 0u, UB_ST = 2048u, UB_STEP = 2080u;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ int32_t*>(UB_ST),
                    reinterpret_cast<__gm__ int32_t*>(starts), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ int32_t*>(UB_STEP),
                    reinterpret_cast<__gm__ int32_t*>(steps), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    uint16_t nBlks = static_cast<uint16_t>(nBlksReps & 0xFFFFu);
    uint8_t vReps = static_cast<uint8_t>(nBlksReps >> 16);
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(UB_OUT), static_cast<int32_t>(padWord), vReps, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ uint8_t*>(y), reinterpret_cast<__ubuf__ uint8_t*>(UB_OUT),
                    0, 1, nBlks, 0, 0);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    __ubuf__ const int32_t* stUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_ST);
    __ubuf__ const int32_t* stepUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_STEP);
    int32_t s0 = stUb[0u];
    if (s0 < 0) s0 += static_cast<int32_t>(d.d0);
    int32_t s1 = stUb[1u];
    if (s1 < 0) s1 += static_cast<int32_t>(d.d1);
    int32_t s2 = stUb[2u];
    if (s2 < 0) s2 += static_cast<int32_t>(d.d2);
    int32_t t0 = stepUb[0u], t1 = stepUb[1u], t2 = stepUb[2u];
    if (__builtin_expect(IsBatchRangeOob3D(s0, s1, s2, t0, t1, t2, s.s0, s.s1, s.s2, d.d0, d.d1, d.d2), 1)) {
        return;
    }
    Tiny1LargeXPadFallback(x, y, d.d0, d.d1, d.d2, s.s0, s.s1, s.s2, s0, s1, s2, t0, t1, t2, nBlks);
}

static __aicore__ __attribute__((always_inline)) inline bool CheckTinyLargeXAllPad(
    __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    const PackedDims& d, const PackedSliceBF& s)
{
#pragma clang loop unroll(disable)
    for (uint32_t b = 0u; b < s.b; ++b) {
        uint32_t j = b * 3u;
        int32_t s0 = stUb[j + 0u];
        if (s0 < 0) s0 += static_cast<int32_t>(d.d0);
        int32_t s1 = stUb[j + 1u];
        if (s1 < 0) s1 += static_cast<int32_t>(d.d1);
        int32_t s2 = stUb[j + 2u];
        if (s2 < 0) s2 += static_cast<int32_t>(d.d2);
        if (!IsBatchRangeOob3D(s0, s1, s2, stepUb[j + 0u], stepUb[j + 1u], stepUb[j + 2u],
                               s.s0, s.s1, s.s2, d.d0, d.d1, d.d2)) {
            return false;
        }
    }
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void CopyTinyLargeXPadRow(
    __gm__ const uint8_t* xGm, uint32_t ubOut, const PackedDims& d, uint32_t S2,
    uint32_t b, int64_t ix, int64_t iy, int32_t sz, int64_t tz,
    bool vxy, uint32_t elemBytes, uint32_t padWord, uint32_t& outIdx)
{
    uint16_t pad16 = static_cast<uint16_t>(padWord & 0xFFFFu);
    int64_t iz = static_cast<int64_t>(sz);
#pragma clang loop unroll(disable)
    for (uint32_t z0 = 0u; z0 < S2; ++z0) {
        bool v = vxy && (iz >= 0 && iz < static_cast<int64_t>(d.d2));
        if (elemBytes == 4u) {
            reinterpret_cast<__ubuf__ uint32_t*>(ubOut)[outIdx++] = v
                ? reinterpret_cast<__gm__ const uint32_t*>(xGm)[SrcElemOff4(d.d0, d.d1, d.d2, b,
                    static_cast<int32_t>(ix), static_cast<int32_t>(iy), static_cast<int32_t>(iz))]
                : padWord;
        } else {
            reinterpret_cast<__ubuf__ uint16_t*>(ubOut)[outIdx++] = v
                ? reinterpret_cast<__gm__ const uint16_t*>(xGm)[SrcElemOff4(d.d0, d.d1, d.d2, b,
                    static_cast<int32_t>(ix), static_cast<int32_t>(iy), static_cast<int32_t>(iz))]
                : pad16;
        }
        iz += tz;
    }
}

static __aicore__ __attribute__((always_inline)) inline void CopyTinyLargeXPadBatch(
    __gm__ const uint8_t* xGm, uint32_t ubOut, __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    const PackedDims& d, const PackedSliceBF& s, uint32_t b, uint32_t elemBytes, uint32_t padWord, uint32_t& outIdx)
{
    int32_t sx = 0, sy = 0, sz = 0;
    int64_t tx = 0, ty = 0, tz = 0;
    LoadNormBatchStartsSteps(stUb, stepUb, b, d, sx, sy, sz, tx, ty, tz);
    int64_t ix = static_cast<int64_t>(sx);
#pragma clang loop unroll(disable)
    for (uint32_t x0 = 0u; x0 < s.s0; ++x0) {
        bool vx = (ix >= 0 && ix < static_cast<int64_t>(d.d0));
        int64_t iy = static_cast<int64_t>(sy);
#pragma clang loop unroll(disable)
        for (uint32_t y0 = 0u; y0 < s.s1; ++y0) {
            bool vxy = vx && (iy >= 0 && iy < static_cast<int64_t>(d.d1));
            CopyTinyLargeXPadRow(xGm, ubOut, d, s.s2, b, ix, iy, sz, tz, vxy, elemBytes, padWord, outIdx);
            iy += ty;
        }
        ix += tx;
    }
}

static __aicore__ __attribute__((always_inline)) inline void RunTinyLargeXPadScalarFallback(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm, __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    const PackedDims& d, const PackedSliceBF& s, uint32_t elemBytes, uint32_t totalBytes, uint32_t padWord, bool yAl32)
{
    if (yAl32) {
        pipe_barrier(PIPE_MTE3);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    } else {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    }
    uint32_t outIdx = 0u;
#pragma clang loop unroll(disable)
    for (uint32_t b = 0u; b < s.b; ++b) {
        CopyTinyLargeXPadBatch(xGm, 0u, stUb, stepUb, d, s, b, elemBytes, padWord, outIdx);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    CopyUbToGm1D(yGm, 0u, totalBytes, elemBytes);
}

static __aicore__ __attribute__((always_inline)) inline void TinyLargeXPadImpl(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint32_t padWord)
{
    PackedDims d = UnpackD012(d012);
    PackedSliceBF s = UnpackS012BF(s012bf);
    __gm__ const uint8_t* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    __gm__ uint8_t* yGm = reinterpret_cast<__gm__ uint8_t*>(y);

    constexpr uint32_t UB_OUT = 0u, UB_ST = 2560u, UB_STEP = 2816u;
    uint32_t elemBytes = (s.flags & 2u) ? 2u : 4u;
    uint32_t totalBytes = s.b * s.s0 * s.s1 * s.s2 * elemBytes;
    bool yAl32 = (((reinterpret_cast<uint64_t>(yGm) | static_cast<uint64_t>(totalBytes)) & 31ULL) == 0ULL);

    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(UB_OUT), static_cast<int32_t>(padWord),
               static_cast<uint8_t>((totalBytes + 255u) >> 8), 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    LoadMetaNat32(UB_ST, UB_STEP, starts, steps, s.b);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    if (__builtin_expect(yAl32, 1)) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(yGm, reinterpret_cast<__ubuf__ uint8_t*>(UB_OUT), 0, 1, static_cast<uint16_t>(totalBytes >> 5), 0, 0);
    }

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    __ubuf__ const int32_t* stUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_ST);
    __ubuf__ const int32_t* stepUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_STEP);
    if (__builtin_expect(CheckTinyLargeXAllPad(stUb, stepUb, d, s), 1)) {
        if (!__builtin_expect(yAl32, 1)) {
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            CopyUbToGm1D(yGm, UB_OUT, totalBytes, elemBytes);
        }
        return;
    }
    RunTinyLargeXPadScalarFallback(xGm, yGm, stUb, stepUb, d, s, elemBytes, totalBytes, padWord, yAl32);
}

#endif // !BODY_CPU_MODE && !__DAV_C220_CUBE__

} // namespace body_v6
