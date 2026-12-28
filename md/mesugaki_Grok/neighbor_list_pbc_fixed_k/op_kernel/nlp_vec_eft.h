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

__aicore__ __attribute__((always_inline)) inline void BuildStride3Masks(
    uint32_t m0, uint32_t m1, uint32_t m2, int32_t maxLen)
{
    constexpr uint64_t P0 = 0x9249249249249249ULL;
    constexpr uint64_t P1 = 0x2492492492492492ULL;
    constexpr uint64_t P2 = 0x4924924924924924ULL;
    int32_t words = (maxLen * 3 + 63) >> 6;
    int32_t triplets = (words + 2) / 3;
    __ubuf__ uint64_t* p0 = UbU64(m0);
    __ubuf__ uint64_t* p1 = UbU64(m1);
    __ubuf__ uint64_t* p2 = UbU64(m2);
    for (int32_t i = 0; i < triplets; ++i) {
        uint32_t d = static_cast<uint32_t>(i * 3);
        p0[d + 0u] = P0; p0[d + 1u] = P2; p0[d + 2u] = P1;
        p1[d + 0u] = P1; p1[d + 1u] = P0; p1[d + 2u] = P2;
        p2[d + 0u] = P2; p2[d + 1u] = P1; p2[d + 2u] = P0;
    }
}

__aicore__ __attribute__((always_inline)) inline void BuildIotaI32AndF32(
    uint32_t idxI32Off, uint32_t idxF32Off, int32_t maxLen)
{
    int32_t seedPairs = (maxLen < 64) ? ((maxLen + 1) >> 1) : 32;
    __ubuf__ uint64_t* p = UbU64(idxI32Off);
    for (int32_t i = 0; i < seedPairs; ++i) {
        uint64_t lo = static_cast<uint64_t>(i * 2);
        p[i] = lo | ((lo + 1ULL) << 32);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    set_mask_norm();
    ResetMaskAll();
    for (int32_t step = 64; step <= 2048; step <<= 1) {
        if (maxLen <= step) break;
        int32_t cnt = maxLen - step;
        if (cnt > step) cnt = step;
        vadds(UbI32(idxI32Off + static_cast<uint32_t>(step) * 4u),
              UbI32(idxI32Off), step, static_cast<uint8_t>((cnt + 63) >> 6), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (idxF32Off != 0xFFFFFFFFu) {
        uint8_t reps = static_cast<uint8_t>((maxLen + 63) >> 6);
        vconv_s322f32(UbF32(idxF32Off), UbI32(idxI32Off), reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ __attribute__((always_inline)) inline void Deinterleave3F32(
    uint32_t rawOff, uint32_t xOff, uint32_t yOff, uint32_t zOff,
    uint32_t m0, uint32_t m1, uint32_t m2, int32_t count)
{
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(count * 3));
    vreducev2(UbU32(xOff), UbU32(rawOff), UbU32(m0), 1, 1, 0, 8, 0);
    vreducev2(UbU32(yOff), UbU32(rawOff), UbU32(m1), 1, 1, 0, 8, 0);
    vreducev2(UbU32(zOff), UbU32(rawOff), UbU32(m2), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void VecFinishTwoSumW(
    uint32_t dstH, uint32_t dstL, uint32_t pOff, uint32_t eOff, uint32_t tmpOff, uint8_t reps)
{
    pipe_barrier(PIPE_V);
    vadd(UbF32(dstH), UbF32(pOff), UbF32(eOff), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(tmpOff), UbF32(dstH), UbF32(pOff), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(dstL), UbF32(eOff), UbF32(tmpOff), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void VecMulScalarW(
    uint32_t dstH, uint32_t dstL, uint32_t aVec,
    float bh, float bl,
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, uint8_t reps)
{
    float cb = 4097.0f * bh;
    float bhi = cb - (cb - bh);
    float blo = bh - bhi;
    vmuls(UbF32(t0), UbF32(aVec), 4097.0f, reps, 1, 1, 8, 8);
    vmuls(UbF32(t3), UbF32(aVec), bh, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(t1), UbF32(t0), UbF32(aVec), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(t0), UbF32(t0), UbF32(t1), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(t1), UbF32(aVec), UbF32(t0), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32(t2), UbF32(t0), bhi, reps, 1, 1, 8, 8);
    vmuls(UbF32(dstL), UbF32(t0), blo, reps, 1, 1, 8, 8);
    vmuls(UbF32(t0), UbF32(t1), bhi, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(t2), UbF32(t2), UbF32(t3), reps, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32(t1), UbF32(t1), blo, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(t2), UbF32(t2), UbF32(dstL), reps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(t0), UbF32(t0), UbF32(t1), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(t2), UbF32(t2), UbF32(t0), reps, 1, 1, 1, 8, 8, 8);
    if (bl != 0.0f) {
        vmuls(UbF32(t1), UbF32(aVec), bl, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(UbF32(t2), UbF32(t2), UbF32(t1), reps, 1, 1, 1, 8, 8, 8);
    }
    VecFinishTwoSumW(dstH, dstL, t3, t2, t0, reps);
}

__aicore__ __attribute__((always_inline)) inline void VecAddW(
    uint32_t dstH, uint32_t dstL,
    uint32_t ah, uint32_t al, uint32_t bh, uint32_t bl,
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, uint8_t reps)
{
    vadd(UbF32(t0), UbF32(ah), UbF32(bh), reps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(t3), UbF32(al), UbF32(bl), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(t1), UbF32(t0), UbF32(ah), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(t2), UbF32(t0), UbF32(t1), reps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(t1), UbF32(bh), UbF32(t1), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(t2), UbF32(ah), UbF32(t2), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(t1), UbF32(t1), UbF32(t2), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(t1), UbF32(t1), UbF32(t3), reps, 1, 1, 1, 8, 8, 8);
    VecFinishTwoSumW(dstH, dstL, t0, t1, t2, reps);
}

__aicore__ __attribute__((always_inline)) inline void VecSqrW(
    uint32_t dstH, uint32_t dstL, uint32_t xh, uint32_t xl,
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, uint8_t reps)
{
    vmuls(UbF32(t0), UbF32(xh), 4097.0f, reps, 1, 1, 8, 8);
    vmul(UbF32(t3), UbF32(xh), UbF32(xh), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(t1), UbF32(t0), UbF32(xh), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(t0), UbF32(t0), UbF32(t1), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(t1), UbF32(xh), UbF32(t0), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(UbF32(t2), UbF32(t0), UbF32(t0), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32(dstL), UbF32(t0), UbF32(t1), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32(t1), UbF32(t1), UbF32(t1), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(t2), UbF32(t2), UbF32(t3), reps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(dstL), UbF32(dstL), UbF32(dstL), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(t2), UbF32(t2), UbF32(dstL), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(t2), UbF32(t2), UbF32(t1), reps, 1, 1, 1, 8, 8, 8);
    if (xl != 0xFFFFFFFFu) {
        vmul(UbF32(t0), UbF32(xh), UbF32(xl), reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(UbF32(t0), UbF32(t0), UbF32(t0), reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(UbF32(t2), UbF32(t2), UbF32(t0), reps, 1, 1, 1, 8, 8, 8);
    }
    VecFinishTwoSumW(dstH, dstL, t3, t2, t0, reps);
}

static __aicore__ __attribute__((always_inline)) inline void VecSqrW3SplitPart(
    const uint32_t dh[3], const uint32_t dl[3], const uint32_t xh[3],
    const uint32_t p[3], const uint32_t e[3], uint8_t reps)
{
    for (int32_t k = 0; k < 3; ++k) vmuls(UbF32(dh[k]), UbF32(xh[k]), 4097.0f, reps, 1, 1, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vmul(UbF32(p[k]), UbF32(xh[k]), UbF32(xh[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(dl[k]), UbF32(dh[k]), UbF32(xh[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(dh[k]), UbF32(dh[k]), UbF32(dl[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(dl[k]), UbF32(xh[k]), UbF32(dh[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vmul(UbF32(e[k]), UbF32(dh[k]), UbF32(dh[k]), reps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vmul(UbF32(dh[k]), UbF32(dh[k]), UbF32(dl[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void VecSqrW3FinishPart(
    const uint32_t dh[3], const uint32_t dl[3], const uint32_t xh[3], const uint32_t xl[3],
    const uint32_t p[3], const uint32_t e[3], uint8_t reps)
{
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(e[k]), UbF32(e[k]), UbF32(p[k]), reps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(dh[k]), UbF32(dh[k]), UbF32(dh[k]), reps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vmul(UbF32(dl[k]), UbF32(dl[k]), UbF32(dl[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(e[k]), UbF32(e[k]), UbF32(dh[k]), reps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vmul(UbF32(xl[k]), UbF32(xh[k]), UbF32(xl[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(e[k]), UbF32(e[k]), UbF32(dl[k]), reps, 1, 1, 1, 8, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(xl[k]), UbF32(xl[k]), UbF32(xl[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(e[k]), UbF32(e[k]), UbF32(xl[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(dh[k]), UbF32(p[k]), UbF32(e[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(p[k]), UbF32(dh[k]), UbF32(p[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(dl[k]), UbF32(e[k]), UbF32(p[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void VecSqrW3Parallel(
    uint32_t d0h, uint32_t d0l, uint32_t d1h, uint32_t d1l, uint32_t d2h, uint32_t d2l,
    uint32_t x0h, uint32_t x0l, uint32_t x1h, uint32_t x1l, uint32_t x2h, uint32_t x2l,
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t e0, uint32_t e1, uint32_t e2,
    uint8_t reps)
{
    const uint32_t dh[3] = {d0h, d1h, d2h};
    const uint32_t dl[3] = {d0l, d1l, d2l};
    const uint32_t xh[3] = {x0h, x1h, x2h};
    const uint32_t xl[3] = {x0l, x1l, x2l};
    const uint32_t p[3] = {p0, p1, p2};
    const uint32_t e[3] = {e0, e1, e2};
    VecSqrW3SplitPart(dh, dl, xh, p, e, reps);
    VecSqrW3FinishPart(dh, dl, xh, xl, p, e, reps);
}

__aicore__ __attribute__((always_inline)) inline void VecAdd3WInPlace(
    const uint32_t ah[3], const uint32_t al[3],
    const uint32_t bh[3], const uint32_t bl[3],
    const uint32_t s[3], uint8_t reps)
{
    for (int32_t k = 0; k < 3; ++k) {
        vadd(UbF32(s[k]), UbF32(ah[k]), UbF32(bh[k]), reps, 1, 1, 1, 8, 8, 8);
        vadd(UbF32(bl[k]), UbF32(al[k]), UbF32(bl[k]), reps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(al[k]), UbF32(s[k]), UbF32(ah[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) {
        vsub(UbF32(bh[k]), UbF32(bh[k]), UbF32(al[k]), reps, 1, 1, 1, 8, 8, 8);
        vsub(UbF32(al[k]), UbF32(s[k]), UbF32(al[k]), reps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(al[k]), UbF32(ah[k]), UbF32(al[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(bh[k]), UbF32(bh[k]), UbF32(al[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(bh[k]), UbF32(bh[k]), UbF32(bl[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(ah[k]), UbF32(s[k]), UbF32(bh[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(s[k]), UbF32(ah[k]), UbF32(s[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(al[k]), UbF32(bh[k]), UbF32(s[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void VecMul1x3PrepSplit(
    const uint32_t dH[3], const uint32_t dL[3], uint32_t aVec,
    const float bh[3], float bhi[3], float blo[3],
    uint32_t t0, uint32_t t1, const uint32_t p[3], const uint32_t e[3], uint8_t reps)
{
    for (int32_t k = 0; k < 3; ++k) {
        float cb = 4097.0f * bh[k];
        bhi[k] = cb - (cb - bh[k]);
        blo[k] = bh[k] - bhi[k];
    }
    vmuls(UbF32(t0), UbF32(aVec), 4097.0f, reps, 1, 1, 8, 8);
    for (int32_t k = 0; k < 3; ++k) vmuls(UbF32(p[k]), UbF32(aVec), static_cast<float>(bh[k]), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(t1), UbF32(t0), UbF32(aVec), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(t0), UbF32(t0), UbF32(t1), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(t1), UbF32(aVec), UbF32(t0), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) {
        vmuls(UbF32(e[k]), UbF32(t0), bhi[k], reps, 1, 1, 8, 8);
        vmuls(UbF32(dL[k]), UbF32(t0), blo[k], reps, 1, 1, 8, 8);
        vmuls(UbF32(dH[k]), UbF32(t1), bhi[k], reps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void VecMul1x3Finish(
    const uint32_t dH[3], const uint32_t dL[3], uint32_t aVec,
    const float bl[3], const float blo[3],
    uint32_t t1, const uint32_t p[3], const uint32_t e[3], uint8_t reps)
{
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(e[k]), UbF32(e[k]), UbF32(p[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(e[k]), UbF32(e[k]), UbF32(dL[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) {
        vadd(UbF32(e[k]), UbF32(e[k]), UbF32(dH[k]), reps, 1, 1, 1, 8, 8, 8);
        vmuls(UbF32(dL[k]), UbF32(t1), static_cast<float>(blo[k]), reps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    bool anyBl = (bl[0] != 0.0f || bl[1] != 0.0f || bl[2] != 0.0f);
    for (int32_t k = 0; k < 3; ++k) {
        vadd(UbF32(e[k]), UbF32(e[k]), UbF32(dL[k]), reps, 1, 1, 1, 8, 8, 8);
        if (anyBl) vmuls(UbF32(dL[k]), UbF32(aVec), static_cast<float>(bl[k]), reps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    if (anyBl) {
        for (int32_t k = 0; k < 3; ++k) vadd(UbF32(e[k]), UbF32(e[k]), UbF32(dL[k]), reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    for (int32_t k = 0; k < 3; ++k) vadd(UbF32(dH[k]), UbF32(p[k]), UbF32(e[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(p[k]), UbF32(dH[k]), UbF32(p[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < 3; ++k) vsub(UbF32(dL[k]), UbF32(e[k]), UbF32(p[k]), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void VecMul1x3ScalarW(
    const uint32_t dH[3], const uint32_t dL[3], uint32_t aVec,
    const float bh[3], const float bl[3],
    uint32_t t0, uint32_t t1, const uint32_t p[3], const uint32_t e[3], uint8_t reps)
{
    float bhi[3], blo[3];
    VecMul1x3PrepSplit(dH, dL, aVec, bh, bhi, blo, t0, t1, p, e, reps);
    VecMul1x3Finish(dH, dL, aVec, bl, blo, t1, p, e, reps);
}

static __aicore__ __attribute__((always_inline)) inline void ZeroPadAndDeinterleavePos3(
    uint32_t rawOff, uint32_t xOff, uint32_t yOff, uint32_t zOff,
    uint32_t m0Off, uint32_t m1Off, uint32_t m2Off,
    int32_t N, int32_t nPad, uint8_t nReps)
{
    set_mask_norm();
    ResetMaskAll();
    if (nPad > N) {
        vector_dup(UbF32(xOff), 0.0f, nReps, 1, 1, 8, 8);
        vector_dup(UbF32(yOff), 0.0f, nReps, 1, 1, 8, 8);
        vector_dup(UbF32(zOff), 0.0f, nReps, 1, 1, 8, 8);
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if (nPad > N) pipe_barrier(PIPE_V);
    Deinterleave3F32(rawOff, xOff, yOff, zOff, m0Off, m1Off, m2Off, N);
}

}  // namespace neighbor_v5
