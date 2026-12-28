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

static __aicore__ __attribute__((always_inline)) inline void SwapRealMatRows(
    Real M[9], int32_t r0, int32_t r1)
{
    if (r0 == r1) return;
    for (int32_t j = 0; j < 3; ++j) {
        Real tmp = M[r0 * 3 + j];
        M[r0 * 3 + j] = M[r1 * 3 + j];
        M[r1 * 3 + j] = tmp;
    }
}

static __aicore__ __attribute__((always_inline)) inline void RealLuFactorStep(
    Real LU[9], Real invDiag[3], int32_t pivot[3], Real one, int32_t k)
{
    int32_t p = k;
    uint64_t largest = LU[k * 3 + k].bits & ~(1ULL << 63);
    for (int32_t i = k + 1; i < 3; ++i) {
        uint64_t magnitude = LU[i * 3 + k].bits & ~(1ULL << 63);
        if (magnitude > largest) { largest = magnitude; p = i; }
    }
    pivot[k] = p;
    SwapRealMatRows(LU, k, p);
    invDiag[k] = RealDiv(one, LU[k * 3 + k]);
    for (int32_t i = k + 1; i < 3; ++i) {
        LU[i * 3 + k] = RealMul(LU[i * 3 + k], invDiag[k]);
    }
    for (int32_t j = k + 1; j < 3; ++j) {
        for (int32_t i = k + 1; i < 3; ++i) {
            LU[i * 3 + j] = RealFma(-LU[i * 3 + k], LU[k * 3 + j], LU[i * 3 + j]);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void RealLuSolveCol(
    const Real LU[9], const Real invDiag[3], Real RI[9], int32_t j)
{
    for (int32_t k = 0; k < 3; ++k) {
        if (RI[k * 3 + j].IsZero()) continue;
        for (int32_t i = k + 1; i < 3; ++i) {
            RI[i * 3 + j] = RealFma(-LU[i * 3 + k], RI[k * 3 + j], RI[i * 3 + j]);
        }
    }
    for (int32_t k = 2; k >= 0; --k) {
        if (RI[k * 3 + j].IsZero()) continue;
        RI[k * 3 + j] = RealMul(RI[k * 3 + j], invDiag[k]);
        for (int32_t i = 0; i < k; ++i) {
            RI[i * 3 + j] = RealFma(-LU[i * 3 + k], RI[k * 3 + j], RI[i * 3 + j]);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void InvertRealBoxTric(
    const Real RL[9], Real RI[9])
{
    Real LU[9];
    Real invDiag[3];
    int32_t pivot[3];
    Real one = RealFromF(1.0f);
    for (int32_t t = 0; t < 9; ++t) {
        LU[t] = RL[t];
        RI[t] = (t % 4 == 0) ? one : Real();
    }
    for (int32_t k = 0; k < 3; ++k) {
        RealLuFactorStep(LU, invDiag, pivot, one, k);
    }
    for (int32_t k = 0; k < 3; ++k) {
        SwapRealMatRows(RI, k, pivot[k]);
    }
    for (int32_t j = 0; j < 3; ++j) {
        RealLuSolveCol(LU, invDiag, RI, j);
    }
}

__attribute__((noinline)) __aicore__ inline void EnsureRealBoxRaw(
    const float L[9], bool isOrtho, float rc, bool& realReady)
{
    if (realReady) return;
    Real RL[9], RI[9];
    for (int32_t t = 0; t < 9; ++t) RL[t] = RealFromF(L[t]);
    if (isOrtho) {
        Real one = RealFromF(1.0f);
        for (int32_t t = 0; t < 9; ++t) RI[t] = Real();
        RI[0] = RealDiv(one, RL[0]);
        RI[4] = (RL[4] == RL[0]) ? RI[0] : RealDiv(one, RL[4]);
        RI[8] = (RL[8] == RL[0]) ? RI[0] : ((RL[8] == RL[4]) ? RI[4] : RealDiv(one, RL[8]));
    } else {
        InvertRealBoxTric(RL, RI);
    }
    __ubuf__ uint64_t* uRL = UbU64(UB_REAL_RL);
    __ubuf__ uint64_t* uRI = UbU64(UB_REAL_RI);
    for (int32_t t = 0; t < 9; ++t) {
        uRL[t] = RL[t].bits;
        uRI[t] = RI[t].bits;
    }
    Real rcR = RealFromF(rc);
    UbU64(UB_REAL_RC2)[0] = RealMul(rcR, rcR).bits;
    realReady = true;
}

static __aicore__ __attribute__((always_inline)) inline Real ExactPairRealOrthoAxis(
    float a, float b, uint64_t riBits, uint64_t rlBits)
{
    if (a == b) return Real();
    Real ri, rl;
    ri.bits = riBits;
    rl.bits = rlBits;
    Real ra = RealFromF(a), rb = RealFromF(b);
    Real df = RealAdd(RealMul(ra, ri), -RealMul(rb, ri));
    df = RealAdd(df, -RealFromF(static_cast<float>(RoundReal(df))));
    return RealMul(df, rl);
}

static __aicore__ __attribute__((always_inline)) inline void ExactPairRealTricDv(
    const __ubuf__ uint64_t* uRL, const __ubuf__ uint64_t* uRI,
    float xi, float yi, float zi, float xj, float yj, float zj, Real dv[3])
{
    Real df[3];
    Real rx = RealFromF(xi), ry = RealFromF(yi), rz = RealFromF(zi);
    Real ux = RealFromF(xj), uy = RealFromF(yj), uz = RealFromF(zj);
    for (int32_t t = 0; t < 3; ++t) {
        Real r0, r3, r6;
        r0.bits = uRI[t]; r3.bits = uRI[t + 3]; r6.bits = uRI[t + 6];
        Real fi = RealFma(rz, r6, RealFma(ry, r3, RealMul(rx, r0)));
        Real fj = RealFma(uz, r6, RealFma(uy, r3, RealMul(ux, r0)));
        df[t] = RealAdd(fi, -fj);
        df[t] = RealAdd(df[t], -RealFromF(static_cast<float>(RoundReal(df[t]))));
    }
    for (int32_t t = 0; t < 3; ++t) {
        Real l0, l3, l6;
        l0.bits = uRL[t]; l3.bits = uRL[t + 3]; l6.bits = uRL[t + 6];
        dv[t] = RealFma(df[2], l6, RealFma(df[1], l3, RealMul(df[0], l0)));
    }
}

__attribute__((noinline)) __aicore__ inline bool ExactPairRealRaw(
    const float L[9], bool isOrtho, float rc, bool& realReady,
    float xi, float yi, float zi,
    float xj, float yj, float zj,
    float seedDist, float& outDist)
{
    EnsureRealBoxRaw(L, isOrtho, rc, realReady);
    const __ubuf__ uint64_t* uRL = UbU64(UB_REAL_RL);
    const __ubuf__ uint64_t* uRI = UbU64(UB_REAL_RI);
    Real rcSqReal;
    rcSqReal.bits = UbU64(UB_REAL_RC2)[0];
    Real dv[3];
    if (isOrtho) {
        dv[0] = ExactPairRealOrthoAxis(xi, xj, uRI[0], uRL[0]);
        dv[1] = ExactPairRealOrthoAxis(yi, yj, uRI[4], uRL[4]);
        dv[2] = ExactPairRealOrthoAxis(zi, zj, uRI[8], uRL[8]);
    } else {
        ExactPairRealTricDv(uRL, uRI, xi, yi, zi, xj, yj, zj, dv);
    }
    Real sq = dv[0].IsZero() ? Real() : RealMul(dv[0], dv[0]);
    if (!dv[1].IsZero()) sq = RealAdd(sq, RealMul(dv[1], dv[1]));
    if (!dv[2].IsZero()) sq = RealAdd(sq, RealMul(dv[2], dv[2]));
    if (!(sq < rcSqReal)) {
        outDist = PosInfF();
        return false;
    }
    if (!sq.IsZero() && sq.Exp() < -250) {
        union { uint32_t u; float f; } cv;
        cv.u = TinyRootToF32Bits(TinyRootReal(sq));
        outDist = cv.f;
        return true;
    }
    outDist = RootReal(sq, seedDist);
    return true;
}

}  // namespace neighbor_v5
