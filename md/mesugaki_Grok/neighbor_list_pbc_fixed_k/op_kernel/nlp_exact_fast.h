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

__attribute__((noinline)) __aicore__ inline bool ExactPairWideWrapK(
    FastBox& fb, float xi, float yi, float zi, float xj, float yj, float zj,
    int32_t& k0, int32_t& k1, int32_t& k2)
{
    EnsureBoxInvW(fb);
    Wide dfW[3];
    if (fb.isOrtho) {
        dfW[0] = SubW(MulW(W(xi), {fb.inv[0], fb.invL[0]}), MulW(W(xj), {fb.inv[0], fb.invL[0]}));
        dfW[1] = SubW(MulW(W(yi), {fb.inv[4], fb.invL[4]}), MulW(W(yj), {fb.inv[4], fb.invL[4]}));
        dfW[2] = SubW(MulW(W(zi), {fb.inv[8], fb.invL[8]}), MulW(W(zj), {fb.inv[8], fb.invL[8]}));
    } else {
        for (int32_t t = 0; t < 3; ++t) {
            Wide i0 = {fb.inv[t], fb.invL[t]};
            Wide i3 = {fb.inv[t + 3], fb.invL[t + 3]};
            Wide i6 = {fb.inv[t + 6], fb.invL[t + 6]};
            Wide fi = AddW(AddW(MulW(W(xi), i0), MulW(W(yi), i3)), MulW(W(zi), i6));
            Wide fj = AddW(AddW(MulW(W(xj), i0), MulW(W(yj), i3)), MulW(W(zj), i6));
            dfW[t] = SubW(fi, fj);
        }
    }
    float mxDf = AbsF(dfW[0].h);
    if (AbsF(dfW[1].h) > mxDf) mxDf = AbsF(dfW[1].h);
    if (AbsF(dfW[2].h) > mxDf) mxDf = AbsF(dfW[2].h);
    float halfBand = 1e-5f + 1e-9f * mxDf * fb.condEst;
    if (mxDf < 65536.0f && halfBand < 0.01f) {
        k0 = RoundEvenToI32(dfW[0].h);
        k1 = RoundEvenToI32(dfW[1].h);
        k2 = RoundEvenToI32(dfW[2].h);
        Wide r0 = SubW(dfW[0], W(static_cast<float>(k0)));
        Wide r1 = SubW(dfW[1], W(static_cast<float>(k1)));
        Wide r2 = SubW(dfW[2], W(static_cast<float>(k2)));
        float lim = 0.5f - halfBand;
        return (!fb.needHalf[0] || AbsF(r0.h) < lim) &&
               (!fb.needHalf[1] || AbsF(r1.h) < lim) &&
               (!fb.needHalf[2] || AbsF(r2.h) < lim);
    }
    return false;
}

__aicore__ __attribute__((always_inline)) inline void AddExactScaledW(
    Wide& acc, bool& isExact, int32_t k, float L)
{
    Wide prod = MulW(W(static_cast<float>(-k)), W(L));
    if (isExact && prod.l == 0.0f) {
        Wide s = AddW(W(acc.h), W(prod.h));
        Wide e = AddW(W(s.l), W(acc.l));
        if (e.l == 0.0f) {
            acc = AddW(W(s.h), W(e.h));
            return;
        }
    }
    isExact = false;
    acc = AddW(acc, prod);
}

static __aicore__ __attribute__((always_inline)) inline int32_t FastWrapSignI32(float df)
{
    if (df > 0.5f) return 1;
    if (df < -0.5f) return -1;
    return 0;
}

static __aicore__ __attribute__((always_inline)) inline bool FastWrapKIsSafe(
    const FastBox& fb, const float df[3], const int32_t ks[3])
{
    if (fb.highCond) return false;
    for (int32_t ax = 0; ax < 3; ++ax) {
        if (!(AbsF(df[ax]) < 1.49f)) return false;
        if (fb.needHalf[ax] && !(AbsF(df[ax] - static_cast<float>(ks[ax])) < 0.495f)) return false;
    }
    return true;
}

static __aicore__ __attribute__((always_inline)) inline bool ExactPairResolveWrapK(
    FastBox& fb, Wide dx, Wide dy, Wide dz,
    float xi, float yi, float zi, float xj, float yj, float zj,
    int32_t ks[3])
{
    float df[3];
    if (fb.isOrtho) {
        df[0] = dx.h * fb.inv[0];
        df[1] = dy.h * fb.inv[4];
        df[2] = dz.h * fb.inv[8];
    } else {
        df[0] = dx.h * fb.inv[0] + dy.h * fb.inv[3] + dz.h * fb.inv[6];
        df[1] = dx.h * fb.inv[1] + dy.h * fb.inv[4] + dz.h * fb.inv[7];
        df[2] = dx.h * fb.inv[2] + dy.h * fb.inv[5] + dz.h * fb.inv[8];
    }
    ks[0] = FastWrapSignI32(df[0]);
    ks[1] = FastWrapSignI32(df[1]);
    ks[2] = FastWrapSignI32(df[2]);
    if (FastWrapKIsSafe(fb, df, ks)) return true;
    return ExactPairWideWrapK(fb, xi, yi, zi, xj, yj, zj, ks[0], ks[1], ks[2]);
}

static __aicore__ __attribute__((always_inline)) inline void ExactPairApplyShifts(
    const FastBox& fb, const int32_t ks[3], Wide dW[3], bool dEx[3])
{
    if (fb.isOrtho) {
        float diagL[3] = {fb.L[0], fb.L[4], fb.L[8]};
#pragma clang loop unroll(disable)
        for (int32_t a = 0; a < 3; ++a) {
            if (ks[a] != 0) AddExactScaledW(dW[a], dEx[a], ks[a], diagL[a]);
        }
        return;
    }
#pragma clang loop unroll(disable)
    for (int32_t r = 0; r < 3; ++r) {
        if (ks[r] == 0) continue;
#pragma clang loop unroll(disable)
        for (int32_t a = 0; a < 3; ++a) {
            float lv = fb.L[r * 3 + a];
            if (lv != 0.0f) AddExactScaledW(dW[a], dEx[a], ks[r], lv);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline bool ExactPairCheckTrivialAxes(
    const Wide dW[3], const bool dEx[3], float rc, bool& keep, float& outDist)
{
    int32_t nzAx = 0;
    int32_t lastAx = 0;
    for (int32_t a = 0; a < 3; ++a) {
        if (dW[a].h != 0.0f || dW[a].l != 0.0f) { ++nzAx; lastAx = a; }
    }
    if (nzAx == 0) {
        keep = (0.0f < rc);
        outDist = keep ? 0.0f : PosInfF();
        return true;
    }
    if (nzAx == 1 && dEx[lastAx]) {
        Wide av = dW[lastAx];
        if (av.h < 0.0f || (av.h == 0.0f && av.l < 0.0f)) { av.h = -av.h; av.l = -av.l; }
        keep = (av.h < rc) || (av.h == rc && av.l < 0.0f);
        outDist = keep ? av.h : PosInfF();
        return true;
    }
    return false;
}

static __aicore__ __attribute__((always_inline)) inline bool ExactPairRefineMidpointRoot(
    Wide sq, Wide root, uint32_t rawU, float expVal, bool lowerBinade, float& outDist)
{
    float exactHalf = expVal * (lowerBinade ? 2.98023223876953125e-8f : 5.9604644775390625e-8f);
    Wide midW = {root.h, (root.l >= 0.0f) ? exactHalf : -exactHalf};
    Wide dMid = SubW(sq, MulW(midW, midW));
    if (!(AbsF(dMid.h) > sq.h * 1e-11f)) return false;
    union { float f; uint32_t u; } ru;
    ru.u = rawU;
    if (root.l >= 0.0f && dMid.h > 0.0f) ++ru.u;
    else if (root.l < 0.0f && dMid.h < 0.0f) --ru.u;
    outDist = ru.f < 0.0f ? 0.0f : ru.f;
    return true;
}

static __aicore__ __attribute__((always_inline)) inline bool ExactPairRoundRoot(
    Wide sq, float seedDist, float& outDist)
{
    if (!(sq.h > 0.0f)) return false;
    float q = seedDist;
    if (!(q > 0.0f) || AbsF(q * q - sq.h) > sq.h * 1e-3f) q = ScalarSqrtApprox(sq.h);
    Wide rem = SubW(sq, MulW(W(q), W(q)));
    Wide root = AddW(W(q), W((rem.h + rem.l) / (2.0f * q)));
    union { float f; uint32_t u; } eu;
    eu.f = root.h;
    bool lowerBinade = ((eu.u & 0x7fffffu) == 0u && root.l < 0.0f);
    uint32_t rawU = eu.u;
    eu.u &= 0x7f800000u;
    float ulpHalf = eu.f * (lowerBinade ? 2.980172e-8f : 5.960345e-8f);
    if (AbsF(root.l) <= ulpHalf) {
        outDist = root.h < 0.0f ? 0.0f : root.h;
        return true;
    }
    if (!(root.h > 0.0f && eu.u >= 0x01000000u && eu.u < 0x7f000000u)) return false;
    return ExactPairRefineMidpointRoot(sq, root, rawU, eu.f, lowerBinade, outDist);
}

static __aicore__ __attribute__((always_inline)) inline bool ExactPairEvalWideSq(
    const Wide dW[3], float rc, float seedDist, bool& keep, float& outDist)
{
    Wide p0 = MulW(dW[0], dW[0]);
    Wide p1 = MulW(dW[1], dW[1]);
    Wide p2 = MulW(dW[2], dW[2]);
    Wide s01 = AddW(p0, p1);
    Wide sq = AddW(s01, p2);
    Wide rc2W = MulW(W(rc), W(rc));
    Wide edge = SubW(sq, rc2W);
    float edgeEps = rc2W.h * 1e-10f + 1e-12f;
    bool exactZeroLow = (dW[0].l == 0.0f && dW[1].l == 0.0f && dW[2].l == 0.0f &&
                         p0.l == 0.0f && p1.l == 0.0f && p2.l == 0.0f &&
                         s01.l == 0.0f && sq.l == 0.0f && rc2W.l == 0.0f);
    if (exactZeroLow && sq.h == rc2W.h) {
        outDist = PosInfF();
        keep = false;
        return true;
    }
    if (AbsF(edge.h) < edgeEps) return false;
    if (edge.h >= 0.0f) {
        outDist = PosInfF();
        keep = false;
        return true;
    }
    if (ExactPairRoundRoot(sq, seedDist, outDist)) {
        keep = true;
        return true;
    }
    return false;
}

__attribute__((noinline)) __aicore__ inline bool ExactPairFastRaw(
    FastBox& fb,
    float xi, float yi, float zi,
    float xj, float yj, float zj,
    float seedDist, float& outDist)
{
    Wide dx = SubW(W(xi), W(xj));
    Wide dy = SubW(W(yi), W(yj));
    Wide dz = SubW(W(zi), W(zj));
    int32_t ks[3];
    if (ExactPairResolveWrapK(fb, dx, dy, dz, xi, yi, zi, xj, yj, zj, ks)) {
        Wide dW[3] = {dx, dy, dz};
        bool dEx[3] = {true, true, true};
        ExactPairApplyShifts(fb, ks, dW, dEx);
        bool keep = false;
        if (ExactPairCheckTrivialAxes(dW, dEx, fb.rc, keep, outDist)) return keep;
        if (ExactPairEvalWideSq(dW, fb.rc, seedDist, keep, outDist)) return keep;
    }
    return ExactPairRealRaw(fb.L, fb.isOrtho, fb.rc, fb.realReady,
                            xi, yi, zi, xj, yj, zj, seedDist, outDist);
}

static __aicore__ __attribute__((always_inline)) inline void SortTieRunScalar(
    __ubuf__ int32_t* si, int32_t pos, int32_t len)
{
    if (len == 2) {
        int32_t a = si[pos], b = si[pos + 1];
        if (a > b) { si[pos] = b; si[pos + 1] = a; }
        return;
    }
    if (len == 3) {
        int32_t a = si[pos], b = si[pos + 1], c = si[pos + 2];
        if (a > b) { int32_t t = a; a = b; b = t; }
        if (b > c) { int32_t t = b; b = c; c = t; }
        if (a > b) { int32_t t = a; a = b; b = t; }
        si[pos] = a; si[pos + 1] = b; si[pos + 2] = c;
        return;
    }
    for (int32_t a = 1; a < len; ++a) {
        int32_t v = si[pos + a];
        int32_t p = a - 1;
        while (p >= 0 && si[pos + p] > v) { si[pos + p + 1] = si[pos + p]; --p; }
        si[pos + p + 1] = v;
    }
}

__aicore__ __attribute__((always_inline)) inline void SortExactTiesFast(
    __ubuf__ int32_t* si, uint32_t tieMask, int32_t vCnt)
{
    if (vCnt <= 1) return;
    tieMask &= (vCnt >= 32) ? 0x7FFFFFFFu : ((1u << (vCnt - 1)) - 1u);
    while (tieMask != 0u) {
        int32_t pos = __builtin_ctz(tieMask);
        uint32_t shifted = tieMask >> pos;
        int32_t runBits = __builtin_ctz(~shifted);
        int32_t nxt = pos + runBits + 1;
        if (nxt > vCnt) nxt = vCnt;
        if (pos + runBits >= 32) tieMask = 0u;
        else tieMask &= ~(((1u << runBits) - 1u) << pos);
        SortTieRunScalar(si, pos, nxt - pos);
    }
}

}  // namespace neighbor_v5
