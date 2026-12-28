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

struct FastBox {
    float L[9];
    float inv[9];
    float invL[9];
    float rc;
    float rc2;
    float rcGuard2;
    float maxL;
    float condEst;
    bool isOrtho;
    bool isExactGramOrtho;
    bool isNearOrtho;
    bool highCond;
    bool needHalf[3];
    bool anyNeedHalf;
    bool exactShiftSum;
    bool invWReady;
    bool realReady;
};

__aicore__ __attribute__((always_inline)) inline float ScalarSqrtApprox(float x)
{
    if (x <= 0.0f) return 0.0f;
    union { float f; uint32_t u; } cvt;
    cvt.f = x;
    cvt.u = 0x5f3759dfu - (cvt.u >> 1);
    float r = cvt.f;
#pragma clang loop unroll(disable)
    for (int32_t it = 0; it < 4; ++it) {
        r = r * (1.5f - 0.5f * x * r * r);
    }
    return x * r;
}

__aicore__ __attribute__((always_inline)) inline int32_t RoundEvenToI32(float x)
{
    int32_t k = static_cast<int32_t>(x);
    float rem = x - static_cast<float>(k);
    if (rem > 0.5f || (rem == 0.5f && (k & 1) != 0)) ++k;
    else if (rem < -0.5f || (rem == -0.5f && (k & 1) != 0)) --k;
    return k;
}

__attribute__((noinline)) __aicore__ inline bool CheckExactZeroGram(const float* L)
{
    Wide w01 = AddW(AddW(MulW(W(L[0]), W(L[3])), MulW(W(L[1]), W(L[4]))), MulW(W(L[2]), W(L[5])));
    Wide w02 = AddW(AddW(MulW(W(L[0]), W(L[6])), MulW(W(L[1]), W(L[7]))), MulW(W(L[2]), W(L[8])));
    Wide w12 = AddW(AddW(MulW(W(L[3]), W(L[6])), MulW(W(L[4]), W(L[7]))), MulW(W(L[5]), W(L[8])));
    return (w01.h == 0.0f && w01.l == 0.0f &&
            w02.h == 0.0f && w02.l == 0.0f &&
            w12.h == 0.0f && w12.l == 0.0f);
}

static __aicore__ __attribute__((always_inline)) inline bool CheckExactShiftSum(
    const float* L, float maxL)
{
    if (!(maxL > 0.0f)) return false;
    union { float f; uint32_t u; } cm;
    cm.f = maxL;
    int32_t scaleExp = 19 - (static_cast<int32_t>((cm.u >> 23) & 0xFFu) - 127);
    if (scaleExp < -120 || scaleExp > 120) return false;
    union { float f; uint32_t u; } cs;
    cs.u = static_cast<uint32_t>(scaleExp + 127) << 23;
    float sc = cs.f;
#pragma clang loop unroll(disable)
    for (int32_t t = 0; t < 9; ++t) {
        float v = L[t] * sc;
        if (v != static_cast<float>(static_cast<int32_t>(v))) return false;
    }
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void Invert3x3MatF32(
    const float L[9], float inv[9])
{
    float c0 = L[4] * L[8] - L[5] * L[7];
    float c1 = L[2] * L[7] - L[1] * L[8];
    float c2 = L[1] * L[5] - L[2] * L[4];
    float c3 = L[5] * L[6] - L[3] * L[8];
    float c4 = L[0] * L[8] - L[2] * L[6];
    float c5 = L[2] * L[3] - L[0] * L[5];
    float c6 = L[3] * L[7] - L[4] * L[6];
    float c7 = L[1] * L[6] - L[0] * L[7];
    float c8 = L[0] * L[4] - L[1] * L[3];
    float invDet = 1.0f / (L[0] * c0 + L[1] * c3 + L[2] * c6);
    inv[0] = c0 * invDet; inv[1] = c1 * invDet; inv[2] = c2 * invDet;
    inv[3] = c3 * invDet; inv[4] = c4 * invDet; inv[5] = c5 * invDet;
    inv[6] = c6 * invDet; inv[7] = c7 * invDet; inv[8] = c8 * invDet;
}

static __aicore__ __attribute__((always_inline)) inline void InitFastBoxTricInvAndGram(
    FastBox& fb, bool& exactZeroG)
{
    const float* L = fb.L;
    Invert3x3MatF32(L, fb.inv);
    float n0sq = L[0] * L[0] + L[1] * L[1] + L[2] * L[2];
    float n1sq = L[3] * L[3] + L[4] * L[4] + L[5] * L[5];
    float n2sq = L[6] * L[6] + L[7] * L[7] + L[8] * L[8];
    float g01 = L[0] * L[3] + L[1] * L[4] + L[2] * L[5];
    float g02 = L[0] * L[6] + L[1] * L[7] + L[2] * L[8];
    float g12 = L[3] * L[6] + L[4] * L[7] + L[5] * L[8];
    fb.isNearOrtho = (g01 * g01 <= 1e-12f * n0sq * n1sq &&
                      g02 * g02 <= 1e-12f * n0sq * n2sq &&
                      g12 * g12 <= 1e-12f * n1sq * n2sq);
    exactZeroG = (g01 == 0.0f && g02 == 0.0f && g12 == 0.0f) ? CheckExactZeroGram(L) : false;
}

__aicore__ __attribute__((always_inline)) inline void InitFastBoxTricImpl(FastBox& fb)
{
    bool exactZeroG = false;
    InitFastBoxTricInvAndGram(fb, exactZeroG);
    fb.isExactGramOrtho = exactZeroG;
    fb.anyNeedHalf = false;
    float maxInvN2 = 0.0f;
#pragma clang loop unroll(disable)
    for (int32_t ax = 0; ax < 3; ++ax) {
        float i0 = fb.inv[ax], i1 = fb.inv[ax + 3], i2 = fb.inv[ax + 6];
        float invN2 = i0 * i0 + i1 * i1 + i2 * i2;
        if (invN2 > maxInvN2) maxInvN2 = invN2;
        fb.needHalf[ax] = (!exactZeroG) && (0.245025f <= fb.rcGuard2 * invN2);
        if (fb.needHalf[ax]) fb.anyNeedHalf = true;
    }
    fb.exactShiftSum = CheckExactShiftSum(fb.L, fb.maxL);
    float cond2 = fb.maxL * fb.maxL * maxInvN2;
    fb.highCond = (cond2 > 256.0f);
    fb.condEst = ScalarSqrtApprox(cond2);
    if (fb.condEst < 1.0f) fb.condEst = 1.0f;
}

__attribute__((noinline)) __aicore__ inline void InitFastBoxTric(FastBox& fb)
{
    InitFastBoxTricImpl(fb);
}

static __aicore__ __attribute__((always_inline)) inline void InitFastBoxOrtho(FastBox& fb)
{
    fb.isExactGramOrtho = true;
    fb.isNearOrtho = true;
    fb.highCond = false;
    fb.exactShiftSum = true;
#pragma clang loop unroll(disable)
    for (int32_t t = 0; t < 9; ++t) fb.inv[t] = 0.0f;
    fb.inv[0] = 1.0f / fb.L[0];
    fb.inv[4] = (fb.L[4] == fb.L[0]) ? fb.inv[0] : (1.0f / fb.L[4]);
    fb.inv[8] = (fb.L[8] == fb.L[0]) ? fb.inv[0] : ((fb.L[8] == fb.L[4]) ? fb.inv[4] : (1.0f / fb.L[8]));
    fb.needHalf[0] = false;
    fb.needHalf[1] = false;
    fb.needHalf[2] = false;
    fb.anyNeedHalf = false;
    float maxInv = fb.inv[0];
    if (fb.inv[4] > maxInv) maxInv = fb.inv[4];
    if (fb.inv[8] > maxInv) maxInv = fb.inv[8];
    fb.condEst = fb.maxL * maxInv;
    if (fb.condEst < 1.0f) fb.condEst = 1.0f;
}

template <bool InlineTric = false>
__aicore__ __attribute__((always_inline)) inline void InitFastBox(
    FastBox& fb, const __ubuf__ float* boxUb, float rc)
{
    fb.rc = rc;
    fb.rc2 = rc * rc;
    fb.invWReady = false;
    fb.realReady = false;
    float mx = 0.0f;
#pragma clang loop unroll(disable)
    for (int32_t t = 0; t < 9; ++t) {
        float v = boxUb[t];
        fb.L[t] = v;
        float av = AbsF(v);
        if (av > mx) mx = av;
    }
    fb.maxL = mx;
    fb.isOrtho = (fb.L[1] == 0.0f && fb.L[2] == 0.0f &&
                  fb.L[3] == 0.0f && fb.L[5] == 0.0f &&
                  fb.L[6] == 0.0f && fb.L[7] == 0.0f &&
                  fb.L[0] > 0.0f && fb.L[4] > 0.0f && fb.L[8] > 0.0f);
    float margin = rc * 0.005f + mx * 2e-4f + 0.01f;
    float rg = rc + margin;
    fb.rcGuard2 = rg * rg;
    if (fb.isOrtho) {
        InitFastBoxOrtho(fb);
    } else if (InlineTric) {
        InitFastBoxTricImpl(fb);
    } else {
        InitFastBoxTric(fb);
    }
}

__attribute__((noinline)) __aicore__ inline void EnsureBoxInvW(FastBox& fb)
{
    if (fb.invWReady) return;
    for (int32_t t = 0; t < 9; ++t) fb.invL[t] = 0.0f;
    if (fb.isOrtho) {
        Wide w0 = DivW(W(1.0f), W(fb.L[0]));
        Wide w4 = (fb.L[4] == fb.L[0]) ? w0 : DivW(W(1.0f), W(fb.L[4]));
        Wide w8 = (fb.L[8] == fb.L[0]) ? w0 : ((fb.L[8] == fb.L[4]) ? w4 : DivW(W(1.0f), W(fb.L[8])));
        fb.inv[0] = w0.h; fb.invL[0] = w0.l;
        fb.inv[4] = w4.h; fb.invL[4] = w4.l;
        fb.inv[8] = w8.h; fb.invL[8] = w8.l;
    } else {
        const float* L = fb.L;
        Wide c[9];
        c[0] = SubW(MulW(W(L[4]), W(L[8])), MulW(W(L[5]), W(L[7])));
        c[1] = SubW(MulW(W(L[2]), W(L[7])), MulW(W(L[1]), W(L[8])));
        c[2] = SubW(MulW(W(L[1]), W(L[5])), MulW(W(L[2]), W(L[4])));
        c[3] = SubW(MulW(W(L[5]), W(L[6])), MulW(W(L[3]), W(L[8])));
        c[4] = SubW(MulW(W(L[0]), W(L[8])), MulW(W(L[2]), W(L[6])));
        c[5] = SubW(MulW(W(L[2]), W(L[3])), MulW(W(L[0]), W(L[5])));
        c[6] = SubW(MulW(W(L[3]), W(L[7])), MulW(W(L[4]), W(L[6])));
        c[7] = SubW(MulW(W(L[1]), W(L[6])), MulW(W(L[0]), W(L[7])));
        c[8] = SubW(MulW(W(L[0]), W(L[4])), MulW(W(L[1]), W(L[3])));
        Wide det = AddW(AddW(MulW(W(L[0]), c[0]), MulW(W(L[1]), c[3])), MulW(W(L[2]), c[6]));
        Wide invDet = DivW(W(1.0f), det);
        for (int32_t t = 0; t < 9; ++t) {
            Wide v = MulW(c[t], invDet);
            fb.inv[t] = v.h;
            fb.invL[t] = v.l;
        }
    }
    fb.invWReady = true;
}

static __aicore__ __attribute__((always_inline)) inline void ComputeTricFracPipeV(
    const FastBox& fb, uint32_t xOff, uint32_t yOff, uint32_t zOff,
    uint32_t u0Off, uint32_t u1Off, uint32_t u2Off, uint8_t nReps)
{
    vmuls(UbF32(u0Off), UbF32(xOff), static_cast<float>(fb.inv[0]), nReps, 1, 1, 8, 8);
    vmuls(UbF32(u1Off), UbF32(xOff), static_cast<float>(fb.inv[1]), nReps, 1, 1, 8, 8);
    vmuls(UbF32(u2Off), UbF32(xOff), static_cast<float>(fb.inv[2]), nReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    uint32_t srcP[2] = {yOff, zOff};
#pragma clang loop unroll(disable)
    for (int32_t r = 0; r < 2; ++r) {
        vaxpy(UbF32(u0Off), UbF32(srcP[r]), static_cast<float>(fb.inv[(r + 1) * 3 + 0]), nReps, 1, 1, 8, 8);
        vaxpy(UbF32(u1Off), UbF32(srcP[r]), static_cast<float>(fb.inv[(r + 1) * 3 + 1]), nReps, 1, 1, 8, 8);
        vaxpy(UbF32(u2Off), UbF32(srcP[r]), static_cast<float>(fb.inv[(r + 1) * 3 + 2]), nReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

}  // namespace neighbor_v5
