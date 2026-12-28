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

struct TinyTricMeta {
    float L[9];
    float inv[9];
    bool needH[3];
    bool anyNeedHalf;
};

static __aicore__ __attribute__((always_inline)) inline void TinyTricBuildMeta(
    TinyTricMeta& m, float maxL, float rcGuard2, float& condFast, bool& extremeCond)
{
    using namespace tiny_ub;
    const __ubuf__ float* bx = UbF32(BOX);
    for (int32_t t = 0; t < 9; ++t) m.L[t] = bx[t];
    Invert3x3MatF32(m.L, m.inv);
    const float* L = m.L;
    float g01 = L[0] * L[3] + L[1] * L[4] + L[2] * L[5];
    float g02 = L[0] * L[6] + L[1] * L[7] + L[2] * L[8];
    float g12 = L[3] * L[6] + L[4] * L[7] + L[5] * L[8];
    bool exactG = (g01 == 0.0f && g02 == 0.0f && g12 == 0.0f);
    float n0 = m.inv[0] * m.inv[0] + m.inv[3] * m.inv[3] + m.inv[6] * m.inv[6];
    float n1 = m.inv[1] * m.inv[1] + m.inv[4] * m.inv[4] + m.inv[7] * m.inv[7];
    float n2 = m.inv[2] * m.inv[2] + m.inv[5] * m.inv[5] + m.inv[8] * m.inv[8];
    float maxN2 = n0 > n1 ? n0 : n1;
    if (n2 > maxN2) maxN2 = n2;
    float cond2 = maxL * maxL * maxN2;
    extremeCond = (cond2 > 4096.0f);
    condFast = (cond2 <= 1.0f) ? 1.0f : ((cond2 <= 4.0f) ? 2.0f :
               ((cond2 <= 16.0f) ? 4.0f : ((cond2 <= 64.0f) ? 8.0f :
               ((cond2 <= 256.0f) ? 16.0f : 64.0f))));
    m.needH[0] = (!exactG) && (0.245025f <= rcGuard2 * n0);
    m.needH[1] = (!exactG) && (0.245025f <= rcGuard2 * n1);
    m.needH[2] = (!exactG) && (0.245025f <= rcGuard2 * n2);
    m.anyNeedHalf = m.needH[0] || m.needH[1] || m.needH[2];
}

static __aicore__ __attribute__((always_inline)) inline void TinyTricComputeFracWrap(
    const TinyTricMeta& m)
{
    using namespace tiny_ub;
    vmuls(UbF32(U0), UbF32(PX32), static_cast<float>(m.inv[0]), 1, 1, 1, 8, 8);
    vmuls(UbF32(U1), UbF32(PX32), static_cast<float>(m.inv[1]), 1, 1, 1, 8, 8);
    vmuls(UbF32(U2), UbF32(PX32), static_cast<float>(m.inv[2]), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vaxpy(UbF32(U0), UbF32(PY32), static_cast<float>(m.inv[3]), 1, 1, 1, 8, 8);
    vaxpy(UbF32(U1), UbF32(PY32), static_cast<float>(m.inv[4]), 1, 1, 1, 8, 8);
    vaxpy(UbF32(U2), UbF32(PY32), static_cast<float>(m.inv[5]), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vaxpy(UbF32(U0), UbF32(PZ32), static_cast<float>(m.inv[6]), 1, 1, 1, 8, 8);
    vaxpy(UbF32(U1), UbF32(PZ32), static_cast<float>(m.inv[7]), 1, 1, 1, 8, 8);
    vaxpy(UbF32(U2), UbF32(PZ32), static_cast<float>(m.inv[8]), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32(WM0), UbF32(U0), 0.5f, 1, 1, 1, 8, 8);
    vmuls(UbF32(WM1), UbF32(U1), 0.5f, 1, 1, 1, 8, 8);
    vmuls(UbF32(WM2), UbF32(U2), 0.5f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f32r(UbF32(WM0), UbF32(WM0), 1, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(WM1), UbF32(WM1), 1, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(WM2), UbF32(WM2), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void TinyTricApplyWrapAndBrcb(
    const TinyTricMeta& m, uint8_t brcbReps)
{
    using namespace tiny_ub;
    float lh[9], ll[9];
    for (int32_t t = 0; t < 9; ++t) Split12F(-2.0f * m.L[t], lh[t], ll[t]);
    vaxpy(UbF32(U0), UbF32(WM0), -2.0f, 1, 1, 1, 8, 8);
    vaxpy(UbF32(U1), UbF32(WM1), -2.0f, 1, 1, 1, 8, 8);
    vaxpy(UbF32(U2), UbF32(WM2), -2.0f, 1, 1, 1, 8, 8);
    vmuls(UbF32(SH0), UbF32(WM0), lh[0], 1, 1, 1, 8, 8);
    vmuls(UbF32(SH1), UbF32(WM0), lh[1], 1, 1, 1, 8, 8);
    vmuls(UbF32(SH2), UbF32(WM0), lh[2], 1, 1, 1, 8, 8);
    vmuls(UbF32(SL0), UbF32(WM0), ll[0], 1, 1, 1, 8, 8);
    vmuls(UbF32(SL1), UbF32(WM0), ll[1], 1, 1, 1, 8, 8);
    vmuls(UbF32(SL2), UbF32(WM0), ll[2], 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    const uint32_t wmArr[2] = {WM1, WM2};
    for (int32_t r = 0; r < 2; ++r) {
        int32_t b = (r + 1) * 3;
        vaxpy(UbF32(SH0), UbF32(wmArr[r]), lh[b + 0], 1, 1, 1, 8, 8);
        vaxpy(UbF32(SH1), UbF32(wmArr[r]), lh[b + 1], 1, 1, 1, 8, 8);
        vaxpy(UbF32(SH2), UbF32(wmArr[r]), lh[b + 2], 1, 1, 1, 8, 8);
        vaxpy(UbF32(SL0), UbF32(wmArr[r]), ll[b + 0], 1, 1, 1, 8, 8);
        vaxpy(UbF32(SL1), UbF32(wmArr[r]), ll[b + 1], 1, 1, 1, 8, 8);
        vaxpy(UbF32(SL2), UbF32(wmArr[r]), ll[b + 2], 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vadd(UbF32(PX32), UbF32(PX32), UbF32(SH0), 1, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(PY32), UbF32(PY32), UbF32(SH1), 1, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(PZ32), UbF32(PZ32), UbF32(SH2), 1, 1, 1, 1, 8, 8, 8);
    vbrcb(UbU32(UB0), UbU32(U0), 1, 8, brcbReps);
    vbrcb(UbU32(UB1), UbU32(U1), 1, 8, brcbReps);
    vbrcb(UbU32(UB2), UbU32(U2), 1, 8, brcbReps);
    pipe_barrier(PIPE_V);
    vadd(UbF32(PX32), UbF32(PX32), UbF32(SL0), 1, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(PY32), UbF32(PY32), UbF32(SL1), 1, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(PZ32), UbF32(PZ32), UbF32(SL2), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vbrcb(UbU32(XB), UbU32(PX32), 1, 8, brcbReps);
    vbrcb(UbU32(YB), UbU32(PY32), 1, 8, brcbReps);
    vbrcb(UbU32(ZB), UbU32(PZ32), 1, 8, brcbReps);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void TinyTricShiftPairs(
    const TinyTricMeta& m, uint8_t nEven, uint8_t rReps)
{
    using namespace tiny_ub;
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vsub(UbF32(DX), UbF32(XB), UbF32(PX32), nEven, 1, 0, 1, 4, 1, 0);
    vsub(UbF32(DY), UbF32(YB), UbF32(PY32), nEven, 1, 0, 1, 4, 1, 0);
    vsub(UbF32(DZ), UbF32(ZB), UbF32(PZ32), nEven, 1, 0, 1, 4, 1, 0);
    vsub(UbF32(K0), UbF32(UB0), UbF32(U0), nEven, 1, 0, 1, 4, 1, 0);
    vsub(UbF32(K1), UbF32(UB1), UbF32(U1), nEven, 1, 0, 1, 4, 1, 0);
    vsub(UbF32(K2), UbF32(UB2), UbF32(U2), nEven, 1, 0, 1, 4, 1, 0);
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vconv_f322f32r(UbF32(NEGD), UbF32(K0), rReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(ID_S), UbF32(K1), rReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(T0), UbF32(K2), rReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (m.anyNeedHalf) {
        vsub(UbF32(K0), UbF32(K0), UbF32(NEGD), rReps, 1, 1, 1, 8, 8, 8);
        vsub(UbF32(K1), UbF32(K1), UbF32(ID_S), rReps, 1, 1, 1, 8, 8, 8);
        vsub(UbF32(K2), UbF32(K2), UbF32(T0), rReps, 1, 1, 1, 8, 8, 8);
    }
    if (m.L[0] != 0.0f) vaxpy(UbF32(DX), UbF32(NEGD), -m.L[0], rReps, 1, 1, 8, 8);
    if (m.L[1] != 0.0f) vaxpy(UbF32(DY), UbF32(NEGD), -m.L[1], rReps, 1, 1, 8, 8);
    if (m.L[2] != 0.0f) vaxpy(UbF32(DZ), UbF32(NEGD), -m.L[2], rReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (m.L[3] != 0.0f) vaxpy(UbF32(DX), UbF32(ID_S), -m.L[3], rReps, 1, 1, 8, 8);
    if (m.L[4] != 0.0f) vaxpy(UbF32(DY), UbF32(ID_S), -m.L[4], rReps, 1, 1, 8, 8);
    if (m.L[5] != 0.0f) vaxpy(UbF32(DZ), UbF32(ID_S), -m.L[5], rReps, 1, 1, 8, 8);
    if (m.anyNeedHalf) {
        vabs(UbF32(K0), UbF32(K0), rReps, 1, 1, 8, 8);
        vabs(UbF32(K1), UbF32(K1), rReps, 1, 1, 8, 8);
        vabs(UbF32(K2), UbF32(K2), rReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    if (m.L[6] != 0.0f) vaxpy(UbF32(DX), UbF32(T0), -m.L[6], rReps, 1, 1, 8, 8);
    if (m.L[7] != 0.0f) vaxpy(UbF32(DY), UbF32(T0), -m.L[7], rReps, 1, 1, 8, 8);
    if (m.L[8] != 0.0f) vaxpy(UbF32(DZ), UbF32(T0), -m.L[8], rReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void TinyTricAccumD2AndGuard(
    const TinyTricMeta& m, uint8_t rReps, float maxL, float rcGuard2, float condFast)
{
    using namespace tiny_ub;
    vmul(UbF32(D2), UbF32(DX), UbF32(DX), rReps, 1, 1, 1, 8, 8, 8);
    if (maxL > 128.0f) {
        vabs(UbF32(NEGD), UbF32(NEGD), rReps, 1, 1, 8, 8);
        vabs(UbF32(ID_S), UbF32(ID_S), rReps, 1, 1, 8, 8);
        vabs(UbF32(T0), UbF32(T0), rReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vmla(UbF32(D2), UbF32(DY), UbF32(DY), rReps, 1, 1, 1, 8, 8, 8);
    if (maxL > 128.0f) vmax(UbF32(NEGD), UbF32(NEGD), UbF32(ID_S), rReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(UbF32(D2), UbF32(DZ), UbF32(DZ), rReps, 1, 1, 1, 8, 8, 8);
    vector_dup(UbU32(CMP_GUARD), 0u, 1, 1, 1, 8, 8);
    if (maxL > 128.0f) vmax(UbF32(NEGD), UbF32(NEGD), UbF32(T0), rReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (m.anyNeedHalf) {
        float halfBand = condFast * 5e-6f + 3e-5f;
        if (halfBand > 0.005f) halfBand = 0.005f;
        float halfThresh = 0.5f - halfBand;
        uint32_t kOff[3] = {K0, K1, K2};
        for (int32_t ax = 0; ax < 3; ++ax) {
            if (!m.needH[ax]) continue;
            vcmpvs_gt(UbU8(CMP0), UbF32(kOff[ax]), halfThresh, rReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vor(UbU16(CMP_GUARD), UbU16(CMP_GUARD), UbU16(CMP0), 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }
    if (maxL > 128.0f) {
        vcmpvs_gt(UbU8(CMP0), UbF32(NEGD), 0.5f, rReps, 1, 1, 8, 8);
        vcmpvs_lt(UbU8(CMP1), UbF32(D2), rcGuard2, rReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vand(UbU16(CMP0), UbU16(CMP0), UbU16(CMP1), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vor(UbU16(CMP_GUARD), UbU16(CMP_GUARD), UbU16(CMP0), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__attribute__((noinline)) __aicore__ inline void TinyTricComputeD2(
    uint8_t nEven, uint8_t brcbReps, uint8_t rReps,
    float maxL, float rcGuard2, float& condFast, bool& extremeCond)
{
    TinyTricMeta m;
    TinyTricBuildMeta(m, maxL, rcGuard2, condFast, extremeCond);
    TinyTricComputeFracWrap(m);
    TinyTricApplyWrapAndBrcb(m, brcbReps);
    TinyTricShiftPairs(m, nEven, rReps);
    TinyTricAccumD2AndGuard(m, rReps, maxL, rcGuard2, condFast);
}

}  // namespace neighbor_v5
