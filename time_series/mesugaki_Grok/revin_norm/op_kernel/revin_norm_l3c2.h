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

#include "revin_norm_common.h"

namespace revin_v9 {

namespace l3c2_ub {
constexpr uint32_t SB = 256u;
constexpr uint32_t UB_X = 0x00000u;
constexpr uint32_t UB_Y = 0x01900u;
constexpr uint32_t UB_T0 = 0x03200u;
constexpr uint32_t UB_T1 = 0x03B00u;
constexpr uint32_t UB_T2 = 0x04400u;
constexpr uint32_t UB_S01 = 0x04D00u;
constexpr uint32_t UB_MU = 0x05600u;
constexpr uint32_t UB_U = 0x05F00u;
constexpr uint32_t UB_V = 0x06800u;
constexpr uint32_t UB_W = 0x07100u;
constexpr uint32_t UB_U2 = 0x07A00u;
constexpr uint32_t UB_V2 = 0x08300u;
constexpr uint32_t UB_W2 = 0x08C00u;
constexpr uint32_t UB_SD = 0x09500u;
constexpr uint32_t UB_DEN = 0x09E00u;
constexpr uint32_t UB_INV = 0x0A700u;
constexpr uint32_t UB_MOUT = 0x0B000u;
constexpr uint32_t UB_SOUT = 0x0B900u;
constexpr uint32_t UB_ONE = 0x0C200u;
constexpr uint32_t UB_G = 0x0C400u;
constexpr uint32_t UB_B = 0x0CC00u;
constexpr uint32_t UB_CHK = 0x0D400u;
}  // namespace l3c2_ub

static __aicore__ __attribute__((always_inline)) inline void RvColdL3C2Stats1(
    __ubuf__ float* t0, __ubuf__ float* t1, __ubuf__ float* t2, uint32_t i,
    __ubuf__ float* mp, __ubuf__ float* vp) {
    float a = t0[i], b = t1[i], c = t2[i];
    float s = 0.0f;
    uint32_t cnt = 0u;
    if (a == a) { s += a; ++cnt; }
    if (b == b) { s += b; ++cnt; }
    if (c == c) { s += c; ++cnt; }
    if (cnt == 0u) {
        mp[i] = a;
        vp[i] = a;
        return;
    }
    float invC = 1.0f / static_cast<float>(static_cast<int32_t>(cnt));
    float mu = s * invC;
    float ss = 0.0f;
    if (a == a) { float d = a - mu; ss += d * d; }
    if (b == b) { float d = b - mu; ss += d * d; }
    if (c == c) { float d = c - mu; ss += d * d; }
    mp[i] = mu;
    vp[i] = ss * invC;
}

static __aicore__ __attribute__((always_inline)) inline void RvColdL3C2Norm1(
    __ubuf__ float* t0, __ubuf__ float* t1, __ubuf__ float* t2, uint32_t i,
    float mu, float sd, float eps, float gVal, float bVal, bool aff) {
    float a = t0[i], b = t1[i], c = t2[i];
    if (!(mu == mu)) {
        t0[i] = mu; t1[i] = mu; t2[i] = mu;
        return;
    }
    if (sd == 0.0f) {
        float y0 = aff ? bVal : 0.0f;
        t0[i] = (a == a) ? y0 : a;
        t1[i] = (b == b) ? y0 : b;
        t2[i] = (c == c) ? y0 : c;
        return;
    }
    float inv = (aff ? gVal : 1.0f) / (sd + eps);
    float bt = aff ? bVal : 0.0f;
    t0[i] = aff ? ((a - mu) * inv + bt) : ((a - mu) * inv);
    t1[i] = aff ? ((b - mu) * inv + bt) : ((b - mu) * inv);
    t2[i] = aff ? ((c - mu) * inv + bt) : ((c - mu) * inv);
}

static __attribute__((noinline))
__aicore__ void ColdL3C2Scalar(uint32_t nb, float eps, bool aff) {
#ifndef __DAV_C220_CUBE__
    using namespace l3c2_ub;
    (void)nb;
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    __ubuf__ float* t0 = RvUb<float, UB_T0>();
    __ubuf__ float* t1 = RvUb<float, UB_T1>();
    __ubuf__ float* t2 = RvUb<float, UB_T2>();
    __ubuf__ float* mp = RvUb<float, UB_MU>();
    __ubuf__ float* vp = RvUb<float, UB_U2>();
    __ubuf__ float* sp = RvUb<float, UB_SD>();
    __ubuf__ float* gp = RvUb<float, UB_G>();
    __ubuf__ float* bp = RvUb<float, UB_B>();
    for (uint32_t i = 0u; i < 512u; ++i) {
        RvColdL3C2Stats1(t0, t1, t2, i, mp, vp);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    vsqrt(RvUb<float, UB_SD>(), RvUb<float, UB_U2>(), 8, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    for (uint32_t i = 0u; i < 512u; ++i) {
        RvColdL3C2Norm1(t0, t1, t2, i, mp[i], sp[i], eps, gp[i], bp[i], aff);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
#else
    (void)nb; (void)eps; (void)aff;
#endif
}

static __aicore__ __attribute__((always_inline)) inline void RvL3C2UnpackVnchw(
    uint8_t uN64, uint16_t str2, uint16_t str48) {
    using namespace l3c2_ub;
    uint64_t sA[16] = {
        UB_X + 0 * 96u, UB_X + 1 * 96u, UB_X + 2 * 96u, UB_X + 3 * 96u,
        UB_X + 4 * 96u, UB_X + 5 * 96u, UB_X + 6 * 96u, UB_X + 7 * 96u,
        UB_X + 8 * 96u, UB_X + 9 * 96u, UB_X + 10 * 96u, UB_X + 11 * 96u,
        UB_X + 12 * 96u, UB_X + 13 * 96u, UB_X + 14 * 96u, UB_X + 15 * 96u};
    uint64_t dA[16] = {
        UB_T0 + 0 * SB, UB_T0 + 0 * SB + 32u, UB_T0 + 1 * SB, UB_T0 + 1 * SB + 32u,
        UB_T1 + 0 * SB, UB_T1 + 0 * SB + 32u, UB_T1 + 1 * SB, UB_T1 + 1 * SB + 32u,
        UB_T2 + 0 * SB, UB_T2 + 0 * SB + 32u, UB_T2 + 1 * SB, UB_T2 + 1 * SB + 32u,
        UB_T0 + 2 * SB, UB_T0 + 2 * SB + 32u, UB_T0 + 3 * SB, UB_T0 + 3 * SB + 32u};
    uint64_t sB[16] = {
        UB_X + 0 * 96u + 32u, UB_X + 1 * 96u + 32u, UB_X + 2 * 96u + 32u, UB_X + 3 * 96u + 32u,
        UB_X + 4 * 96u + 32u, UB_X + 5 * 96u + 32u, UB_X + 6 * 96u + 32u, UB_X + 7 * 96u + 32u,
        UB_X + 8 * 96u + 32u, UB_X + 9 * 96u + 32u, UB_X + 10 * 96u + 32u, UB_X + 11 * 96u + 32u,
        UB_X + 12 * 96u + 32u, UB_X + 13 * 96u + 32u, UB_X + 14 * 96u + 32u, UB_X + 15 * 96u + 32u};
    uint64_t dB[16] = {
        UB_T1 + 2 * SB, UB_T1 + 2 * SB + 32u, UB_T1 + 3 * SB, UB_T1 + 3 * SB + 32u,
        UB_T2 + 2 * SB, UB_T2 + 2 * SB + 32u, UB_T2 + 3 * SB, UB_T2 + 3 * SB + 32u,
        UB_T0 + 4 * SB, UB_T0 + 4 * SB + 32u, UB_T0 + 5 * SB, UB_T0 + 5 * SB + 32u,
        UB_T1 + 4 * SB, UB_T1 + 4 * SB + 32u, UB_T1 + 5 * SB, UB_T1 + 5 * SB + 32u};
    set_va_reg_sb(VA0, dA); set_va_reg_sb(VA1, dA + 8);
    set_va_reg_sb(VA2, sA); set_va_reg_sb(VA3, sA + 8);
    set_va_reg_sb(VA4, dB); set_va_reg_sb(VA5, dB + 8);
    set_va_reg_sb(VA6, sB); set_va_reg_sb(VA7, sB + 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    scatter_vnchwconv_b32(VA0, VA2, uN64, str2, str48);
    scatter_vnchwconv_b32(VA4, VA6, uN64, str2, str48);

    uint64_t sC[16] = {
        UB_X + 0 * 96u + 64u, UB_X + 1 * 96u + 64u, UB_X + 2 * 96u + 64u, UB_X + 3 * 96u + 64u,
        UB_X + 4 * 96u + 64u, UB_X + 5 * 96u + 64u, UB_X + 6 * 96u + 64u, UB_X + 7 * 96u + 64u,
        UB_X + 8 * 96u + 64u, UB_X + 9 * 96u + 64u, UB_X + 10 * 96u + 64u, UB_X + 11 * 96u + 64u,
        UB_X + 12 * 96u + 64u, UB_X + 13 * 96u + 64u, UB_X + 14 * 96u + 64u, UB_X + 15 * 96u + 64u};
    uint64_t dC[16] = {
        UB_T2 + 4 * SB, UB_T2 + 4 * SB + 32u, UB_T2 + 5 * SB, UB_T2 + 5 * SB + 32u,
        UB_T0 + 6 * SB, UB_T0 + 6 * SB + 32u, UB_T0 + 7 * SB, UB_T0 + 7 * SB + 32u,
        UB_T1 + 6 * SB, UB_T1 + 6 * SB + 32u, UB_T1 + 7 * SB, UB_T1 + 7 * SB + 32u,
        UB_T2 + 6 * SB, UB_T2 + 6 * SB + 32u, UB_T2 + 7 * SB, UB_T2 + 7 * SB + 32u};
    set_va_reg_sb(VA0, dC); set_va_reg_sb(VA1, dC + 8);
    set_va_reg_sb(VA2, sC); set_va_reg_sb(VA3, sC + 8);
    scatter_vnchwconv_b32(VA0, VA2, uN64, str2, str48);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RvL3C2SetupMeanAndSub(
    uint8_t uN64, uint16_t str2, uint16_t str16) {
    using namespace l3c2_ub;
    float inv3 = 1.0f / 3.0f;
    vadd(RvUb<float, UB_S01>(), RvUb<float, UB_T0>(), RvUb<float, UB_T1>(), 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(RvUb<float, UB_DEN>(), RvUb<float, UB_S01>(), RvUb<float, UB_T2>(), 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(RvUb<float, UB_MU>(), RvUb<float, UB_DEN>(), inv3, 8, 1, 1, 8, 8);
    vcgadd(RvUb<float, UB_MOUT>(), RvUb<float, UB_DEN>(), 8, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vsub(RvUb<float, UB_U>(), RvUb<float, UB_T0>(), RvUb<float, UB_MU>(), 8, 1, 1, 1, 8, 8, 8);
    vsub(RvUb<float, UB_V>(), RvUb<float, UB_T1>(), RvUb<float, UB_MU>(), 8, 1, 1, 1, 8, 8, 8);
    vsub(RvUb<float, UB_W>(), RvUb<float, UB_T2>(), RvUb<float, UB_MU>(), 8, 1, 1, 1, 8, 8, 8);
    vcadd(RvUb<float, UB_CHK>(), RvUb<float, UB_MOUT>(), 1, 1, 1, 8, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);

    uint64_t srcM[16] = {
        UB_MU + 0 * SB, UB_MU + 1 * SB, UB_MU + 2 * SB, UB_MU + 3 * SB,
        UB_MU + 4 * SB, UB_MU + 5 * SB, UB_MU + 6 * SB, UB_MU + 7 * SB,
        UB_MU + 0 * SB + 32u, UB_MU + 1 * SB + 32u, UB_MU + 2 * SB + 32u, UB_MU + 3 * SB + 32u,
        UB_MU + 4 * SB + 32u, UB_MU + 5 * SB + 32u, UB_MU + 6 * SB + 32u, UB_MU + 7 * SB + 32u};
    uint64_t dstM[16] = {
        UB_MOUT + 0 * 32u, UB_MOUT + 8 * 32u, UB_MOUT + 1 * 32u, UB_MOUT + 9 * 32u,
        UB_MOUT + 2 * 32u, UB_MOUT + 10 * 32u, UB_MOUT + 3 * 32u, UB_MOUT + 11 * 32u,
        UB_MOUT + 4 * 32u, UB_MOUT + 12 * 32u, UB_MOUT + 5 * 32u, UB_MOUT + 13 * 32u,
        UB_MOUT + 6 * 32u, UB_MOUT + 14 * 32u, UB_MOUT + 7 * 32u, UB_MOUT + 15 * 32u};
    set_va_reg_sb(VA0, dstM); set_va_reg_sb(VA1, dstM + 8);
    set_va_reg_sb(VA2, srcM); set_va_reg_sb(VA3, srcM + 8);
    pipe_barrier(PIPE_V);
    vmul(RvUb<float, UB_U2>(), RvUb<float, UB_U>(), RvUb<float, UB_U>(), 8, 1, 1, 1, 8, 8, 8);
    vmul(RvUb<float, UB_V2>(), RvUb<float, UB_V>(), RvUb<float, UB_V>(), 8, 1, 1, 1, 8, 8, 8);
    vmul(RvUb<float, UB_W2>(), RvUb<float, UB_W>(), RvUb<float, UB_W>(), 8, 1, 1, 1, 8, 8, 8);
    scatter_vnchwconv_b32(VA0, VA2, uN64, str16, str2);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RvL3C2SetupStdAndInv(
    uint8_t uN64, uint16_t str2, uint16_t str16, float eps) {
    using namespace l3c2_ub;
    float inv3 = 1.0f / 3.0f;
    vadd(RvUb<float, UB_S01>(), RvUb<float, UB_U2>(), RvUb<float, UB_V2>(), 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(RvUb<float, UB_DEN>(), RvUb<float, UB_S01>(), RvUb<float, UB_W2>(), 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(RvUb<float, UB_U2>(), RvUb<float, UB_DEN>(), inv3, 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsqrt(RvUb<float, UB_SD>(), RvUb<float, UB_U2>(), 8, 1, 1, 8, 8);

    uint64_t srcS[16] = {
        UB_SD + 0 * SB, UB_SD + 1 * SB, UB_SD + 2 * SB, UB_SD + 3 * SB,
        UB_SD + 4 * SB, UB_SD + 5 * SB, UB_SD + 6 * SB, UB_SD + 7 * SB,
        UB_SD + 0 * SB + 32u, UB_SD + 1 * SB + 32u, UB_SD + 2 * SB + 32u, UB_SD + 3 * SB + 32u,
        UB_SD + 4 * SB + 32u, UB_SD + 5 * SB + 32u, UB_SD + 6 * SB + 32u, UB_SD + 7 * SB + 32u};
    uint64_t dstS[16] = {
        UB_SOUT + 0 * 32u, UB_SOUT + 8 * 32u, UB_SOUT + 1 * 32u, UB_SOUT + 9 * 32u,
        UB_SOUT + 2 * 32u, UB_SOUT + 10 * 32u, UB_SOUT + 3 * 32u, UB_SOUT + 11 * 32u,
        UB_SOUT + 4 * 32u, UB_SOUT + 12 * 32u, UB_SOUT + 5 * 32u, UB_SOUT + 13 * 32u,
        UB_SOUT + 6 * 32u, UB_SOUT + 14 * 32u, UB_SOUT + 7 * 32u, UB_SOUT + 15 * 32u};
    set_va_reg_sb(VA4, dstS); set_va_reg_sb(VA5, dstS + 8);
    set_va_reg_sb(VA6, srcS); set_va_reg_sb(VA7, srcS + 8);
    pipe_barrier(PIPE_V);
    vadds(RvUb<float, UB_DEN>(), RvUb<float, UB_SD>(), eps, 8, 1, 1, 8, 8);
    scatter_vnchwconv_b32(VA4, VA6, uN64, str16, str2);
    pipe_barrier(PIPE_V);
    vdiv(RvUb<float, UB_INV>(), RvUb<float, UB_ONE>(), RvUb<float, UB_DEN>(), 8, 1, 1, 1, 8, 0, 8);
}

static __aicore__ __attribute__((always_inline)) inline void RvL3C2RepackVnchw(
    uint8_t uN64, uint16_t str2, uint16_t str48) {
    using namespace l3c2_ub;
    uint64_t sIA[16] = {
        UB_T0 + 0 * SB, UB_T0 + 1 * SB, UB_T1 + 0 * SB, UB_T1 + 1 * SB,
        UB_T2 + 0 * SB, UB_T2 + 1 * SB, UB_T0 + 2 * SB, UB_T0 + 3 * SB,
        UB_T0 + 0 * SB + 32u, UB_T0 + 1 * SB + 32u, UB_T1 + 0 * SB + 32u, UB_T1 + 1 * SB + 32u,
        UB_T2 + 0 * SB + 32u, UB_T2 + 1 * SB + 32u, UB_T0 + 2 * SB + 32u, UB_T0 + 3 * SB + 32u};
    uint64_t dIA[16] = {
        UB_Y + 0 * 96u, UB_Y + 8 * 96u, UB_Y + 1 * 96u, UB_Y + 9 * 96u,
        UB_Y + 2 * 96u, UB_Y + 10 * 96u, UB_Y + 3 * 96u, UB_Y + 11 * 96u,
        UB_Y + 4 * 96u, UB_Y + 12 * 96u, UB_Y + 5 * 96u, UB_Y + 13 * 96u,
        UB_Y + 6 * 96u, UB_Y + 14 * 96u, UB_Y + 7 * 96u, UB_Y + 15 * 96u};
    uint64_t sIB[16] = {
        UB_T1 + 2 * SB, UB_T1 + 3 * SB, UB_T2 + 2 * SB, UB_T2 + 3 * SB,
        UB_T0 + 4 * SB, UB_T0 + 5 * SB, UB_T1 + 4 * SB, UB_T1 + 5 * SB,
        UB_T1 + 2 * SB + 32u, UB_T1 + 3 * SB + 32u, UB_T2 + 2 * SB + 32u, UB_T2 + 3 * SB + 32u,
        UB_T0 + 4 * SB + 32u, UB_T0 + 5 * SB + 32u, UB_T1 + 4 * SB + 32u, UB_T1 + 5 * SB + 32u};
    uint64_t dIB[16] = {
        UB_Y + 0 * 96u + 32u, UB_Y + 8 * 96u + 32u, UB_Y + 1 * 96u + 32u, UB_Y + 9 * 96u + 32u,
        UB_Y + 2 * 96u + 32u, UB_Y + 10 * 96u + 32u, UB_Y + 3 * 96u + 32u, UB_Y + 11 * 96u + 32u,
        UB_Y + 4 * 96u + 32u, UB_Y + 12 * 96u + 32u, UB_Y + 5 * 96u + 32u, UB_Y + 13 * 96u + 32u,
        UB_Y + 6 * 96u + 32u, UB_Y + 14 * 96u + 32u, UB_Y + 7 * 96u + 32u, UB_Y + 15 * 96u + 32u};
    set_va_reg_sb(VA0, dIA); set_va_reg_sb(VA1, dIA + 8);
    set_va_reg_sb(VA2, sIA); set_va_reg_sb(VA3, sIA + 8);
    set_va_reg_sb(VA4, dIB); set_va_reg_sb(VA5, dIB + 8);
    set_va_reg_sb(VA6, sIB); set_va_reg_sb(VA7, sIB + 8);
    pipe_barrier(PIPE_V);
    scatter_vnchwconv_b32(VA0, VA2, uN64, str48, str2);
    scatter_vnchwconv_b32(VA4, VA6, uN64, str48, str2);

    uint64_t sIC[16] = {
        UB_T2 + 4 * SB, UB_T2 + 5 * SB, UB_T0 + 6 * SB, UB_T0 + 7 * SB,
        UB_T1 + 6 * SB, UB_T1 + 7 * SB, UB_T2 + 6 * SB, UB_T2 + 7 * SB,
        UB_T2 + 4 * SB + 32u, UB_T2 + 5 * SB + 32u, UB_T0 + 6 * SB + 32u, UB_T0 + 7 * SB + 32u,
        UB_T1 + 6 * SB + 32u, UB_T1 + 7 * SB + 32u, UB_T2 + 6 * SB + 32u, UB_T2 + 7 * SB + 32u};
    uint64_t dIC[16] = {
        UB_Y + 0 * 96u + 64u, UB_Y + 8 * 96u + 64u, UB_Y + 1 * 96u + 64u, UB_Y + 9 * 96u + 64u,
        UB_Y + 2 * 96u + 64u, UB_Y + 10 * 96u + 64u, UB_Y + 3 * 96u + 64u, UB_Y + 11 * 96u + 64u,
        UB_Y + 4 * 96u + 64u, UB_Y + 12 * 96u + 64u, UB_Y + 5 * 96u + 64u, UB_Y + 13 * 96u + 64u,
        UB_Y + 6 * 96u + 64u, UB_Y + 14 * 96u + 64u, UB_Y + 7 * 96u + 64u, UB_Y + 15 * 96u + 64u};
    set_va_reg_sb(VA0, dIC); set_va_reg_sb(VA1, dIC + 8);
    set_va_reg_sb(VA2, sIC); set_va_reg_sb(VA3, sIC + 8);
    scatter_vnchwconv_b32(VA0, VA2, uN64, str48, str2);
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvL3C2ApplyNormAndStoreStats(
    uint32_t nb, uint8_t uN64, uint16_t str2, uint16_t str16, float eps,
    __gm__ float* mTile, __gm__ float* sTile) {
    using namespace l3c2_ub;
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    uint32_t c0 = RvUb<uint32_t, UB_CHK>()[0];
    bool fastOk = ((c0 & 0x7FFFFFFFu) < 0x7F800000u) && (eps > 0.0f);
    if (__builtin_expect(fastOk, 1)) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        pipe_barrier(PIPE_V);
        if constexpr (AFF) {
            vmul(RvUb<float, UB_INV>(), RvUb<float, UB_INV>(), RvUb<float, UB_G>(), 8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        vmul(RvUb<float, UB_T0>(), RvUb<float, UB_U>(), RvUb<float, UB_INV>(), 8, 1, 1, 1, 8, 8, 8);
        vmul(RvUb<float, UB_T1>(), RvUb<float, UB_V>(), RvUb<float, UB_INV>(), 8, 1, 1, 1, 8, 8, 8);
        vmul(RvUb<float, UB_T2>(), RvUb<float, UB_W>(), RvUb<float, UB_INV>(), 8, 1, 1, 1, 8, 8, 8);
        if constexpr (AFF) {
            pipe_barrier(PIPE_V);
            vadd(RvUb<float, UB_T0>(), RvUb<float, UB_T0>(), RvUb<float, UB_B>(), 8, 1, 1, 1, 8, 8, 8);
            vadd(RvUb<float, UB_T1>(), RvUb<float, UB_T1>(), RvUb<float, UB_B>(), 8, 1, 1, 1, 8, 8, 8);
            vadd(RvUb<float, UB_T2>(), RvUb<float, UB_T2>(), RvUb<float, UB_B>(), 8, 1, 1, 1, 8, 8, 8);
        }
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        RvStoreF32Fast(mTile, UB_MOUT, nb * 2u);
        RvStoreF32Fast(sTile, UB_SOUT, nb * 2u);
        return;
    }
    ColdL3C2Scalar(nb, eps, AFF);
    scatter_vnchwconv_b32(VA0, VA2, uN64, str16, str2);
    scatter_vnchwconv_b32(VA4, VA6, uN64, str16, str2);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    RvStoreF32Fast(mTile, UB_MOUT, nb * 2u);
    RvStoreF32Fast(sTile, UB_SOUT, nb * 2u);
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RunL3C2TileBody(
    uint32_t nb, float eps, __gm__ float* xTile, __gm__ float* yTile,
    __gm__ float* mTile, __gm__ float* sTile) {
    using namespace l3c2_ub;
    uint32_t n64 = (nb + 63u) >> 6;
    uint8_t uN64 = static_cast<uint8_t>(n64);
    uint16_t str48 = (n64 > 1u) ? 48 : 0;
    uint16_t str2 = (n64 > 1u) ? 2 : 0;
    uint16_t str16 = (n64 > 1u) ? 16 : 0;

    if (__builtin_expect(nb < 256u, 0)) {
        vector_dup(RvUb<float, UB_X>(), 0.0f, 24, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    }
    RvLoadF32Fast(UB_X, xTile, nb * 6u);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    RvL3C2UnpackVnchw(uN64, str2, str48);
    RvL3C2SetupMeanAndSub(uN64, str2, str16);
    RvL3C2SetupStdAndInv(uN64, str2, str16, eps);
    RvL3C2ApplyNormAndStoreStats<AFF>(nb, uN64, str2, str16, eps, mTile, sTile);
    RvL3C2RepackVnchw(uN64, str2, str48);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    RvStoreF32Fast(yTile, UB_Y, nb * 6u);
}

static __aicore__ __attribute__((always_inline)) inline void RvL3C2LoadAff(GM_ADDR gamma, GM_ADDR beta) {
    using namespace l3c2_ub;
    RvLoadF32(UB_CHK, reinterpret_cast<__gm__ float*>(gamma), 2u);
    RvLoadF32(UB_CHK + 64u, reinterpret_cast<__gm__ float*>(beta), 2u);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    float g0 = RvUb<float, UB_CHK>()[0], g1 = RvUb<float, UB_CHK>()[1];
    float b0 = RvUb<float, UB_CHK + 64u>()[0], b1 = RvUb<float, UB_CHK + 64u>()[1];
    vector_dup(RvUb<float, UB_G>(), g0, 4, 1, 1, 16, 16);
    vector_dup(RvUb<float, UB_G + 256u>(), g1, 4, 1, 1, 16, 16);
    vector_dup(RvUb<float, UB_B>(), b0, 4, 1, 1, 16, 16);
    vector_dup(RvUb<float, UB_B + 256u>(), b1, 4, 1, 1, 16, 16);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline bool RvL3C2CalcSlice(
    uint32_t B, uint64_t partInfo, uint32_t& bStart, uint32_t& myB) {
    uint32_t cPer = static_cast<uint32_t>((partInfo >> 2) & 0x3FFFFFFFu);
    uint32_t cRem = static_cast<uint32_t>(partInfo >> 32);
    uint32_t blkIdx = static_cast<uint32_t>(get_block_idx());
    uint32_t chStart = blkIdx * cPer + (blkIdx < cRem ? blkIdx : cRem);
    uint32_t myCh = cPer + (blkIdx < cRem ? 1u : 0u);
    bStart = chStart << 4;
    if (myCh == 0u || bStart >= B) {
        return false;
    }
    myB = myCh << 4;
    if (bStart + myB > B) myB = B - bStart;
    return true;
}

template <bool AFF, bool NC>
__aicore__ inline void RunL3C2VnchwRaw(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                       GM_ADDR mean, GM_ADDR sdout, uint32_t B,
                                       uint64_t partInfo, float eps) {
    using namespace l3c2_ub;
    RvResetMask();
    uint32_t cacheMode = static_cast<uint32_t>(partInfo & 0x3u);
    if constexpr (NC) {
        x = RvAlterReadNC(x, cacheMode);
        y = RvAlterWriteNC(y, cacheMode);
    } else {
        (void)cacheMode;
    }

    uint32_t bStart = 0u, myB = 0u;
    if (!RvL3C2CalcSlice(B, partInfo, bStart, myB)) {
        return;
    }
    vector_dup(RvUb<float, UB_ONE>(), 1.0f, 1, 1, 1, 8, 8);
    if constexpr (AFF) RvL3C2LoadAff(gamma, beta);
    else { (void)gamma; (void)beta; }

    __gm__ float* xGm = reinterpret_cast<__gm__ float*>(x);
    __gm__ float* yGm = reinterpret_cast<__gm__ float*>(y);
    __gm__ float* mGm = reinterpret_cast<__gm__ float*>(mean);
    __gm__ float* sGm = reinterpret_cast<__gm__ float*>(sdout);
    for (uint32_t bOff = 0u; bOff < myB; bOff += 256u) {
        uint32_t nb = (myB - bOff > 256u) ? 256u : (myB - bOff);
        if (bOff > 0u) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
        RunL3C2TileBody<AFF>(nb, eps,
                             xGm + static_cast<uint64_t>(bStart + bOff) * 6u,
                             yGm + static_cast<uint64_t>(bStart + bOff) * 6u,
                             mGm + static_cast<uint64_t>(bStart + bOff) * 2u,
                             sGm + static_cast<uint64_t>(bStart + bOff) * 2u);
    }
}

}  // namespace revin_v9
