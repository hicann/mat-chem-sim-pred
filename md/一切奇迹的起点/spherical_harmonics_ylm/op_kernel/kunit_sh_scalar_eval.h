/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_SH_SCALAR_EVAL_H
#define QIJI_SH_SCALAR_EVAL_H

#include "kunit_sh_dma_util.h"

namespace qiji_sh_ylm {

#ifndef __DAV_C220_CUBE__

__aicore__ inline void ShScalarEvalL1(float& x, float& y, float& z, __ubuf__ float* op) {
    float norm = __builtin_cce_sqrtf(x * x + y * y + z * z);
    float invr = (norm == 0.0f) ? 0.0f : (1.0f / norm);
    x *= invr;
    y *= invr;
    z *= invr;
    op[0] = ShScalarCoeff::k0;
    op[1] = ShScalarCoeff::k1 * y;
    op[2] = ShScalarCoeff::k1 * z;
    op[3] = ShScalarCoeff::k1 * x;
}

__aicore__ inline void ShScalarEvalL2(
    float x, float y, float z, __ubuf__ float* op, float& h2c, float& h2s) {
    float x2 = x * x;
    float y2 = y * y;
    float z2 = z * z;
    h2c = x2 - y2;
    h2s = 2.0f * x * y;
    float t21 = ShScalarCoeff::k21 * z;
    op[4] = ShScalarCoeff::k22 * h2s;
    op[5] = t21 * y;
    op[6] = ShScalarCoeff::k20a * z2 + ShScalarCoeff::k20b;
    op[7] = t21 * x;
    op[8] = ShScalarCoeff::k22 * h2c;
}

__aicore__ inline void ShScalarEvalL3(
    float x, float y, float z, float h2c, float h2s,
    __ubuf__ float* op, float& h3c, float& h3s) {
    float x2 = x * x;
    float y2 = y * y;
    float z2 = z * z;
    h3c = x * (x2 - 3.0f * y2);
    h3s = y * (3.0f * x2 - y2);
    float t32 = ShScalarCoeff::k32 * z;
    float t31 = ShScalarCoeff::k31a * z2 + ShScalarCoeff::k31b;
    op[9] = ShScalarCoeff::k33 * h3s;
    op[10] = t32 * h2s;
    op[11] = t31 * y;
    op[12] = z * (ShScalarCoeff::k30a * z2 + ShScalarCoeff::k30b);
    op[13] = t31 * x;
    op[14] = t32 * h2c;
    op[15] = ShScalarCoeff::k33 * h3c;
}

__aicore__ inline void ShScalarEvalL4(
    float x, float y, float z, float h2c, float h2s,
    float h3c, float h3s, __ubuf__ float* op) {
    float z2 = z * z;
    float t42 = ShScalarCoeff::k42a * z2 + ShScalarCoeff::k42b;
    float t41 = z * (ShScalarCoeff::k41a * z2 + ShScalarCoeff::k41b);
    op[16] = ShScalarCoeff::k44s * h2s * h2c;
    op[17] = ShScalarCoeff::k43 * z * h3s;
    op[18] = t42 * h2s;
    op[19] = t41 * y;
    op[20] = (ShScalarCoeff::k40a * z2 + ShScalarCoeff::k40b) * z2 + ShScalarCoeff::k40c;
    op[21] = t41 * x;
    op[22] = t42 * h2c;
    op[23] = ShScalarCoeff::k43 * z * h3c;
    op[24] = ShScalarCoeff::k44 * (h2c * h2c - h2s * h2s);
}

template <int LMAX>
__aicore__ inline void ShScalarEvalPoint(__ubuf__ const float* inPt, __ubuf__ float* op) {
    float x = inPt[0];
    float y = inPt[1];
    float z = inPt[2];
    ShScalarEvalL1(x, y, z, op);
    float h2c = 0.0f;
    float h2s = 0.0f;
    if (LMAX >= 2) {
        ShScalarEvalL2(x, y, z, op, h2c, h2s);
    }
    float h3c = 0.0f;
    float h3s = 0.0f;
    if (LMAX >= 3) {
        ShScalarEvalL3(x, y, z, h2c, h2s, op, h3c, h3s);
    }
    if (LMAX >= 4) {
        ShScalarEvalL4(x, y, z, h2c, h2s, h3c, h3s, op);
    }
}

__aicore__ inline void ShRunL0One(__gm__ float* o) {
    if (GetBlockIdx() != 0) {
        return;
    }
    set_atomic_none();
    ShSetMaskNorm(0ULL, 1ULL);
    __ubuf__ float* u = reinterpret_cast<__ubuf__ float*>(0);
    float k0 = ShScalarCoeff::k0;
    vector_dup(u, k0, 1, 1, 1, 8, 8);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm_align_b32(
        reinterpret_cast<__gm__ void*>(o),
        reinterpret_cast<__ubuf__ void*>(u),
        0, 1, 4, 0, 0, 0, 0);
}

__aicore__ inline void ShRunL0Vec(__gm__ float* o, int64_t total, int64_t chunk) {
    ShBlockRange rg = ShCalcBlockRange(total, chunk);
    if (rg.begin >= rg.end) {
        return;
    }
    ShInitVecState();
    constexpr int TILE = 8192;
    __ubuf__ float* out = reinterpret_cast<__ubuf__ float*>(0);
    int64_t len = rg.end - rg.begin;
    int first = static_cast<int>((len < TILE) ? len : TILE);
    int reps = (first + 63) >> 6;
    float k0 = ShScalarCoeff::k0;
    vector_dup(out, k0, static_cast<uint8_t>(reps), 1, 1, 8, 8);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    for (int64_t pos = rg.begin; pos < rg.end; pos += TILE) {
        int raw = static_cast<int>(((rg.end - pos) < TILE) ? (rg.end - pos) : TILE);
        ShDmaUb2Gm(o + pos, out, raw);
    }
}

__aicore__ inline void ShRunL1One(__gm__ const float* d, __gm__ float* o) {
    if (GetBlockIdx() != 0) {
        return;
    }
    __ubuf__ float* uIn = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ float* uOut = reinterpret_cast<__ubuf__ float*>(64);
    copy_gm_to_ubuf_align_b32(
        reinterpret_cast<__ubuf__ void*>(uIn),
        reinterpret_cast<__gm__ void*>(const_cast<__gm__ float*>(d)),
        0, 1, 12, 0, 0, 0, 0);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    float x = uIn[0];
    float y = uIn[1];
    float z = uIn[2];
    float norm = __builtin_cce_sqrtf(x * x + y * y + z * z);
    float s = (norm == 0.0f) ? 0.0f : (ShScalarCoeff::k1 / norm);
    uOut[0] = ShScalarCoeff::k0;
    uOut[1] = s * y;
    uOut[2] = s * z;
    uOut[3] = s * x;
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm_align_b32(
        reinterpret_cast<__gm__ void*>(o),
        reinterpret_cast<__ubuf__ void*>(uOut),
        0, 1, 16, 0, 0, 0, 0);
}

template <int LMAX>
__aicore__ inline void ShRunSmall1b(__gm__ const float* d, __gm__ float* o, int64_t total) {
    if (GetBlockIdx() != 0) {
        return;
    }
    constexpr int COMP = (LMAX + 1) * (LMAX + 1);
    int n = static_cast<int>(total);
    __ubuf__ float* uIn = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ float* uOut = reinterpret_cast<__ubuf__ float*>(512);
    ShDmaGm2UbAl32(uIn, d, n * 3);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    for (int p = 0; p < n; ++p) {
        ShScalarEvalPoint<LMAX>(uIn + p * 3, uOut + p * COMP);
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    if ((COMP & 7) == 0) {
        ShDmaUb2GmBlk32(o, uOut, static_cast<uint16_t>((n * COMP) >> 3));
    } else {
        ShDmaUb2Gm(o, uOut, n * COMP);
    }
}

template <int LMAX>
__aicore__ inline void ShRunMcUb(
    __gm__ const float* d, __gm__ float* o, int64_t total, int64_t chunk) {
    ShBlockRange rg = ShCalcBlockRange(total, chunk);
    if (rg.begin >= rg.end) {
        return;
    }
    constexpr int COMP = (LMAX + 1) * (LMAX + 1);
    constexpr int TILE = 64;
    __ubuf__ float* uIn = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ float* uOut = reinterpret_cast<__ubuf__ float*>(1024);
    for (int64_t pos = rg.begin; pos < rg.end; pos += TILE) {
        int n = static_cast<int>(((rg.end - pos) < TILE) ? (rg.end - pos) : TILE);
        if (pos > rg.begin) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        ShDmaGm2UbAl32(uIn, d + pos * 3, n * 3);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if (pos > rg.begin) {
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
        for (int p = 0; p < n; ++p) {
            ShScalarEvalPoint<LMAX>(uIn + p * 3, uOut + p * COMP);
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        ShDmaUb2Gm(o + pos * COMP, uOut, n * COMP);
        if (pos + TILE < rg.end) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
    }
}

#endif

}

#endif
