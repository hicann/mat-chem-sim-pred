/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_RN_VEC_OPS_H
#define QIJI_RN_VEC_OPS_H

#include "kunit_rn_types.h"

namespace qiji_rn_dev {

#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) static inline void RnStoreAlignedOrPadF32(
    __gm__ float* dst, __ubuf__ float* src, uint32_t elems)
{
    if ((elems & 7u) == 0u) {
        copy_ubuf_to_gm(dst, src, 0, 1, static_cast<uint16_t>(elems >> 3), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(dst, src, 0, 1, elems * 4u, 0, 0, 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) static inline void RnSetPtrMaskOnVec(
    __ubuf__ uint64_t* ptrBox, __ubuf__ uint8_t* maskBuf)
{
    ptrBox[0] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(maskBuf));
    set_flag(PIPE_S, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
    set_cmpmask(ptrBox);
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) static inline void RnFoldSum64Dual(
    __ubuf__ float* a, __ubuf__ float* b, uint32_t rows)
{
    while (rows > 1u) {
        uint32_t half = rows >> 1;
        uint32_t rem = rows - half;
        vadd(a, a, a + rem * 64u, static_cast<uint8_t>(half), 1, 1, 1, 8, 8, 8);
        vadd(b, b, b + rem * 64u, static_cast<uint8_t>(half), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        rows = rem;
    }
}

__aicore__ __attribute__((always_inline)) static inline void RnFoldSumStrided128(
    __ubuf__ float* base, uint32_t count)
{
    while (count > 1u) {
        uint32_t half = count >> 1;
        uint32_t rem = count - half;
        vadd(base, base, base + rem * 128u, static_cast<uint8_t>(half), 1, 1, 1, 16, 16, 16);
        pipe_barrier(PIPE_V);
        count = rem;
    }
}

__aicore__ __attribute__((always_inline)) static inline void RnVgatherChunked(
    __ubuf__ float* dst, __ubuf__ uint32_t* idx, uint32_t srcBase, uint32_t totalElems)
{
    set_mask_norm();
    if (totalElems <= 64u) {
        uint64_t mask = (totalElems == 64u) ? ~0ULL : ((1ULL << totalElems) - 1ULL);
        set_vector_mask(0ULL, mask);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(dst), idx, srcBase, 8, 1);
        return;
    }
    uint32_t fullR = totalElems >> 6;
    uint32_t tail = totalElems & 63u;
    set_vector_mask(~0ULL, ~0ULL);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(dst), idx, srcBase, 8, static_cast<uint8_t>(fullR));
    if (tail > 0u) {
        set_vector_mask(0ULL, (1ULL << tail) - 1ULL);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(dst + fullR * 64u), idx + fullR * 64u, srcBase, 8, 1);
    }
}

__aicore__ __attribute__((always_inline)) static inline void RnWeightedFold128(
    __ubuf__ float* dst, __ubuf__ float* work, __ubuf__ float* scratchA, __ubuf__ float* scratchB,
    uint32_t strips, uint32_t remR, float wHi, float wLo)
{
    if (remR == 0u) {
        RnFoldSumStrided128(work, strips);
        vmuls(dst, work, wLo, 1, 1, 1, 8, 8);
        return;
    }
    uint32_t nLo = strips - remR;
    RnFoldSumStrided128(work, remR);
    RnFoldSumStrided128(work + remR * 128u, nLo);
    vmuls(scratchA, work, wHi, 1, 1, 1, 8, 8);
    vmuls(scratchB, work + remR * 128u, wLo, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(dst, scratchA, scratchB, 1, 1, 1, 1, 8, 8, 8);
}

__aicore__ __attribute__((always_inline)) static inline void RnScalarNormalizeSeries(
    __ubuf__ const float* xBase, __ubuf__ float* yBase, uint32_t seqLen, uint32_t stride,
    float epsVal, float gVal, float bVal, __ubuf__ float* meanSlot, __ubuf__ float* stdSlot)
{
    float qnan = RnQuietNanF32();
    float sum = 0.0f;
    uint32_t cnt = 0u;
    for (uint32_t t = 0u; t < seqLen; ++t) {
        float v = xBase[t * stride];
        if (v == v) {
            sum += v;
            cnt++;
        }
    }
    if (cnt == 0u) {
        *meanSlot = qnan;
        *stdSlot = qnan;
        for (uint32_t t = 0u; t < seqLen; ++t) {
            yBase[t * stride] = qnan;
        }
        return;
    }
    float cntF = static_cast<float>(static_cast<int32_t>(cnt));
    float m = sum / cntF;
    float sq = 0.0f;
    for (uint32_t t = 0u; t < seqLen; ++t) {
        float v = xBase[t * stride];
        if (v == v) {
            float d = v - m;
            sq += d * d;
        }
    }
    float sd = RnSqrtScalar(sq / cntF);
    float denom = sd + epsVal;
    float sc = (sd == 0.0f || denom == 0.0f) ? 0.0f : (1.0f / denom);
    *meanSlot = m;
    *stdSlot = sd;
    for (uint32_t t = 0u; t < seqLen; ++t) {
        float v = xBase[t * stride];
        yBase[t * stride] = (v == v) ? (((v - m) * sc) * gVal + bVal) : qnan;
    }
}

#endif

}

#endif
