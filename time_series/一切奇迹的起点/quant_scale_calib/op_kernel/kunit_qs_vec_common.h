/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_QS_VEC_COMMON_H
#define QIJI_QS_VEC_COMMON_H

#include <cstdint>
#include "kernel_operator.h"
#include "kunit_qs_scalar_math.h"

namespace qiji_qs_dev {

#if defined(__CCE_AICORE__) && !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__) && \
    !defined(__DAV_C310_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

static __aicore__ __attribute__((always_inline)) void QsPackS16ToS8(
    __ubuf__ int8_t* dst, __ubuf__ int16_t* src, int32_t count)
{
    set_mask_norm();
    if (count <= 16) {
        set_vector_mask(0, 0xFFFFULL);
        vconv_deqs162b8l(dst, src, 1, 1, 1, 4, 8);
    } else if (count <= 32) {
        set_vector_mask(0, 0xFFFFULL);
        vconv_deqs162b8l(dst, src, 1, 1, 2, 8, 16);
        vconv_deqs162b8h(dst, src + 16, 1, 1, 2, 8, 16);
    } else if (count == 64) {
        set_vector_mask(0, 0xFFFFFFFFULL);
        vconv_deqs162b8l(dst, src, 1, 1, 2, 8, 16);
        vconv_deqs162b8h(dst, src + 16, 1, 1, 2, 8, 16);
    } else if (count == 128) {
        set_vector_mask(0, ~0ULL);
        vconv_deqs162b8l(dst, src, 1, 1, 2, 8, 16);
        vconv_deqs162b8h(dst, src + 16, 1, 1, 2, 8, 16);
    } else {
        uint8_t r256 = static_cast<uint8_t>((count + 255) >> 8);
        set_vector_mask(~0ULL, ~0ULL);
        vconv_deqs162b8l(dst, src, r256, 1, 2, 8, 16);
        vconv_deqs162b8h(dst, src + 16, r256, 1, 2, 8, 16);
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) void QsCeilPow2Vec(
    __ubuf__ float* sU, __ubuf__ float* tmpV, __ubuf__ uint32_t* maskExp, uint8_t reps)
{
    vadds(reinterpret_cast<__ubuf__ int32_t*>(tmpV), reinterpret_cast<__ubuf__ int32_t*>(sU),
        static_cast<int32_t>(0x007FFFFF), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(~0ULL, ~0ULL);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(sU), reinterpret_cast<__ubuf__ uint16_t*>(tmpV),
        reinterpret_cast<__ubuf__ uint16_t*>(maskExp), reps, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, ~0ULL);
}

static __aicore__ __attribute__((always_inline)) void QsDeriveExactScaleSym(
    __ubuf__ float* sU, __ubuf__ float* rMax, __ubuf__ float* one64,
    __ubuf__ float* scr, __ubuf__ uint8_t* mTmp, __ubuf__ uint32_t* selTmp,
    __ubuf__ uint32_t* maskExp, int32_t mode, float qmaxF, float invQm, uint8_t reps)
{
    int32_t st = static_cast<int32_t>(reps) * 64;
    __ubuf__ float* s0 = scr;
    __ubuf__ float* s1 = scr + st;
    __ubuf__ float* s2 = scr + 2 * st;
    __ubuf__ float* s3 = scr + 3 * st;
    __ubuf__ float* s4 = scr + 4 * st;
    __ubuf__ float* s5 = scr + 5 * st;
    float qmVal = qmaxF;
    float invVal = invQm;
    float zeroVal = 0.0f;
    set_vector_mask(0, ~0ULL);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(s0), 0xFFFFF000u, 1, 1, 1, 8, 8);
    vmuls(sU, rMax, invVal, reps, 1, 1, 8, 8);
    set_cmpmask(selTmp);
    pipe_barrier(PIPE_V);
    set_vector_mask(~0ULL, ~0ULL);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(s1), reinterpret_cast<__ubuf__ uint16_t*>(sU),
        reinterpret_cast<__ubuf__ uint16_t*>(s0), reps, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, ~0ULL);
    vsub(s2, sU, s1, reps, 1, 1, 1, 8, 8, 8);
    vmuls(s3, s1, qmVal, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(s4, rMax, s3, reps, 1, 1, 1, 8, 8, 8);
    vmuls(s5, s2, qmVal, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(s4, s4, s5, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(s4, s4, invVal, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(sU, sU, s4, reps, 1, 1, 1, 8, 8, 8);
    vcmpvs_gt(mTmp, rMax, zeroVal, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (mode == 3) {
        QsCeilPow2Vec(sU, s0, maskExp, reps);
    }
    vsel(sU, sU, one64, reps, 1, 1, 1, 8, 8, 0, 2);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) void QsMergeTop2Bot2Pair(
    __ubuf__ float* h1a, __ubuf__ float* h2a, __ubuf__ float* l1a, __ubuf__ float* l2a,
    __ubuf__ float* h1b, __ubuf__ float* h2b, __ubuf__ float* l1b, __ubuf__ float* l2b,
    __ubuf__ float* t0, __ubuf__ float* t1, __ubuf__ float* t2, __ubuf__ float* t3, uint8_t reps)
{
    vmin(t0, h1a, h1b, reps, 1, 1, 1, 8, 8, 8);
    vmax(t1, h2a, h2b, reps, 1, 1, 1, 8, 8, 8);
    vmax(t2, l1a, l1b, reps, 1, 1, 1, 8, 8, 8);
    vmin(t3, l2a, l2b, reps, 1, 1, 1, 8, 8, 8);
    vmax(h1a, h1a, h1b, reps, 1, 1, 1, 8, 8, 8);
    vmin(l1a, l1a, l1b, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(h2a, t0, t1, reps, 1, 1, 1, 8, 8, 8);
    vmin(l2a, t2, t3, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) void QsStoreScaleZpAlign(
    __gm__ float* sG, __gm__ int32_t* zG, __ubuf__ float* sU, __ubuf__ int32_t* zU, int32_t cLen)
{
    if ((cLen & 7) == 0) {
        copy_ubuf_to_gm(sG, sU, 0, 1, static_cast<uint16_t>(cLen >> 3), 0, 0);
        copy_ubuf_to_gm(zG, zU, 0, 1, static_cast<uint16_t>(cLen >> 3), 0, 0);
    } else {
        uint32_t bytes = static_cast<uint32_t>(cLen * 4);
        copy_ubuf_to_gm_align_b32(sG, sU, 0, 1, bytes, 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b32(zG, zU, 0, 1, bytes, 0, 0, 0, 0);
    }
}

static __aicore__ __attribute__((always_inline)) void QsPctInterpEndpoints(
    __ubuf__ float* sc0, __ubuf__ float* sc1,
    __ubuf__ float* vHi1, __ubuf__ float* vHi0, __ubuf__ float* vLo0, __ubuf__ float* vLo1,
    int32_t hi0, int32_t hi1, int32_t lo0, int32_t lo1,
    float fHi, float omfHi, float fLo, float omfLo)
{
    float zeroVal = 0.0f;
    if (hi0 != hi1) {
        vsub(sc0, vHi1, vHi0, 1, 1, 1, 1, 8, 8, 8);
    } else {
        vadds(sc0, vHi1, zeroVal, 1, 1, 1, 8, 8);
    }
    if (lo0 != lo1) {
        vsub(sc1, vLo1, vLo0, 1, 1, 1, 1, 8, 8, 8);
    } else {
        vadds(sc1, vLo0, zeroVal, 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    if (hi0 != hi1) {
        float wHi = (fHi >= 0.5f) ? omfHi : fHi;
        vmuls(sc0, sc0, wHi, 1, 1, 1, 8, 8);
    }
    if (lo0 != lo1) {
        float wLo = (fLo >= 0.5f) ? omfLo : fLo;
        vmuls(sc1, sc1, wLo, 1, 1, 1, 8, 8);
    }
    if (hi0 != hi1 || lo0 != lo1) {
        pipe_barrier(PIPE_V);
        if (hi0 != hi1) {
            if (fHi >= 0.5f) {
                vsub(sc0, vHi1, sc0, 1, 1, 1, 1, 8, 8, 8);
            } else {
                vadd(sc0, vHi0, sc0, 1, 1, 1, 1, 8, 8, 8);
            }
        }
        if (lo0 != lo1) {
            if (fLo >= 0.5f) {
                vsub(sc1, vLo1, sc1, 1, 1, 1, 1, 8, 8, 8);
            } else {
                vadd(sc1, vLo0, sc1, 1, 1, 1, 1, 8, 8, 8);
            }
        }
        pipe_barrier(PIPE_V);
    }
}

static __aicore__ __attribute__((always_inline)) void QsPctEndpointsToScale(
    __ubuf__ float* sU, __ubuf__ float* bA, __ubuf__ float* sc0, __ubuf__ float* sc1,
    __ubuf__ float* oneV, __ubuf__ uint8_t* mLo, __ubuf__ uint32_t* selTmp, float invQm)
{
    float zeroF = 0.0f;
    float invVal = invQm;
    set_vector_mask(0, ~0ULL);
    vabs(sc0, sc0, 1, 1, 1, 8, 8);
    vabs(sc1, sc1, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(bA, sc0, sc1, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(sU, bA, invVal, 1, 1, 1, 8, 8);
    vcmpvs_gt(mLo, bA, zeroF, 1, 1, 1, 8, 8);
    set_cmpmask(selTmp);
    pipe_barrier(PIPE_V);
    vsel(sU, sU, oneV, 1, 1, 1, 1, 8, 8, 0, 2);
}

static __aicore__ __attribute__((always_inline)) void QsReduceMask1024To32(
    __ubuf__ uint16_t* dst, __ubuf__ uint16_t* src)
{
    set_vector_mask(~0ULL, ~0ULL);
    vor(dst, src, src + 256, 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vor(dst, dst, dst + 128, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, ~0ULL);
    vor(dst, dst, dst + 64, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, 0xFFFFFFFFULL);
    vor(dst, dst, dst + 32, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, 0xFFFFULL);
    vor(dst, dst, dst + 16, 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
}

#endif

}

#endif
