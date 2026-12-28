/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_QS_TINY1CH_H
#define QIJI_QS_TINY1CH_H

#include <cstdint>
#include "kernel_operator.h"
#include "kunit_qs_vec_common.h"
#include "kunit_qs_universal.h"

namespace qiji_qs_dev {

#if defined(__CCE_AICORE__) && !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__) && \
    !defined(__DAV_C310_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

static __aicore__ inline void QsTiny1ChScaleAndBroadcast(
    __gm__ float* sG, __gm__ int32_t* zG, int32_t qmax, uint64_t nMask)
{
    __ubuf__ float* xU = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ float* sU = reinterpret_cast<__ubuf__ float*>(256);
    __ubuf__ float* workU = reinterpret_cast<__ubuf__ float*>(768);
    __ubuf__ uint8_t* mVal = reinterpret_cast<__ubuf__ uint8_t*>(1280);
    __ubuf__ uint8_t* mPos = reinterpret_cast<__ubuf__ uint8_t*>(1536);
    __ubuf__ uint32_t* pPos = reinterpret_cast<__ubuf__ uint32_t*>(1792);
    __ubuf__ float* zeroV = reinterpret_cast<__ubuf__ float*>(2048);
    __ubuf__ float* oneV = reinterpret_cast<__ubuf__ float*>(2304);
    __ubuf__ uint32_t* idx0 = reinterpret_cast<__ubuf__ uint32_t*>(2560);
    __ubuf__ float* redV = reinterpret_cast<__ubuf__ float*>(2816);
    float qmaxF = static_cast<float>(qmax);
    float invQm = (qmax == 127) ? (1.0f / 127.0f) : ((qmax == 0) ? 1.0f : (1.0f / qmaxF));
    float zeroF = 0.0f;

    vabs(workU, xU, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmax(sU, workU, 1, 1, 1, 8, Order_t::ONLY_VALUE);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, 1ULL);
    vcmpv_eq(mVal, sU, sU, 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    vmuls(sU, sU, invQm, 1, 1, 1, 8, 8);
    vcmpvs_gt(mPos, sU, zeroF, 1, 1, 1, 8, 8);
    set_cmpmask(pPos);
    pipe_barrier(PIPE_V);
    vsel(sU, sU, oneV, 1, 1, 1, 1, 8, 8, 0, 2);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, nMask);
    uint32_t sAddr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(sU));
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(redV), idx0, sAddr, 8, 1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(sG, sU, 0, 1, 4, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(zG, reinterpret_cast<__ubuf__ int32_t*>(zeroV), 0, 1, 4, 0, 0, 0, 0);
    pipe_barrier(PIPE_V);
}

static __aicore__ inline void QsTiny1ChQuant(int32_t n, int32_t qmin, int32_t qmax)
{
    __ubuf__ float* xU = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ int8_t* qU = reinterpret_cast<__ubuf__ int8_t*>(512);
    __ubuf__ float* workU = reinterpret_cast<__ubuf__ float*>(768);
    __ubuf__ int16_t* s16U = reinterpret_cast<__ubuf__ int16_t*>(1024);
    __ubuf__ float* redV = reinterpret_cast<__ubuf__ float*>(2816);
    float qminF = static_cast<float>(qmin);
    float qmaxF = static_cast<float>(qmax);

    vdiv(workU, xU, redV, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (qmin > -qmax) {
        vmaxs(workU, workU, qminF, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmins(workU, workU, qmaxF, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vconv_f322s16r(s16U, workU, 1, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    QsPackS16ToS8(qU, s16U, n);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
}

static __aicore__ inline void QsTiny1ChLoadAndInit(GM_ADDR x, int32_t n, uint64_t nMask)
{
    __ubuf__ float* xU = reinterpret_cast<__ubuf__ float*>(0);
    __gm__ float* xG = reinterpret_cast<__gm__ float*>(x);
    if ((n & 7) == 0) {
        copy_gm_to_ubuf(xU, xG, 0, 1, static_cast<uint16_t>(n >> 3), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(xU, xG, 0, 1, static_cast<uint32_t>(n * 4), 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    float zeroF = 0.0f;
    float oneF = 1.0f;
    set_deqscale((1ULL << 46) | 0x3F800000ULL);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(2560), 0u, 1, 1, 1, 8, 8);
    set_vector_mask(0, nMask);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(1792), 1536u, 1, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ float*>(2048), zeroF, 1, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ float*>(2304), oneF, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

static __aicore__ inline void QsRunTiny1Ch(
    GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR q, uint64_t packedMeta)
{
    if (get_block_idx() != 0) {
        return;
    }
    int32_t n = static_cast<int32_t>(static_cast<uint32_t>(packedMeta >> 32));
    int32_t qmax = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>((packedMeta >> 16) & 0xFFFFULL)));
    int32_t qmin = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>(packedMeta & 0xFFFFULL)));
    uint64_t nMask = (n == 32) ? 0xFFFFFFFFULL : ((1ULL << n) - 1ULL);
    QsTiny1ChLoadAndInit(x, n, nMask);
    QsTiny1ChScaleAndBroadcast(
        reinterpret_cast<__gm__ float*>(scale), reinterpret_cast<__gm__ int32_t*>(zp), qmax, nMask);
    QsTiny1ChQuant(n, qmin, qmax);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    if ((reinterpret_cast<__ubuf__ uint64_t*>(1280)[0] & 1ULL) == 0ULL) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        QsRunUniversalChunked(x, scale, zp, q, n, 1, 0, qmin, qmax, 100.0f, 0, 1);
        return;
    }
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    __gm__ int8_t* qG = reinterpret_cast<__gm__ int8_t*>(q);
    __ubuf__ int8_t* qU = reinterpret_cast<__ubuf__ int8_t*>(512);
    if (n == 32) {
        copy_ubuf_to_gm(qG, qU, 0, 1, 1, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b8(qG, qU, 0, 1, static_cast<uint32_t>(n), 0, 0, 0, 0);
    }
}

#endif

}

#endif
