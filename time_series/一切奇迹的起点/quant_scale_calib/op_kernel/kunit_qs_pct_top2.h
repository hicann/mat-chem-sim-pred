/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_QS_PCT_TOP2_H
#define QIJI_QS_PCT_TOP2_H

#include <cstdint>
#include "kernel_operator.h"
#include "kunit_qs_vec_common.h"
#include "kunit_qs_universal.h"

namespace qiji_qs_dev {

#if defined(__CCE_AICORE__) && !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__) && \
    !defined(__DAV_C310_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

static __aicore__ inline void QsPctTop2ReduceFinal(
    __ubuf__ float* h1, __ubuf__ float* h2, __ubuf__ float* l1, __ubuf__ float* l2,
    __ubuf__ float* tA, __ubuf__ float* tB, __ubuf__ float* tC, __ubuf__ float* tD)
{
    set_vector_mask(0, 0xFFFFFFFFULL);
    QsMergeTop2Bot2Pair(h1, h2, l1, l2, h1 + 32, h2 + 32, l1 + 32, l2 + 32, tA, tB, tC, tD, 1);
    set_vector_mask(0, 0xFFFFULL);
    QsMergeTop2Bot2Pair(h1, h2, l1, l2, h1 + 16, h2 + 16, l1 + 16, l2 + 16, tA, tB, tC, tD, 1);
    set_vector_mask(0, 0xFFULL);
    QsMergeTop2Bot2Pair(h1, h2, l1, l2, h1 + 8, h2 + 8, l1 + 8, l2 + 8, tA, tB, tC, tD, 1);
}

static __aicore__ inline void QsPctTop2ReduceTree(
    uint8_t repAll, __ubuf__ float*& h1, __ubuf__ float*& h2,
    __ubuf__ float*& l1, __ubuf__ float*& l2)
{
    __ubuf__ float* xU = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ float* bA = reinterpret_cast<__ubuf__ float*>(32768);
    __ubuf__ float* bB = reinterpret_cast<__ubuf__ float*>(65536);
    __ubuf__ float* tA = reinterpret_cast<__ubuf__ float*>(98304);
    __ubuf__ float* tB = tA + 2048;
    __ubuf__ float* tC = reinterpret_cast<__ubuf__ float*>(114688);
    __ubuf__ float* tD = tC + 2048;
    int32_t halfR = static_cast<int32_t>(repAll) >> 1;
    int32_t halfN = halfR * 64;
    h1 = bA;
    h2 = bA + halfN;
    l1 = bB;
    l2 = bB + halfN;

    vmax(h1, xU, xU + halfN, static_cast<uint8_t>(halfR), 1, 1, 1, 8, 8, 8);
    vmin(l1, xU, xU + halfN, static_cast<uint8_t>(halfR), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (halfR > 1) {
        int32_t qR = halfR >> 1;
        int32_t qN = qR * 64;
        vmin(tA, h1, h1 + qN, static_cast<uint8_t>(qR), 1, 1, 1, 8, 8, 8);
        vmax(tC, l1, l1 + qN, static_cast<uint8_t>(qR), 1, 1, 1, 8, 8, 8);
        vmax(h1, h1, h1 + qN, static_cast<uint8_t>(qR), 1, 1, 1, 8, 8, 8);
        vmin(l1, l1, l1 + qN, static_cast<uint8_t>(qR), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(h2, tA, tC, static_cast<uint8_t>(qR), 1, 1, 1, 8, 8, 8);
        vmin(l2, tC, tA, static_cast<uint8_t>(qR), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        for (int32_t curR = qR; curR > 1; curR >>= 1) {
            int32_t nr = curR >> 1;
            int32_t nn = nr * 64;
            QsMergeTop2Bot2Pair(h1, h2, l1, l2, h1 + nn, h2 + nn, l1 + nn, l2 + nn,
                tA, tB, tC, tD, static_cast<uint8_t>(nr));
        }
    } else {
        float zeroF = 0.0f;
        vadds(h2, l1, zeroF, 1, 1, 1, 8, 8);
        vadds(l2, h1, zeroF, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    QsPctTop2ReduceFinal(h1, h2, l1, l2, tA, tB, tC, tD);
}

static __aicore__ inline void QsPctTop2Quantize(
    __gm__ float* sG, __gm__ int32_t* zG, int32_t nLen, int32_t qmin, int32_t qmax, uint8_t repAll)
{
    __ubuf__ float* xU = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ float* bA = reinterpret_cast<__ubuf__ float*>(32768);
    __ubuf__ float* bB = reinterpret_cast<__ubuf__ float*>(65536);
    __ubuf__ int16_t* s16U = reinterpret_cast<__ubuf__ int16_t*>(98304);
    __ubuf__ int8_t* qOut = reinterpret_cast<__ubuf__ int8_t*>(131072);
    __ubuf__ float* sU = reinterpret_cast<__ubuf__ float*>(141568);
    __ubuf__ float* invU = reinterpret_cast<__ubuf__ float*>(142080);
    __ubuf__ float* oneV = reinterpret_cast<__ubuf__ float*>(142592);
    __ubuf__ float* sc0 = reinterpret_cast<__ubuf__ float*>(143104);
    float zeroF = 0.0f;
    float qminF = static_cast<float>(qmin);
    float qmaxF = static_cast<float>(qmax);
    float invQm = (qmax == 127) ? (1.0f / 127.0f) : ((qmax == 0) ? 1.0f : (1.0f / qmaxF));

    QsPctEndpointsToScale(sU, bA, sc0, reinterpret_cast<__ubuf__ float*>(143360), oneV,
        reinterpret_cast<__ubuf__ uint8_t*>(139264), reinterpret_cast<__ubuf__ uint32_t*>(141312), invQm);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, 0xFFULL);
    vadds(sc0, sU, zeroF, 8, 1, 1, 1, 0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(sG, sU, 0, 1, 1, 0, 0);
    copy_ubuf_to_gm(zG, reinterpret_cast<__ubuf__ int32_t*>(141824), 0, 1, 1, 0, 0);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, ~0ULL);
    vdiv(invU, oneV, sc0, 1, 1, 1, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);
    vmul(bB, xU, invU, repAll, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    if (!(qmin == -128 && qmax == 127)) {
        vmaxs(bB, bB, qminF, repAll, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmins(bB, bB, qmaxF, repAll, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vconv_f322s16r(s16U, bB, repAll, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    QsPackS16ToS8(qOut, s16U, nLen);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
}

static __aicore__ inline void QsPctTop2InitLoad(GM_ADDR x, int32_t nLen)
{
    float oneF = 1.0f;
    float zeroF = 0.0f;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ float*>(0), reinterpret_cast<__gm__ float*>(x),
        0, 1, static_cast<uint16_t>(nLen >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_deqscale((1ULL << 46) | 0x3F800000ULL);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(141312), 139264u, 1, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ float*>(142592), oneF, 1, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ float*>(141824), zeroF, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

static __aicore__ inline void QsPctTop2Finalize(
    GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR q,
    int32_t mLen, int32_t nLen, int32_t qmin, int32_t qmax, uint64_t pctBits64)
{
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    if ((reinterpret_cast<__ubuf__ uint64_t*>(140288)[0] & 0xFFULL) != 0xFFULL) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        QsFloatBits uPct;
        uPct.u = static_cast<uint32_t>(pctBits64 & 0xFFFFFFFFULL);
        QsRunUniversalChunked(x, scale, zp, q, mLen, 8, 2, qmin, qmax, uPct.f, 0, 8);
        return;
    }
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int8_t*>(q), reinterpret_cast<__ubuf__ int8_t*>(131072),
        0, 1, static_cast<uint16_t>(nLen >> 5), 0, 0);
}

static __aicore__ inline void QsRunPctTop2(
    GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR q,
    uint64_t packedMCQR, uint64_t packedIdx, uint64_t packedFrac, uint64_t pctBits64)
{
    if (get_block_idx() != 0) {
        return;
    }
    int32_t mLen = static_cast<int32_t>((packedMCQR >> 48) & 0xFFFFULL);
    int32_t qmax = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>((packedMCQR >> 16) & 0xFFFFULL)));
    int32_t qmin = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>(packedMCQR & 0xFFFFULL)));
    int32_t nLen = mLen << 3;
    uint8_t repAll = static_cast<uint8_t>(nLen >> 6);
    QsPctTop2InitLoad(x, nLen);

    __ubuf__ float* h1 = nullptr;
    __ubuf__ float* h2 = nullptr;
    __ubuf__ float* l1 = nullptr;
    __ubuf__ float* l2 = nullptr;
    QsPctTop2ReduceTree(repAll, h1, h2, l1, l2);
    set_vector_mask(0, ~0ULL);
    vcmpv_eq(reinterpret_cast<__ubuf__ uint8_t*>(140288), h1, h1, 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);

    int32_t lo0 = static_cast<int32_t>(static_cast<uint16_t>(packedIdx & 0xFFFFULL));
    int32_t lo1 = static_cast<int32_t>(static_cast<uint16_t>((packedIdx >> 16) & 0xFFFFULL));
    int32_t hi0 = static_cast<int32_t>(static_cast<uint16_t>((packedIdx >> 32) & 0xFFFFULL));
    int32_t hi1 = static_cast<int32_t>(static_cast<uint16_t>((packedIdx >> 48) & 0xFFFFULL));
    QsFloatBits uFLo;
    QsFloatBits uFHi;
    uFLo.u = static_cast<uint32_t>(packedFrac & 0xFFFFFFFFULL);
    uFHi.u = static_cast<uint32_t>(packedFrac >> 32);
    QsPctInterpEndpoints(reinterpret_cast<__ubuf__ float*>(143104), reinterpret_cast<__ubuf__ float*>(143360),
        h1, h2, l1, l2, hi0, hi1, lo0, lo1, uFHi.f, 1.0f - uFHi.f, uFLo.f, 1.0f - uFLo.f);
    QsPctTop2Quantize(reinterpret_cast<__gm__ float*>(scale), reinterpret_cast<__gm__ int32_t*>(zp),
        nLen, qmin, qmax, repAll);
    QsPctTop2Finalize(x, scale, zp, q, mLen, nLen, qmin, qmax, pctBits64);
}

#endif

}

#endif
