/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_QS_LARGEM_P1_H
#define QIJI_QS_LARGEM_P1_H

#include <cstdint>
#include "kernel_operator.h"
#include "kunit_qs_vec_common.h"

namespace qiji_qs_dev {

#if defined(__CCE_AICORE__) && !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__) && \
    !defined(__DAV_C310_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

static __aicore__ inline void QsLargeMInitAndZeroZp(
    __gm__ int32_t* zG, int32_t bi, int32_t bn, int32_t mode)
{
    __ubuf__ float* sU = reinterpret_cast<__ubuf__ float*>(163840);
    __ubuf__ float* scr = reinterpret_cast<__ubuf__ float*>(181248);
    __ubuf__ float* oneV = reinterpret_cast<__ubuf__ float*>(185344);
    __ubuf__ float* negOneV = reinterpret_cast<__ubuf__ float*>(185600);
    __ubuf__ uint32_t* selTmp = reinterpret_cast<__ubuf__ uint32_t*>(186112);
    __ubuf__ uint32_t* maskExp = reinterpret_cast<__ubuf__ uint32_t*>(186368);
    __ubuf__ int32_t* exp254 = reinterpret_cast<__ubuf__ int32_t*>(186624);
    float zeroF = 0.0f;
    float oneF = 1.0f;
    float negOneF = -1.0f;

    set_deqscale((1ULL << 46) | 0x3F800000ULL);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vector_dup(sU, zeroF, 32, 1, 1, 8, 8);
    vector_dup(scr, zeroF, 1, 1, 1, 8, 8);
    vector_dup(oneV, oneF, 1, 1, 1, 8, 8);
    vector_dup(negOneV, negOneF, 1, 1, 1, 8, 8);
    vector_dup(selTmp, 185856u, 1, 1, 1, 8, 8);
    if (mode == 3) {
        vector_dup(maskExp, 0xFF800000u, 1, 1, 1, 8, 8);
        vector_dup(exp254, static_cast<int32_t>(254 << 23), 1, 1, 1, 8, 8);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    for (int64_t c0 = static_cast<int64_t>(bi) << 6; c0 < 2048; c0 += static_cast<int64_t>(bn) << 6) {
        copy_ubuf_to_gm(zG + c0, reinterpret_cast<__ubuf__ int32_t*>(scr), 0, 1, 8, 0, 0);
    }
}

static __aicore__ inline void QsLargeMPhase1Step(
    __gm__ float* xG, __ubuf__ float* src, __ubuf__ float* sU,
    int32_t ti, int32_t nT6, int32_t r0, int32_t r1, event_t ev)
{
    wait_flag(PIPE_MTE2, PIPE_V, ev);
    int32_t rr = r0 + ti * 6;
    int32_t rcc = (r1 - rr < 6) ? (r1 - rr) : 6;
    vabs(src, src, static_cast<uint8_t>(rcc * 32), 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (rcc == 6) {
        vmax(src, src, src + 6144, 96, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(src, src, src + 2048, 32, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(src, src, src + 4096, 32, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(sU, sU, src, 32, 1, 1, 1, 8, 8, 8);
    } else {
        for (int32_t r = 0; r < rcc; ++r) {
            vmax(sU, sU, src + r * 2048, 32, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }
    if (ti + 3 < nT6) {
        set_flag(PIPE_V, PIPE_MTE2, ev);
        wait_flag(PIPE_V, PIPE_MTE2, ev);
        int32_t rn = r0 + (ti + 3) * 6;
        int32_t rcn = (r1 - rn < 6) ? (r1 - rn) : 6;
        copy_gm_to_ubuf(src, xG + static_cast<int64_t>(rn) * 2048, 0, 1,
            static_cast<uint16_t>(rcn * 256), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, ev);
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ inline void QsLargeMPhase1Scan(
    __gm__ float* xG, __gm__ float* qScr, __gm__ int32_t* zG,
    int32_t bi, int32_t bn, int32_t r0, int32_t r1, int32_t myR, int32_t mode)
{
    __ubuf__ float* ring3[3] = {
        reinterpret_cast<__ubuf__ float*>(0),
        reinterpret_cast<__ubuf__ float*>(49152),
        reinterpret_cast<__ubuf__ float*>(98304)
    };
    __ubuf__ float* sU = reinterpret_cast<__ubuf__ float*>(163840);
    int32_t nT6 = (myR + 5) / 6;
    event_t ev3[3] = {EVENT_ID0, EVENT_ID1, EVENT_ID2};
    for (int32_t k = 0; k < 3 && k < nT6; ++k) {
        int32_t rr = r0 + k * 6;
        int32_t rc = (r1 - rr < 6) ? (r1 - rr) : 6;
        copy_gm_to_ubuf(ring3[k], xG + static_cast<int64_t>(rr) * 2048, 0, 1, static_cast<uint16_t>(rc * 256), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, ev3[k]);
    }
    QsLargeMInitAndZeroZp(zG, bi, bn, mode);
    for (int32_t ti = 0; ti < nT6; ++ti) {
        int32_t slot = ti % 3;
        QsLargeMPhase1Step(xG, ring3[slot], sU, ti, nT6, r0, r1, ev3[slot]);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(qScr + static_cast<int64_t>(bi) * 2048, sU, 0, 1, 256, 0, 0);
    AscendC::SyncAll<true>();
}

static __aicore__ inline void QsLargeMReduceGlobalScale(
    __gm__ float* qScr, __gm__ float* sG,
    int32_t bi, int32_t bn, int32_t mode, float qmaxF, float invQm)
{
    __ubuf__ float* buf = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ float* invU = reinterpret_cast<__ubuf__ float*>(172032);
    __ubuf__ float* scr = reinterpret_cast<__ubuf__ float*>(181248);
    __ubuf__ float* oneV = reinterpret_cast<__ubuf__ float*>(185344);
    __ubuf__ float* negOneV = reinterpret_cast<__ubuf__ float*>(185600);
    __ubuf__ uint8_t* mTmp = reinterpret_cast<__ubuf__ uint8_t*>(185856);
    __ubuf__ uint32_t* selTmp = reinterpret_cast<__ubuf__ uint32_t*>(186112);
    __ubuf__ uint32_t* maskExp = reinterpret_cast<__ubuf__ uint32_t*>(186368);

    for (int32_t chBlk = bi; chBlk < 32; chBlk += bn) {
        copy_gm_to_ubuf(buf, qScr + static_cast<int64_t>(chBlk) * 64, 0, static_cast<uint16_t>(bn), 8, 248, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        int32_t rem = bn;
        while (rem > 1) {
            int32_t h = rem >> 1;
            vmax(buf, buf, buf + h * 64, static_cast<uint8_t>(h), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            if ((rem & 1) != 0) {
                vmax(buf, buf, buf + (rem - 1) * 64, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
            rem = h;
        }
        QsDeriveExactScaleSym(invU, buf, oneV, scr, mTmp, selTmp, maskExp, mode, qmaxF, invQm, 1);
        vcmpv_eq(mTmp, buf, buf, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsel(invU, invU, negOneV, 1, 1, 1, 1, 8, 8, 0, 2);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(sG + static_cast<int64_t>(chBlk) * 64, invU, 0, 1, 8, 0, 0);
        if (chBlk + bn < 32) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }
    }
    AscendC::SyncAll<true>();
}

#endif

}

#endif
