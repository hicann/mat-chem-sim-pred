/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_QS_TINYSYM_H
#define QIJI_QS_TINYSYM_H

#include <cstdint>
#include "kernel_operator.h"
#include "kunit_qs_vec_common.h"
#include "kunit_qs_universal.h"

namespace qiji_qs_dev {

#if defined(__CCE_AICORE__) && !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__) && \
    !defined(__DAV_C310_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

struct QsSymUb {
    __ubuf__ float* xU;
    __ubuf__ float* wU;
    __ubuf__ int16_t* s16U;
    __ubuf__ int8_t* qOut;
    __ubuf__ uint8_t* mVal;
    __ubuf__ uint8_t* mPos;
    __ubuf__ uint32_t* pVal;
    __ubuf__ uint32_t* pPos;
    __ubuf__ float* sU;
    __ubuf__ float* invU;
    __ubuf__ float* oneV;
    __ubuf__ float* zeroV;
    __ubuf__ float* tmpV;
    __ubuf__ uint32_t* maskExp;
    __ubuf__ int32_t* exp254;
    __ubuf__ uint32_t* sh4;
    __ubuf__ uint32_t* sh2;
};

static __aicore__ inline QsSymUb QsMakeSymUb()
{
    QsSymUb ub;
    ub.xU = reinterpret_cast<__ubuf__ float*>(0);
    ub.wU = reinterpret_cast<__ubuf__ float*>(32768);
    ub.s16U = reinterpret_cast<__ubuf__ int16_t*>(65536);
    ub.qOut = reinterpret_cast<__ubuf__ int8_t*>(98304);
    ub.mVal = reinterpret_cast<__ubuf__ uint8_t*>(106496);
    ub.mPos = reinterpret_cast<__ubuf__ uint8_t*>(108544);
    ub.pVal = reinterpret_cast<__ubuf__ uint32_t*>(108800);
    ub.pPos = reinterpret_cast<__ubuf__ uint32_t*>(109056);
    ub.sU = reinterpret_cast<__ubuf__ float*>(109312);
    ub.invU = reinterpret_cast<__ubuf__ float*>(109824);
    ub.oneV = reinterpret_cast<__ubuf__ float*>(110080);
    ub.zeroV = reinterpret_cast<__ubuf__ float*>(110336);
    ub.tmpV = reinterpret_cast<__ubuf__ float*>(111104);
    ub.maskExp = reinterpret_cast<__ubuf__ uint32_t*>(111360);
    ub.exp254 = reinterpret_cast<__ubuf__ int32_t*>(111616);
    ub.sh4 = reinterpret_cast<__ubuf__ uint32_t*>(111872);
    ub.sh2 = reinterpret_cast<__ubuf__ uint32_t*>(112128);
    return ub;
}

static __aicore__ inline void QsTinySymInitShuffle(const QsSymUb& ub, int32_t cLen)
{
    if (cLen > 4) {
        return;
    }
    __ubuf__ uint64_t* a64 = reinterpret_cast<__ubuf__ uint64_t*>(ub.sh4);
    a64[0] = 0x0000001400000010ULL;
    a64[1] = 0x0000001C00000018ULL;
    a64[2] = 0x0000000400000000ULL;
    a64[3] = 0x0000000C00000008ULL;
    for (int32_t i = 4; i < 32; ++i) {
        a64[i] = 0ULL;
    }
    if (cLen == 2) {
        __ubuf__ uint64_t* b64 = reinterpret_cast<__ubuf__ uint64_t*>(ub.sh2);
        b64[0] = 0x0000000C00000008ULL;
        b64[1] = 0x0000000400000000ULL;
        b64[2] = 0x0000000C00000008ULL;
        b64[3] = 0x0000000400000000ULL;
        for (int32_t i = 4; i < 32; ++i) {
            b64[i] = 0ULL;
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
}

static __aicore__ inline void QsTinySymReduceSub64(const QsSymUb& ub, __ubuf__ float* rMax, int32_t cLen)
{
    set_vector_mask(0, 0xFFFFFFFFULL);
    vmax(ub.wU, ub.wU, ub.wU + 32, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (cLen == 16) {
        set_vector_mask(0, 0xFFFFULL);
        vmax(rMax, ub.wU, ub.wU + 16, 4, 1, 1, 1, 2, 0, 0);
        pipe_barrier(PIPE_V);
        return;
    }
    set_vector_mask(0, 0xFFFFULL);
    vmax(ub.wU, ub.wU, ub.wU + 16, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (cLen == 8) {
        set_vector_mask(0, 0xFFULL);
        vmax(rMax, ub.wU, ub.wU + 8, 8, 1, 1, 1, 1, 0, 0);
        pipe_barrier(PIPE_V);
        return;
    }
    set_vector_mask(0, 0xFFULL);
    vmax(ub.wU, ub.wU, ub.wU + 8, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    uint32_t wAddr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ub.wU));
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(ub.tmpV), ub.sh4, wAddr, 8, 1);
    pipe_barrier(PIPE_V);
    if (cLen == 4) {
        vmax(rMax, ub.wU, ub.tmpV, 8, 1, 1, 1, 1, 0, 0);
    } else {
        vmax(ub.wU, ub.wU, ub.tmpV, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(ub.tmpV), ub.sh2, wAddr, 8, 1);
        pipe_barrier(PIPE_V);
        vmax(rMax, ub.wU, ub.tmpV, 8, 1, 1, 1, 1, 0, 0);
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ inline void QsTinySymReduceMax(const QsSymUb& ub, __ubuf__ float* rMax, uint8_t rep, int32_t cLen)
{
    set_vector_mask(0, ~0ULL);
    vabs(ub.wU, ub.xU, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t cur = static_cast<int32_t>(rep); cur > 1; cur >>= 1) {
        int32_t h = cur >> 1;
        vmax(ub.wU, ub.wU, ub.wU + h * 64, static_cast<uint8_t>(h), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    QsTinySymReduceSub64(ub, rMax, cLen);
}

static __aicore__ inline void QsTinySymRepairNan(
    const QsSymUb& ub, __gm__ float* sG, __gm__ int32_t* zG, int32_t cLen, uint8_t rep, float invQm)
{
    float zeroF = 0.0f;
    float invVal = invQm;
    __ubuf__ float* rMax = ub.wU + 64;
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    vector_dup(ub.pVal, 106496u, 1, 1, 1, 8, 8);
    vcmpv_eq(ub.mVal, ub.xU, ub.xU, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_cmpmask(ub.pVal);
    pipe_barrier(PIPE_V);
    vsel(ub.xU, ub.xU, ub.zeroV, rep, 1, 1, 1, 8, 8, 0, 2);
    pipe_barrier(PIPE_V);
    QsTinySymReduceMax(ub, rMax, rep, cLen);
    set_vector_mask(0, ~0ULL);
    vmuls(ub.sU, rMax, invVal, 1, 1, 1, 8, 8);
    vcmpvs_gt(ub.mPos, rMax, zeroF, 1, 1, 1, 8, 8);
    set_cmpmask(ub.pPos);
    pipe_barrier(PIPE_V);
    vsel(ub.sU, ub.sU, ub.oneV, 1, 1, 1, 1, 8, 8, 0, 2);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pipe_barrier(PIPE_V);
    vdiv(ub.invU, ub.oneV, ub.sU, 1, 1, 1, 1, 8, 0, 8);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    QsStoreScaleZpAlign(sG, zG, ub.sU, reinterpret_cast<__ubuf__ int32_t*>(ub.zeroV), cLen);
    pipe_barrier(PIPE_V);
}

static __aicore__ inline void QsTinySymLargeNPath(
    const QsSymUb& ub, __gm__ float* sG, __gm__ int32_t* zG, __gm__ int8_t* qG,
    int32_t nLen, int32_t cLen, uint8_t rep, float invQm)
{
    vsel(ub.sU, ub.sU, ub.oneV, 1, 1, 1, 1, 8, 8, 0, 2);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pipe_barrier(PIPE_V);
    vdiv(ub.invU, ub.oneV, ub.sU, 1, 1, 1, 1, 8, 0, 8);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    QsStoreScaleZpAlign(sG, zG, ub.sU, reinterpret_cast<__ubuf__ int32_t*>(ub.zeroV), cLen);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint64_t chMask = (1ULL << cLen) - 1ULL;
    if ((reinterpret_cast<__ubuf__ uint64_t*>(ub.mVal)[0] & chMask) != chMask) {
        QsTinySymRepairNan(ub, sG, zG, cLen, rep, invQm);
    }
    vmul(ub.wU, ub.xU, ub.invU, rep, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vconv_f322s16r(ub.s16U, ub.wU, rep, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    QsPackS16ToS8(ub.qOut, ub.s16U, nLen);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(qG, ub.qOut, 0, 1, static_cast<uint16_t>(nLen >> 5), 0, 0);
}

static __aicore__ inline void QsTinySymMode3OrSmallPath(
    const QsSymUb& ub, GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR q,
    int64_t mLen, int32_t nLen, int32_t cLen, int32_t mode, int32_t qmin, int32_t qmax, uint8_t rep)
{
    __gm__ float* sG = reinterpret_cast<__gm__ float*>(scale);
    __gm__ int32_t* zG = reinterpret_cast<__gm__ int32_t*>(zp);
    if (mode == 3) {
        QsCeilPow2Vec(ub.sU, ub.tmpV, ub.maskExp, 1);
        vsel(ub.sU, ub.sU, ub.oneV, 1, 1, 1, 1, 8, 8, 0, 2);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        pipe_barrier(PIPE_V);
        vsub(reinterpret_cast<__ubuf__ int32_t*>(ub.invU), ub.exp254,
            reinterpret_cast<__ubuf__ int32_t*>(ub.sU), 1, 1, 1, 1, 8, 0, 8);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        QsStoreScaleZpAlign(sG, zG, ub.sU, reinterpret_cast<__ubuf__ int32_t*>(ub.zeroV), cLen);
        pipe_barrier(PIPE_V);
        vmul(ub.wU, ub.xU, ub.invU, rep, 1, 1, 1, 8, 8, 0);
    } else {
        vsel(ub.sU, ub.sU, ub.oneV, 1, 1, 1, 1, 8, 8, 0, 2);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        pipe_barrier(PIPE_V);
        vdiv(ub.wU, ub.xU, ub.sU, rep, 1, 1, 1, 8, 8, 0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        QsStoreScaleZpAlign(sG, zG, ub.sU, reinterpret_cast<__ubuf__ int32_t*>(ub.zeroV), cLen);
    }
    pipe_barrier(PIPE_V);
    vconv_f322s16r(ub.s16U, ub.wU, rep, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    QsPackS16ToS8(ub.qOut, ub.s16U, nLen);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint64_t chMask = (1ULL << cLen) - 1ULL;
    if ((reinterpret_cast<__ubuf__ uint64_t*>(ub.mVal)[0] & chMask) != chMask) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        QsRunUniversalChunked(x, scale, zp, q, mLen, cLen, mode, qmin, qmax, 100.0f, 0, cLen);
        return;
    }
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int8_t*>(q), ub.qOut, 0, 1, static_cast<uint16_t>(nLen >> 5), 0, 0);
}

static __aicore__ inline void QsTinySymInitUb(
    const QsSymUb& ub, GM_ADDR x, int32_t nLen, int32_t cLen, int32_t mode)
{
    copy_gm_to_ubuf(ub.xU, reinterpret_cast<__gm__ float*>(x), 0, 1, static_cast<uint16_t>(nLen >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    QsTinySymInitShuffle(ub, cLen);
    float zeroF = 0.0f;
    float oneF = 1.0f;
    set_deqscale((1ULL << 46) | 0x3F800000ULL);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vector_dup(ub.pPos, 108544u, 1, 1, 1, 8, 8);
    vector_dup(ub.oneV, oneF, 1, 1, 1, 8, 8);
    vector_dup(ub.zeroV, zeroF, 1, 1, 1, 8, 8);
    if (mode == 3) {
        vector_dup(ub.maskExp, 0xFF800000u, 1, 1, 1, 8, 8);
        vector_dup(ub.exp254, static_cast<int32_t>(254 << 23), 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    if (cLen <= 4) {
        wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

static __aicore__ inline void QsRunTinySym(
    GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR q, int64_t mLen, uint64_t packedCfg)
{
    if (get_block_idx() != 0) {
        return;
    }
    int32_t nLen = static_cast<int32_t>((packedCfg >> 48) & 0xFFFFULL);
    int32_t cLen = static_cast<int32_t>((packedCfg >> 40) & 0xFFULL);
    int32_t mode = static_cast<int32_t>((packedCfg >> 32) & 0xFFULL);
    int32_t qmax = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>((packedCfg >> 16) & 0xFFFFULL)));
    int32_t qmin = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>(packedCfg & 0xFFFFULL)));
    uint8_t rep = static_cast<uint8_t>(nLen >> 6);
    float zeroF = 0.0f;
    float invQm = (qmax == 127) ? (1.0f / 127.0f) : ((qmax == 0) ? 1.0f : (1.0f / static_cast<float>(qmax)));
    QsSymUb ub = QsMakeSymUb();

    QsTinySymInitUb(ub, x, nLen, cLen, mode);
    __ubuf__ float* rMax = ub.wU + 64;
    QsTinySymReduceMax(ub, rMax, rep, cLen);
    set_vector_mask(0, ~0ULL);
    vcmpv_eq(ub.mVal, rMax, rMax, 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    vmuls(ub.sU, rMax, invQm, 1, 1, 1, 8, 8);
    vcmpvs_gt(ub.mPos, rMax, zeroF, 1, 1, 1, 8, 8);
    set_cmpmask(ub.pPos);
    pipe_barrier(PIPE_V);
    if (mode != 3 && nLen > 256) {
        QsTinySymLargeNPath(ub, reinterpret_cast<__gm__ float*>(scale), reinterpret_cast<__gm__ int32_t*>(zp),
            reinterpret_cast<__gm__ int8_t*>(q), nLen, cLen, rep, invQm);
    } else {
        QsTinySymMode3OrSmallPath(ub, x, scale, zp, q, mLen, nLen, cLen, mode, qmin, qmax, rep);
    }
}

#endif

}

#endif
