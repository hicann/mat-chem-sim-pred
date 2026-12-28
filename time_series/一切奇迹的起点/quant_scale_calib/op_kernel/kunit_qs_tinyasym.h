/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_QS_TINYASYM_H
#define QIJI_QS_TINYASYM_H

#include <cstdint>
#include "kernel_operator.h"
#include "kunit_qs_vec_common.h"

namespace qiji_qs_dev {

#if defined(__CCE_AICORE__) && !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__) && \
    !defined(__DAV_C310_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

struct QsAsymUb {
    __ubuf__ float* xU;
    __ubuf__ float* hiU;
    __ubuf__ float* loU;
    __ubuf__ int16_t* s16U;
    __ubuf__ int8_t* qOut;
    __ubuf__ uint8_t* mVal;
    __ubuf__ uint8_t* mPos;
    __ubuf__ uint32_t* pVal;
    __ubuf__ uint32_t* pPos;
    __ubuf__ float* sU;
    __ubuf__ int32_t* zU;
    __ubuf__ float* zpF;
    __ubuf__ int16_t* zpS16;
    __ubuf__ int16_t* qminS16;
    __ubuf__ int16_t* qmaxS16;
    __ubuf__ half* zeroH128;
    __ubuf__ float* oneV;
    __ubuf__ float* zeroV;
    __ubuf__ float* negInfV;
    __ubuf__ float* posInfV;
    __ubuf__ float* qminV;
    __ubuf__ float* t0;
    __ubuf__ float* t1;
    __ubuf__ float* t2;
    __ubuf__ uint32_t* sh4;
};

static __aicore__ inline QsAsymUb QsMakeAsymUb()
{
    QsAsymUb ub;
    ub.xU = reinterpret_cast<__ubuf__ float*>(0);
    ub.hiU = reinterpret_cast<__ubuf__ float*>(32768);
    ub.loU = reinterpret_cast<__ubuf__ float*>(65536);
    ub.s16U = reinterpret_cast<__ubuf__ int16_t*>(98304);
    ub.qOut = reinterpret_cast<__ubuf__ int8_t*>(131072);
    ub.mVal = reinterpret_cast<__ubuf__ uint8_t*>(139264);
    ub.mPos = reinterpret_cast<__ubuf__ uint8_t*>(141312);
    ub.pVal = reinterpret_cast<__ubuf__ uint32_t*>(141568);
    ub.pPos = reinterpret_cast<__ubuf__ uint32_t*>(141824);
    ub.sU = reinterpret_cast<__ubuf__ float*>(142080);
    ub.zU = reinterpret_cast<__ubuf__ int32_t*>(142336);
    ub.zpF = reinterpret_cast<__ubuf__ float*>(142592);
    ub.zpS16 = reinterpret_cast<__ubuf__ int16_t*>(142848);
    ub.qminS16 = reinterpret_cast<__ubuf__ int16_t*>(143104);
    ub.qmaxS16 = reinterpret_cast<__ubuf__ int16_t*>(143360);
    ub.zeroH128 = reinterpret_cast<__ubuf__ half*>(143616);
    ub.oneV = reinterpret_cast<__ubuf__ float*>(143872);
    ub.zeroV = reinterpret_cast<__ubuf__ float*>(144128);
    ub.negInfV = reinterpret_cast<__ubuf__ float*>(144384);
    ub.posInfV = reinterpret_cast<__ubuf__ float*>(144640);
    ub.qminV = reinterpret_cast<__ubuf__ float*>(145152);
    ub.t0 = reinterpret_cast<__ubuf__ float*>(145408);
    ub.t1 = reinterpret_cast<__ubuf__ float*>(145664);
    ub.t2 = reinterpret_cast<__ubuf__ float*>(145920);
    ub.sh4 = reinterpret_cast<__ubuf__ uint32_t*>(146176);
    return ub;
}

static __aicore__ inline void QsTinyAsymInitUb(
    const QsAsymUb& ub, int32_t cLen, int32_t qmin, int32_t qmax, bool noClamp)
{
    if (cLen == 4) {
        __ubuf__ uint64_t* a64 = reinterpret_cast<__ubuf__ uint64_t*>(ub.sh4);
        a64[0] = 0x0000001400000010ULL;
        a64[1] = 0x0000001C00000018ULL;
        a64[2] = 0x0000000400000000ULL;
        a64[3] = 0x0000000C00000008ULL;
        for (int32_t i = 4; i < 32; ++i) {
            a64[i] = 0ULL;
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    }
    float qminF = static_cast<float>(qmin);
    float oneF = 1.0f;
    set_deqscale((1ULL << 46) | 0x3F800000ULL);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vector_dup(ub.pPos, 141312u, 1, 1, 1, 8, 8);
    vector_dup(ub.oneV, oneF, 1, 1, 1, 8, 8);
    vector_dup(ub.qminV, qminF, 1, 1, 1, 8, 8);
    if (!noClamp) {
        set_vector_mask(~0ULL, ~0ULL);
        vector_dup(ub.qminS16, static_cast<int16_t>(qmin), 1, 1, 1, 8, 8);
        vector_dup(ub.qmaxS16, static_cast<int16_t>(qmax), 1, 1, 1, 8, 8);
        set_vector_mask(0, ~0ULL);
    }
    pipe_barrier(PIPE_V);
    if (cLen == 4) {
        wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

static __aicore__ inline void QsTinyAsymReduceTree(
    const QsAsymUb& ub, __ubuf__ float* sHi, __ubuf__ float* sLo, uint8_t rep, int32_t cLen)
{
    if (rep > 1) {
        int32_t h = static_cast<int32_t>(rep) >> 1;
        vmax(ub.hiU, sHi, sHi + h * 64, static_cast<uint8_t>(h), 1, 1, 1, 8, 8, 8);
        vmin(ub.loU, sLo, sLo + h * 64, static_cast<uint8_t>(h), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        for (int32_t cur = h; cur > 1; cur >>= 1) {
            int32_t nh = cur >> 1;
            vmax(ub.hiU, ub.hiU, ub.hiU + nh * 64, static_cast<uint8_t>(nh), 1, 1, 1, 8, 8, 8);
            vmin(ub.loU, ub.loU, ub.loU + nh * 64, static_cast<uint8_t>(nh), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        sHi = ub.hiU;
        sLo = ub.loU;
    }
    __ubuf__ float* hiOut = ub.hiU + 64;
    __ubuf__ float* loOut = ub.loU + 64;
    set_vector_mask(0, 0xFFFFFFFFULL);
    vmax(ub.hiU, sHi, sHi + 32, 1, 1, 1, 1, 8, 8, 8);
    vmin(ub.loU, sLo, sLo + 32, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, 0xFFFFULL);
    vmax(ub.hiU, ub.hiU, ub.hiU + 16, 1, 1, 1, 1, 8, 8, 8);
    vmin(ub.loU, ub.loU, ub.loU + 16, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, 0xFFULL);
    if (cLen == 8) {
        vmax(hiOut, ub.hiU, ub.hiU + 8, 8, 1, 1, 1, 1, 0, 0);
        vmin(loOut, ub.loU, ub.loU + 8, 8, 1, 1, 1, 1, 0, 0);
    } else {
        vmax(ub.hiU, ub.hiU, ub.hiU + 8, 1, 1, 1, 1, 8, 8, 8);
        vmin(ub.loU, ub.loU, ub.loU + 8, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(ub.t0), ub.sh4,
            static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ub.hiU)), 8, 1);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(ub.t1), ub.sh4,
            static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ub.loU)), 8, 1);
        pipe_barrier(PIPE_V);
        vmax(hiOut, ub.hiU, ub.t0, 8, 1, 1, 1, 1, 0, 0);
        vmin(loOut, ub.loU, ub.t1, 8, 1, 1, 1, 1, 0, 0);
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ inline void QsTinyAsymDeriveScaleZp(
    const QsAsymUb& ub, float invSpan, float qmaxF, bool handleAllNan)
{
    __ubuf__ float* hiOut = ub.hiU + 64;
    __ubuf__ float* loOut = ub.loU + 64;
    float zeroF = 0.0f;
    float invVal = invSpan;
    float qmVal = qmaxF;
    float kNegHuge = -3.0e38f;
    set_vector_mask(0, ~0ULL);
    vmins(ub.t0, loOut, zeroF, 1, 1, 1, 8, 8);
    vmaxs(ub.t1, hiOut, zeroF, 1, 1, 1, 8, 8);
    set_cmpmask(ub.pPos);
    pipe_barrier(PIPE_V);
    vsub(ub.t2, ub.t1, ub.t0, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(ub.sU, ub.t2, invVal, 1, 1, 1, 8, 8);
    vcmpvs_gt(ub.mPos, ub.t2, zeroF, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(ub.sU, ub.sU, ub.oneV, 1, 1, 1, 1, 8, 8, 0, 2);
    pipe_barrier(PIPE_V);
    vdiv(ub.t0, ub.t0, ub.sU, 1, 1, 1, 1, 8, 8, 8);
    vdiv(ub.t1, ub.oneV, ub.sU, 1, 1, 1, 1, 8, 0, 8);
    if (handleAllNan) {
        vcmpvs_gt(ub.mPos, hiOut, kNegHuge, 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vsub(ub.t0, ub.qminV, ub.t0, 1, 1, 1, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);
    if (handleAllNan) {
        vmins(ub.t0, ub.t0, qmVal, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vsel(ub.zpF, ub.t0, ub.zeroV, 1, 1, 1, 1, 8, 8, 0, 2);
    } else {
        vmins(ub.zpF, ub.t0, qmVal, 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vconv_f322s32r(ub.zU, ub.zpF, 1, 1, 1, 8, 8);
    vconv_f322s16r(ub.zpS16, ub.zpF, 1, 1, 1, 4, 8);
}

static __aicore__ inline void QsTinyAsymNanRepair(
    const QsAsymUb& ub, uint8_t rep, int32_t cLen, float invSpan, float qmaxF)
{
    float zeroF = 0.0f;
    float kNegInf = -3.4e38f;
    float kPosInf = 3.4e38f;
    vector_dup(ub.pVal, 139264u, 1, 1, 1, 8, 8);
    vector_dup(ub.zeroV, zeroF, 1, 1, 1, 8, 8);
    vector_dup(ub.negInfV, kNegInf, 1, 1, 1, 8, 8);
    vector_dup(ub.posInfV, kPosInf, 1, 1, 1, 8, 8);
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(ub.zeroH128, static_cast<half>(0.0f), 1, 1, 1, 8, 8);
    set_vector_mask(0, ~0ULL);
    pipe_barrier(PIPE_V);
    set_cmpmask(ub.pVal);
    pipe_barrier(PIPE_V);
    vcmpv_eq(ub.mVal, ub.xU, ub.xU, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(ub.hiU, ub.xU, ub.negInfV, rep, 1, 1, 1, 8, 8, 0, 2);
    vsel(ub.loU, ub.xU, ub.posInfV, rep, 1, 1, 1, 8, 8, 0, 2);
    pipe_barrier(PIPE_V);
    QsTinyAsymReduceTree(ub, ub.hiU, ub.loU, rep, cLen);
    QsTinyAsymDeriveScaleZp(ub, invSpan, qmaxF, true);
}

static __aicore__ inline void QsTinyAsymQuantStore(
    const QsAsymUb& ub, __gm__ float* sG, __gm__ int32_t* zG, __gm__ int8_t* qG,
    int32_t nLen, int32_t cLen, uint8_t rep, bool noClamp, bool hasNan)
{
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pipe_barrier(PIPE_V);
    if (nLen > 64) {
        vadds(ub.zpS16 + 64, ub.zpS16, static_cast<int16_t>(0), 1, 1, 1, 8, 8);
    }
    if (nLen <= 256) {
        vdiv(ub.hiU, ub.xU, ub.sU, rep, 1, 1, 1, 8, 8, 0);
    } else {
        vmul(ub.hiU, ub.xU, ub.t1, rep, 1, 1, 1, 8, 8, 0);
    }
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    QsStoreScaleZpAlign(sG, zG, ub.sU, ub.zU, cLen);
    pipe_barrier(PIPE_V);
    uint8_t r128 = static_cast<uint8_t>((nLen + 127) >> 7);
    vconv_f322s16r(ub.s16U, ub.hiU, rep, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(~0ULL, ~0ULL);
    vadd(ub.s16U, ub.s16U, ub.zpS16, r128, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    if (!noClamp) {
        vmax(ub.s16U, ub.s16U, ub.qminS16, r128, 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vmin(ub.s16U, ub.s16U, ub.qmaxS16, r128, 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
    }
    if (hasNan) {
        set_cmpmask(ub.pVal);
        pipe_barrier(PIPE_V);
        vsel(reinterpret_cast<__ubuf__ half*>(ub.s16U), reinterpret_cast<__ubuf__ half*>(ub.s16U),
            ub.zeroH128, r128, 1, 1, 1, 8, 8, 0, 2);
        pipe_barrier(PIPE_V);
    }
    QsPackS16ToS8(ub.qOut, ub.s16U, nLen);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(qG, ub.qOut, 0, 1, static_cast<uint16_t>(nLen >> 5), 0, 0);
}

static __aicore__ inline void QsRunTinyAsym(
    GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR q, uint64_t packedCfg)
{
    if (get_block_idx() != 0) {
        return;
    }
    int32_t nLen = static_cast<int32_t>((packedCfg >> 48) & 0xFFFFULL);
    int32_t cLen = static_cast<int32_t>((packedCfg >> 40) & 0xFFULL);
    int32_t qmax = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>((packedCfg >> 16) & 0xFFFFULL)));
    int32_t qmin = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>(packedCfg & 0xFFFFULL)));
    uint8_t rep = static_cast<uint8_t>(nLen >> 6);
    bool noClamp = (qmin == -128 && qmax == 127);
    float qmaxF = static_cast<float>(qmax);
    float spanF = qmaxF - static_cast<float>(qmin);
    float invSpan = noClamp ? (1.0f / 255.0f) : ((spanF == 0.0f) ? 1.0f : (1.0f / spanF));
    QsAsymUb ub = QsMakeAsymUb();

    copy_gm_to_ubuf(ub.xU, reinterpret_cast<__gm__ float*>(x), 0, 1, static_cast<uint16_t>(nLen >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    QsTinyAsymInitUb(ub, cLen, qmin, qmax, noClamp);
    QsTinyAsymReduceTree(ub, ub.xU, ub.xU, rep, cLen);
    set_vector_mask(0, ~0ULL);
    vcmpv_eq(ub.mVal, ub.hiU + 64, ub.hiU + 64, 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    QsTinyAsymDeriveScaleZp(ub, invSpan, qmaxF, false);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint64_t chMask = (1ULL << cLen) - 1ULL;
    bool hasNan = ((reinterpret_cast<__ubuf__ uint64_t*>(ub.mVal)[0] & chMask) != chMask);
    if (hasNan) {
        QsTinyAsymNanRepair(ub, rep, cLen, invSpan, qmaxF);
    }
    QsTinyAsymQuantStore(ub, reinterpret_cast<__gm__ float*>(scale), reinterpret_cast<__gm__ int32_t*>(zp),
        reinterpret_cast<__gm__ int8_t*>(q), nLen, cLen, rep, noClamp, hasNan);
}

#endif

}

#endif
