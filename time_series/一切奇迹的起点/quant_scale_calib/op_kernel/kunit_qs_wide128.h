/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_QS_WIDE128_H
#define QIJI_QS_WIDE128_H

#include <cstdint>
#include "kernel_operator.h"
#include "kunit_qs_vec_common.h"
#include "kunit_qs_universal.h"

namespace qiji_qs_dev {

#if defined(__CCE_AICORE__) && !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__) && \
    !defined(__DAV_C310_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

static __aicore__ inline void QsWide128ReduceMax(
    __ubuf__ float* xU, __ubuf__ float* wU, int32_t mLen, uint8_t r64)
{
    set_vector_mask(0, ~0ULL);
    vabs(wU, xU, r64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t curR = mLen; curR > 1; curR >>= 1) {
        int32_t h = curR >> 1;
        vmax(wU, wU, wU + h * 128, static_cast<uint8_t>(h * 2), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        if ((curR & 1) != 0) {
            vmax(wU, wU, wU + (curR - 1) * 128, 2, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }
}

static __aicore__ inline bool QsWide128FixOneRow(
    int32_t r, const __ubuf__ uint64_t* m64, int32_t qmin, int32_t qmax)
{
    __ubuf__ float* xU = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ int8_t* qOut = reinterpret_cast<__ubuf__ int8_t*>(114688);
    __ubuf__ float* sU = reinterpret_cast<__ubuf__ float*>(122880);
    __ubuf__ float* invU = reinterpret_cast<__ubuf__ float*>(123392);
    int32_t w0 = r * 2;
    if ((m64[w0] | m64[w0 + 1]) == 0ULL) {
        return false;
    }
    bool chg = false;
    for (int32_t j = 0; j < 2; ++j) {
        uint64_t bits = m64[w0 + j];
        while (bits != 0ULL) {
            int32_t b = __builtin_ctzll(bits);
            bits &= (bits - 1ULL);
            int32_t ch = (j << 6) | b;
            int32_t idx = (r << 7) | ch;
            int8_t nq = QsExactQuantF32InvScalar(xU[idx], sU[ch], invU[ch], qmin, qmax);
            if (nq != qOut[idx]) {
                qOut[idx] = nq;
                chg = true;
            }
        }
    }
    return chg;
}

static __aicore__ inline void QsWide128FixBoundaryRows(
    __gm__ int8_t* qG, int64_t cLen, int64_t subC0, int32_t mLen, int32_t qmin, int32_t qmax)
{
    __ubuf__ int8_t* qOut = reinterpret_cast<__ubuf__ int8_t*>(114688);
    __ubuf__ const uint64_t* m64 = reinterpret_cast<__ubuf__ const uint64_t*>(124416);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
    int32_t dirtyRows[64];
    int32_t nDirty = 0;
    for (int32_t r = 0; r < mLen; ++r) {
        if (QsWide128FixOneRow(r, m64, qmin, qmax)) {
            dirtyRows[nDirty++] = r;
        }
    }
    if (nDirty > 0) {
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        for (int32_t k = 0; k < nDirty; ++k) {
            int32_t r = dirtyRows[k];
            copy_ubuf_to_gm(qG + static_cast<int64_t>(r) * cLen + subC0, qOut + (r << 7), 0, 1, 4, 0, 0);
        }
    }
}

static __aicore__ inline void QsWide128CheckMode0Hits(
    __gm__ int8_t* qG, int64_t cLen, int64_t subC0, int32_t mLen, uint8_t r64,
    uint16_t dstGap, int32_t qmin, int32_t qmax)
{
    __ubuf__ float* wU = reinterpret_cast<__ubuf__ float*>(32768);
    __ubuf__ float* fTmp = reinterpret_cast<__ubuf__ float*>(65536);
    __ubuf__ int16_t* s16 = reinterpret_cast<__ubuf__ int16_t*>(98304);
    __ubuf__ int8_t* qOut = reinterpret_cast<__ubuf__ int8_t*>(114688);
    __ubuf__ uint8_t* mHit = reinterpret_cast<__ubuf__ uint8_t*>(124416);
    __ubuf__ uint8_t* mOr = reinterpret_cast<__ubuf__ uint8_t*>(125440);
    float thresh = 0.499988f;

    set_vector_mask(0, ~0ULL);
    vconv_s162f32(fTmp, s16, r64, 1, 1, 8, 4);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(qG + subC0, qOut, 0, static_cast<uint16_t>(mLen), 4, 0, dstGap);
    pipe_barrier(PIPE_V);
    if (mLen < 64) {
        vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(mHit), 0u, 4, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vsub(fTmp, wU, fTmp, r64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vabs(fTmp, fTmp, r64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_ge(mHit, fTmp, thresh, r64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    QsReduceMask1024To32(reinterpret_cast<__ubuf__ uint16_t*>(mOr), reinterpret_cast<__ubuf__ uint16_t*>(mHit));
    __ubuf__ const uint64_t* o64 = reinterpret_cast<__ubuf__ const uint64_t*>(mOr);
    if ((o64[0] | o64[1] | o64[2] | o64[3]) != 0ULL) {
        QsWide128FixBoundaryRows(qG, cLen, subC0, mLen, qmin, qmax);
    }
}

static __aicore__ inline void QsWide128ScaleAndInv(
    __gm__ float* sG, __gm__ int32_t* zG, int64_t subC0, int32_t mode, int32_t qmax)
{
    __ubuf__ float* wU = reinterpret_cast<__ubuf__ float*>(32768);
    __ubuf__ float* sU = reinterpret_cast<__ubuf__ float*>(122880);
    __ubuf__ float* invU = reinterpret_cast<__ubuf__ float*>(123392);
    __ubuf__ int32_t* zU = reinterpret_cast<__ubuf__ int32_t*>(123904);
    __ubuf__ float* one64 = reinterpret_cast<__ubuf__ float*>(125952);
    __ubuf__ uint8_t* mTmp = reinterpret_cast<__ubuf__ uint8_t*>(126208);
    __ubuf__ uint32_t* selTmp = reinterpret_cast<__ubuf__ uint32_t*>(126464);
    __ubuf__ uint8_t* mNan = reinterpret_cast<__ubuf__ uint8_t*>(126720);
    __ubuf__ uint32_t* maskExp = reinterpret_cast<__ubuf__ uint32_t*>(126976);
    __ubuf__ int32_t* exp254 = reinterpret_cast<__ubuf__ int32_t*>(127232);
    __ubuf__ float* scr = reinterpret_cast<__ubuf__ float*>(127488);
    float qmaxF = static_cast<float>(qmax);
    float invQm = (qmax == 127) ? (1.0f / 127.0f) : ((qmax == 0) ? 1.0f : (1.0f / qmaxF));
    float minScaleF = 1.0e-30f;

    vcmpv_eq(mNan, wU, wU, 2, 1, 1, 1, 8, 8, 8);
    QsDeriveExactScaleSym(sU, wU, one64, scr, mTmp, selTmp, maskExp, mode, qmaxF, invQm, 2);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    set_vector_mask(0, ~0ULL);
    if (mode == 3) {
        vsub(reinterpret_cast<__ubuf__ int32_t*>(invU), exp254,
            reinterpret_cast<__ubuf__ int32_t*>(sU), 2, 1, 1, 1, 8, 0, 8);
    } else {
        vdiv(invU, one64, sU, 2, 1, 1, 1, 8, 0, 8);
        vcmpvs_ge(mTmp, sU, minScaleF, 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0, 0xFFULL);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(mNan), reinterpret_cast<__ubuf__ uint16_t*>(mNan),
            reinterpret_cast<__ubuf__ uint16_t*>(mTmp), 1, 1, 1, 1, 8, 8, 8);
        set_vector_mask(0, ~0ULL);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(sG + subC0, sU, 0, 1, 16, 0, 0);
    copy_ubuf_to_gm(zG + subC0, zU, 0, 1, 16, 0, 0);
    pipe_barrier(PIPE_V);
}

static __aicore__ inline void QsWide128QuantPack(int32_t mLen, int32_t qmin, int32_t qmax)
{
    int32_t nEl = mLen << 7;
    uint8_t r64 = static_cast<uint8_t>(nEl >> 6);
    float qminF = static_cast<float>(qmin);
    float qmaxF = static_cast<float>(qmax);
    __ubuf__ float* xU = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ float* wU = reinterpret_cast<__ubuf__ float*>(32768);
    __ubuf__ int16_t* s16 = reinterpret_cast<__ubuf__ int16_t*>(98304);
    __ubuf__ int8_t* qOut = reinterpret_cast<__ubuf__ int8_t*>(114688);
    __ubuf__ float* invU = reinterpret_cast<__ubuf__ float*>(123392);

    vmul(wU, xU, invU, static_cast<uint8_t>(mLen), 1, 1, 1, 16, 16, 0);
    vmul(wU + 64, xU + 64, invU + 64, static_cast<uint8_t>(mLen), 1, 1, 1, 16, 16, 0);
    pipe_barrier(PIPE_V);
    if (qmin > -qmax) {
        vmaxs(wU, wU, qminF, r64, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmins(wU, wU, qmaxF, r64, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vconv_f322s16r(s16, wU, r64, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    QsPackS16ToS8(qOut, s16, nEl);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
}

static __aicore__ inline void QsWide128ProcessChunk(
    GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR q,
    int64_t mLen64, int64_t cLen, int64_t subC0, int32_t mode, int32_t qmin, int32_t qmax,
    uint16_t srcGap, uint16_t dstGap)
{
    int32_t mLen = static_cast<int32_t>(mLen64);
    uint8_t r64 = static_cast<uint8_t>((mLen << 7) >> 6);
    __ubuf__ float* xU = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ float* wU = reinterpret_cast<__ubuf__ float*>(32768);
    __ubuf__ int8_t* qOut = reinterpret_cast<__ubuf__ int8_t*>(114688);

    copy_gm_to_ubuf(xU, reinterpret_cast<__gm__ float*>(x) + subC0, 0, static_cast<uint16_t>(mLen), 16, srcGap, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    QsWide128ReduceMax(xU, wU, mLen, r64);
    QsWide128ScaleAndInv(reinterpret_cast<__gm__ float*>(scale), reinterpret_cast<__gm__ int32_t*>(zp),
        subC0, mode, qmax);
    QsWide128QuantPack(mLen, qmin, qmax);
    if (mode == 0) {
        QsWide128CheckMode0Hits(reinterpret_cast<__gm__ int8_t*>(q), cLen, subC0, mLen, r64, dstGap, qmin, qmax);
    } else {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ int8_t*>(q) + subC0, qOut,
            0, static_cast<uint16_t>(mLen), 4, 0, dstGap);
    }
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    __ubuf__ const uint64_t* mn64 = reinterpret_cast<__ubuf__ const uint64_t*>(126720);
    if ((mn64[0] & mn64[1]) != ~0ULL) {
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
        QsRunUniversalChunked(x, scale, zp, q, mLen64, cLen, mode, qmin, qmax, 100.0f, subC0, subC0 + 128);
    }
}

static __aicore__ inline void QsRunWide128(
    GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR q,
    int64_t mLen, int64_t cLen, uint64_t packedModeQR)
{
    int32_t bi = static_cast<int32_t>(get_block_idx());
    int32_t bn = static_cast<int32_t>(get_block_num());
    int32_t nWork = static_cast<int32_t>(cLen >> 7);
    if (bi >= nWork || bn <= 0) {
        return;
    }
    int32_t mode = static_cast<int32_t>(static_cast<uint32_t>(packedModeQR >> 32));
    int32_t qmax = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>((packedModeQR >> 16) & 0xFFFFULL)));
    int32_t qmin = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>(packedModeQR & 0xFFFFULL)));
    uint16_t srcGap = static_cast<uint16_t>((cLen - 128) >> 3);
    uint16_t dstGap = static_cast<uint16_t>((cLen - 128) >> 5);
    float zeroF = 0.0f;
    float oneF = 1.0f;

    set_deqscale((1ULL << 46) | 0x3F800000ULL);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vector_dup(reinterpret_cast<__ubuf__ float*>(123904), zeroF, 2, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ float*>(125952), oneF, 1, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(126464), 126208u, 1, 1, 1, 8, 8);
    if (mode == 3) {
        vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(126976), 0xFF800000u, 1, 1, 1, 8, 8);
        vector_dup(reinterpret_cast<__ubuf__ int32_t*>(127232), static_cast<int32_t>(254 << 23), 1, 1, 1, 8, 8);
    }
    for (int32_t chunk = bi; chunk < nWork; chunk += bn) {
        QsWide128ProcessChunk(x, scale, zp, q, mLen, cLen, static_cast<int64_t>(chunk) << 7,
            mode, qmin, qmax, srcGap, dstGap);
        if (chunk + bn < nWork) {
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }
    }
}

#endif

}

#endif
