/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_QS_LARGEM_P2_H
#define QIJI_QS_LARGEM_P2_H

#include <cstdint>
#include "kernel_operator.h"
#include "kunit_qs_vec_common.h"
#include "kunit_qs_universal.h"
#include "kunit_qs_largem_p1.h"

namespace qiji_qs_dev {

#if defined(__CCE_AICORE__) && !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__) && \
    !defined(__DAV_C310_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

static __aicore__ inline bool QsPatchHitWord(
    __ubuf__ float* xp, __ubuf__ int8_t* qp, __ubuf__ float* sU, __ubuf__ float* invU,
    int32_t c0, uint64_t bits, int32_t qmin, int32_t qmax)
{
    bool chg = false;
    while (bits != 0ULL) {
        int32_t b = __builtin_ctzll(bits);
        bits &= (bits - 1ULL);
        int8_t nq = QsExactQuantF32InvScalar(xp[b], sU[c0 + b], invU[c0 + b], qmin, qmax);
        if (nq != qp[b]) {
            qp[b] = nq;
            chg = true;
        }
    }
    return chg;
}

static __aicore__ __attribute__((noinline)) void QsFlushLargeMHitBatch(
    __gm__ float* xG, __gm__ int8_t* qG, __ubuf__ float* xBuf, __ubuf__ int8_t* qBuf,
    __ubuf__ float* sU, __ubuf__ float* invU, const int32_t* hRow, const int32_t* hCol0,
    const uint64_t* hBits, int32_t nHit, int32_t qmin, int32_t qmax)
{
    if (nHit <= 0) {
        return;
    }
    for (int32_t k = 0; k < nHit; ++k) {
        int64_t off = static_cast<int64_t>(hRow[k]) * 2048 + hCol0[k];
        copy_gm_to_ubuf(xBuf + k * 64, xG + off, 0, 1, 8, 0, 0);
        copy_gm_to_ubuf(qBuf + k * 64, qG + off, 0, 1, 2, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    bool anyChg[32];
    for (int32_t k = 0; k < nHit; ++k) {
        anyChg[k] = QsPatchHitWord(xBuf + k * 64, qBuf + k * 64, sU, invU, hCol0[k], hBits[k], qmin, qmax);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    for (int32_t k = 0; k < nHit; ++k) {
        if (anyChg[k]) {
            int64_t off = static_cast<int64_t>(hRow[k]) * 2048 + hCol0[k];
            copy_ubuf_to_gm(qG + off, qBuf + k * 64, 0, 1, 2, 0, 0);
        }
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
}

static __aicore__ inline void QsLargeMScanAndFlushHits(
    __gm__ float* xG, __gm__ int8_t* qG, int32_t r0, int32_t myR, int32_t qmin, int32_t qmax)
{
    __ubuf__ float* p2In0 = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ float* tF = reinterpret_cast<__ubuf__ float*>(65536);
    __ubuf__ int8_t* outB0 = reinterpret_cast<__ubuf__ int8_t*>(114688);
    __ubuf__ uint8_t* mTileBase = reinterpret_cast<__ubuf__ uint8_t*>(131072);
    __ubuf__ float* sU = reinterpret_cast<__ubuf__ float*>(163840);
    __ubuf__ float* invU = reinterpret_cast<__ubuf__ float*>(172032);
    int32_t hRow[32];
    int32_t hCol0[32];
    uint64_t hBits[32];
    int32_t nHit = 0;
    for (int32_t r = 0; r < myR; ++r) {
        __ubuf__ const uint64_t* ro64 = reinterpret_cast<__ubuf__ const uint64_t*>(tF) + r * 32;
        if ((ro64[0] | ro64[1] | ro64[2] | ro64[3]) == 0ULL) {
            continue;
        }
        __ubuf__ const uint64_t* rw64 = reinterpret_cast<__ubuf__ const uint64_t*>(mTileBase) + r * 32;
        int32_t gr = r0 + r;
        for (int32_t w = 0; w < 32; ++w) {
            uint64_t bits = rw64[w];
            if (bits == 0ULL) {
                continue;
            }
            hRow[nHit] = gr;
            hCol0[nHit] = w << 6;
            hBits[nHit] = bits;
            if (++nHit == 32) {
                QsFlushLargeMHitBatch(xG, qG, p2In0, outB0, sU, invU, hRow, hCol0, hBits, 32, qmin, qmax);
                nHit = 0;
            }
        }
    }
    QsFlushLargeMHitBatch(xG, qG, p2In0, outB0, sU, invU, hRow, hCol0, hBits, nHit, qmin, qmax);
}

static __aicore__ inline void QsLargeMFixAllHits(
    __gm__ float* xG, __gm__ int8_t* qG, int32_t r0, int32_t myR, int32_t qmin, int32_t qmax)
{
    __ubuf__ uint16_t* mAcc16 = reinterpret_cast<__ubuf__ uint16_t*>(180224);
    QsReduceMask1024To32(mAcc16, mAcc16);
    __ubuf__ const uint64_t* a64 = reinterpret_cast<__ubuf__ const uint64_t*>(180224);
    if ((a64[0] | a64[1] | a64[2] | a64[3]) == 0ULL) {
        return;
    }
    __ubuf__ uint16_t* rOr = reinterpret_cast<__ubuf__ uint16_t*>(65536);
    __ubuf__ uint16_t* mb = reinterpret_cast<__ubuf__ uint16_t*>(131072);
    set_vector_mask(0, ~0ULL);
    vor(rOr, mb, mb + 64, static_cast<uint8_t>(myR), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, 0xFFFFFFFFULL);
    vor(rOr, rOr, rOr + 32, static_cast<uint8_t>(myR), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, 0xFFFFULL);
    vor(rOr, rOr, rOr + 16, static_cast<uint8_t>(myR), 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID3);
    QsLargeMScanAndFlushHits(xG, qG, r0, myR, qmin, qmax);
}

static __aicore__ inline void QsLargeMPhase2RecordHits(int32_t ti, int32_t rcc, uint8_t totRep)
{
    __ubuf__ float* tF = reinterpret_cast<__ubuf__ float*>(65536);
    __ubuf__ uint8_t* mTile = reinterpret_cast<__ubuf__ uint8_t*>(131072) + ti * 1024;
    __ubuf__ uint16_t* mAcc = reinterpret_cast<__ubuf__ uint16_t*>(180224);
    float thresh = 0.499988f;
    pipe_barrier(PIPE_V);
    if (rcc < 4) {
        vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(mTile), 0u, 4, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vabs(tF, tF, totRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_ge(mTile, tF, thresh, totRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(~0ULL, ~0ULL);
    vor(mAcc, mAcc, reinterpret_cast<__ubuf__ uint16_t*>(mTile), static_cast<uint8_t>(rcc), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ inline void QsLargeMPhase2PackAndNext(
    __gm__ float* xG, __gm__ int8_t* qG, __ubuf__ float* buf, __ubuf__ int8_t* outBuf,
    int32_t ti, int32_t nT1, int32_t r0, int32_t r1, int32_t rr, int32_t rcc,
    int32_t mode, event_t evIn, event_t evOut, bool& busyFlag)
{
    __ubuf__ float* tF = reinterpret_cast<__ubuf__ float*>(65536);
    __ubuf__ int16_t* s16U = reinterpret_cast<__ubuf__ int16_t*>(98304);
    uint8_t totRep = static_cast<uint8_t>(rcc * 32);
    uint8_t r256 = static_cast<uint8_t>((rcc * 2048) >> 8);
    set_vector_mask(~0ULL, ~0ULL);
    vconv_deqs162b8l(outBuf, s16U, r256, 1, 2, 8, 16);
    vconv_deqs162b8h(outBuf, s16U + 16, r256, 1, 2, 8, 16);
    set_flag(PIPE_V, PIPE_MTE3, evOut);
    if (mode == 0) {
        set_vector_mask(0, ~0ULL);
        vconv_s162f32(tF, s16U, totRep, 1, 1, 8, 4);
    }
    wait_flag(PIPE_V, PIPE_MTE3, evOut);
    copy_ubuf_to_gm(qG + static_cast<int64_t>(rr) * 2048, outBuf, 0, 1,
        static_cast<uint16_t>((rcc * 2048) >> 5), 0, 0);
    if (ti + 2 < nT1) {
        set_flag(PIPE_MTE3, PIPE_V, evOut);
        busyFlag = true;
    }
    if (mode == 0) {
        pipe_barrier(PIPE_V);
        vsub(tF, buf, tF, totRep, 1, 1, 1, 8, 8, 8);
    }
    if (ti + 2 < nT1) {
        set_flag(PIPE_V, PIPE_MTE2, evIn);
        wait_flag(PIPE_V, PIPE_MTE2, evIn);
        int32_t rn = r0 + (ti + 2) * 4;
        int32_t rcn = (r1 - rn < 4) ? (r1 - rn) : 4;
        copy_gm_to_ubuf(buf, xG + static_cast<int64_t>(rn) * 2048, 0, 1, static_cast<uint16_t>(rcn * 256), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, evIn);
    }
    if (mode == 0) {
        QsLargeMPhase2RecordHits(ti, rcc, totRep);
    }
}

static __aicore__ inline void QsLargeMPhase2Tile(
    __gm__ float* xG, __gm__ int8_t* qG, int32_t ti, int32_t nT1,
    int32_t r0, int32_t r1, int32_t mode, int32_t qmin, int32_t qmax, bool* outBusy)
{
    __ubuf__ float* p2In[2] = {reinterpret_cast<__ubuf__ float*>(0), reinterpret_cast<__ubuf__ float*>(32768)};
    __ubuf__ int8_t* outB[2] = {reinterpret_cast<__ubuf__ int8_t*>(114688), reinterpret_cast<__ubuf__ int8_t*>(122880)};
    __ubuf__ int16_t* s16U = reinterpret_cast<__ubuf__ int16_t*>(98304);
    __ubuf__ float* invU = reinterpret_cast<__ubuf__ float*>(172032);
    int32_t cur = ti & 1;
    event_t evIn = (cur != 0) ? EVENT_ID2 : EVENT_ID1;
    event_t evOut = (cur != 0) ? EVENT_ID3 : EVENT_ID0;
    wait_flag(PIPE_MTE2, PIPE_V, evIn);
    if (outBusy[cur]) {
        wait_flag(PIPE_MTE3, PIPE_V, evOut);
        outBusy[cur] = false;
    }
    int32_t rr = r0 + ti * 4;
    int32_t rcc = (r1 - rr < 4) ? (r1 - rr) : 4;
    uint8_t totRep = static_cast<uint8_t>(rcc * 32);
    __ubuf__ float* buf = p2In[cur];
    set_vector_mask(0, ~0ULL);
    for (int32_t r = 0; r < rcc; ++r) {
        vmul(buf + r * 2048, buf + r * 2048, invU, 32, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    if (qmin > -qmax) {
        float qminF = static_cast<float>(qmin);
        float qmaxF = static_cast<float>(qmax);
        vmaxs(buf, buf, qminF, totRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmins(buf, buf, qmaxF, totRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vconv_f322s16r(s16U, buf, totRep, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    QsLargeMPhase2PackAndNext(xG, qG, buf, outB[cur], ti, nT1, r0, r1, rr, rcc, mode, evIn, evOut, outBusy[cur]);
}

static __aicore__ inline bool QsLargeMPreparePhase2(
    __gm__ float* xG, __gm__ float* sG, int32_t r0, int32_t myR, int32_t nT1, int32_t mode)
{
    __ubuf__ float* sU = reinterpret_cast<__ubuf__ float*>(163840);
    __ubuf__ float* invU = reinterpret_cast<__ubuf__ float*>(172032);
    __ubuf__ float* scr = reinterpret_cast<__ubuf__ float*>(181248);
    __ubuf__ float* oneV = reinterpret_cast<__ubuf__ float*>(185344);
    __ubuf__ int32_t* exp254 = reinterpret_cast<__ubuf__ int32_t*>(186624);

    copy_gm_to_ubuf(sU, sG, 0, 1, 256, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (nT1 > 0) {
        int32_t c0 = (myR < 4) ? myR : 4;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ float*>(0), xG + static_cast<int64_t>(r0) * 2048,
            0, 1, static_cast<uint16_t>(c0 * 256), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    if (nT1 > 1) {
        int32_t c1 = (myR - 4 < 4) ? (myR - 4) : 4;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ float*>(32768), xG + static_cast<int64_t>(r0 + 4) * 2048,
            0, 1, static_cast<uint16_t>(c1 * 256), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vcmin(scr, sU, 32, 1, 1, 8, Order_t::ONLY_VALUE);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, 0xFFFFFFFFULL);
    vcmin(scr, scr, 1, 1, 1, 8, Order_t::ONLY_VALUE);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    set_vector_mask(0, ~0ULL);
    if (mode == 3) {
        vsub(reinterpret_cast<__ubuf__ int32_t*>(invU), exp254,
            reinterpret_cast<__ubuf__ int32_t*>(sU), 32, 1, 1, 1, 8, 0, 8);
    } else {
        vdiv(invU, oneV, sU, 32, 1, 1, 1, 8, 0, 8);
        set_vector_mask(~0ULL, ~0ULL);
        vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(180224), static_cast<uint16_t>(0), 4, 1, 1, 8, 8);
        set_vector_mask(0, ~0ULL);
    }
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    return (scr[0] >= 1.0e-30f);
}

static __aicore__ inline void QsLargeMFallback(
    GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR q,
    int64_t mLen64, int32_t bi, int32_t bn, int32_t nT1, int32_t mode, int32_t qmin, int32_t qmax)
{
    if (nT1 > 0) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    if (nT1 > 1) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    }
    AscendC::SyncAll<true>();
    int64_t cBeg = ((32LL * bi) / bn) * 64LL;
    int64_t cEnd = (bi == bn - 1) ? 2048LL : (((32LL * (bi + 1)) / bn) * 64LL);
    QsRunUniversalChunked(x, scale, zp, q, mLen64, 2048, mode, qmin, qmax, 100.0f, cBeg, cEnd);
}

static __aicore__ inline void QsRunLargeMSplit(
    GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR q,
    int64_t mLen64, uint64_t packedModeQR)
{
    int32_t bi = static_cast<int32_t>(get_block_idx());
    int32_t bn = static_cast<int32_t>(get_block_num());
    if (bn <= 0) {
        return;
    }
    int32_t mode = static_cast<int32_t>(static_cast<uint32_t>(packedModeQR >> 32));
    int32_t qmax = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>((packedModeQR >> 16) & 0xFFFFULL)));
    int32_t qmin = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>(packedModeQR & 0xFFFFULL)));
    int32_t mLen = static_cast<int32_t>(mLen64);
    float qmaxF = static_cast<float>(qmax);
    float invQm = (qmax == 127) ? (1.0f / 127.0f) : ((qmax == 0) ? 1.0f : (1.0f / qmaxF));
    int32_t baseR = mLen / bn;
    int32_t remR = mLen - baseR * bn;
    int32_t r0 = bi * baseR + ((bi < remR) ? bi : remR);
    int32_t r1 = r0 + baseR + ((bi < remR) ? 1 : 0);
    int32_t myR = r1 - r0;
    __gm__ float* xG = reinterpret_cast<__gm__ float*>(x);
    __gm__ float* sG = reinterpret_cast<__gm__ float*>(scale);
    __gm__ float* qScr = reinterpret_cast<__gm__ float*>(q);

    QsLargeMPhase1Scan(xG, qScr, reinterpret_cast<__gm__ int32_t*>(zp), bi, bn, r0, r1, myR, mode);
    QsLargeMReduceGlobalScale(qScr, sG, bi, bn, mode, qmaxF, invQm);
    int32_t nT1 = (myR + 3) >> 2;
    if (!QsLargeMPreparePhase2(xG, sG, r0, myR, nT1, mode)) {
        QsLargeMFallback(x, scale, zp, q, mLen64, bi, bn, nT1, mode, qmin, qmax);
        return;
    }
    bool outBusy[2] = {false, false};
    for (int32_t ti = 0; ti < nT1; ++ti) {
        QsLargeMPhase2Tile(xG, reinterpret_cast<__gm__ int8_t*>(q), ti, nT1, r0, r1, mode, qmin, qmax, outBusy);
    }
    if (mode == 0) {
        QsLargeMFixAllHits(xG, reinterpret_cast<__gm__ int8_t*>(q), r0, myR, qmin, qmax);
    }
}

#endif

}

#endif
