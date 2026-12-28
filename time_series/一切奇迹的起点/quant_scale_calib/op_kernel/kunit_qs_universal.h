/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_QS_UNIVERSAL_H
#define QIJI_QS_UNIVERSAL_H

#include <cstdint>
#include "kernel_operator.h"
#include "kunit_qs_scalar_math.h"

namespace qiji_qs_dev {

#if defined(__CCE_AICORE__) && !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__) && \
    !defined(__DAV_C310_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

struct QsChunkCfg {
    int64_t M;
    int64_t C;
    int64_t gC0;
    int32_t gC;
    int32_t gCPad;
    int32_t rowsBlk;
    bool contigAllC;
    bool fastRow;
    uint32_t strideInB;
    uint32_t strideOutB;
};

static __aicore__ inline void QsLoadChunk(
    __ubuf__ float* rowBuf, __gm__ float* xG, const QsChunkCfg& cfg, int64_t r0, int32_t rc)
{
    if (cfg.contigAllC) {
        copy_gm_to_ubuf_align_b32(
            rowBuf, xG + r0 * cfg.C, 0, 1, static_cast<uint32_t>(rc * cfg.gC * 4), 0, 0, 0, 0);
    } else if (cfg.fastRow && rc <= 4095) {
        copy_gm_to_ubuf_align_b32(rowBuf, xG + r0 * cfg.C + cfg.gC0, 0, static_cast<uint16_t>(rc),
            static_cast<uint32_t>(cfg.gC * 4), 0, 0, cfg.strideInB, 0);
    } else {
        for (int32_t rr = 0; rr < rc; ++rr) {
            copy_gm_to_ubuf_align_b32(rowBuf + rr * cfg.gCPad, xG + (r0 + rr) * cfg.C + cfg.gC0,
                0, 1, static_cast<uint32_t>(cfg.gC * 4), 0, 0, 0, 0);
        }
    }
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
}

static __aicore__ inline void QsStoreQChunk(
    __gm__ int8_t* qG, __ubuf__ int8_t* qBuf, const QsChunkCfg& cfg, int64_t r0, int32_t rc)
{
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    if (cfg.contigAllC) {
        copy_ubuf_to_gm_align_b8(
            qG + r0 * cfg.C, qBuf, 0, 1, static_cast<uint32_t>(rc * cfg.gC), 0, 0, 0, 0);
    } else if (cfg.fastRow && rc <= 4095) {
        copy_ubuf_to_gm_align_b8(qG + r0 * cfg.C + cfg.gC0, qBuf, 0, static_cast<uint16_t>(rc),
            static_cast<uint32_t>(cfg.gC), 0, 0, 0, cfg.strideOutB);
    } else {
        for (int32_t rr = 0; rr < rc; ++rr) {
            copy_ubuf_to_gm_align_b8(qG + (r0 + rr) * cfg.C + cfg.gC0, qBuf + rr * cfg.gCPad,
                0, 1, static_cast<uint32_t>(cfg.gC), 0, 0, 0, 0);
        }
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
}

static __aicore__ inline void QsScanMinMaxRows(
    __ubuf__ float* rowBuf, int32_t rc, int32_t gC, int32_t gCPad,
    float* loA, float* hiA, int32_t* nVal)
{
    for (int32_t rr = 0; rr < rc; ++rr) {
        for (int32_t c = 0; c < gC; ++c) {
            float v = rowBuf[rr * gCPad + c];
            if (v != v) {
                continue;
            }
            if (nVal[c] == 0) {
                loA[c] = v;
                hiA[c] = v;
            } else {
                loA[c] = (v < loA[c]) ? v : loA[c];
                hiA[c] = (v > hiA[c]) ? v : hiA[c];
            }
            nVal[c]++;
        }
    }
}

static __aicore__ inline void QsUniversalMinMaxGroup(
    __gm__ float* xG, __ubuf__ float* rowBuf, __ubuf__ float* sU, __ubuf__ int32_t* zU,
    const QsChunkCfg& cfg, int32_t mode, int32_t qmin, int32_t qmax,
    float* gS, int32_t* gZ, int32_t* nVal)
{
    float loA[64];
    float hiA[64];
    for (int32_t c = 0; c < cfg.gC; ++c) {
        loA[c] = 0.0f;
        hiA[c] = 0.0f;
        nVal[c] = 0;
    }
    for (int64_t r0 = 0; r0 < cfg.M; r0 += cfg.rowsBlk) {
        int32_t rc = static_cast<int32_t>((cfg.M - r0 < cfg.rowsBlk) ? (cfg.M - r0) : cfg.rowsBlk);
        QsLoadChunk(rowBuf, xG, cfg, r0, rc);
        QsScanMinMaxRows(rowBuf, rc, cfg.gC, cfg.gCPad, loA, hiA, nVal);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
    for (int32_t c = 0; c < cfg.gC; ++c) {
        float sc = 1.0f;
        int32_t zp = 0;
        if (nVal[c] > 0) {
            QsDeriveParamsScalar(loA[c], hiA[c], mode, qmin, qmax, sc, zp);
        }
        gS[c] = sc;
        gZ[c] = zp;
        sU[c] = sc;
        zU[c] = zp;
    }
}

static __aicore__ inline void QsAccumRadixHist(
    __gm__ float* xG, __ubuf__ float* rowBuf, const QsChunkCfg& cfg,
    int32_t c, int32_t sh, uint32_t pmask, uint32_t pref, int32_t* hist)
{
    for (int32_t b = 0; b < 256; ++b) {
        hist[b] = 0;
    }
    for (int64_t r0 = 0; r0 < cfg.M; r0 += cfg.rowsBlk) {
        int32_t rc = static_cast<int32_t>((cfg.M - r0 < cfg.rowsBlk) ? (cfg.M - r0) : cfg.rowsBlk);
        QsLoadChunk(rowBuf, xG, cfg, r0, rc);
        for (int32_t rr = 0; rr < rc; ++rr) {
            float v = rowBuf[rr * cfg.gCPad + c];
            if (v != v) {
                continue;
            }
            uint32_t k = QsFloatToKey(v);
            if ((k & pmask) == pref) {
                hist[(k >> sh) & 0xFFu]++;
            }
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
}

static __aicore__ inline uint32_t QsRadixSelectChannel(
    __gm__ float* xG, __ubuf__ float* rowBuf, const QsChunkCfg& cfg, int32_t c, int32_t targetIdx)
{
    int32_t hist[256];
    int32_t rem = targetIdx;
    uint32_t pref = 0u;
    uint32_t pmask = 0u;
    for (int32_t pass = 0; pass < 4; ++pass) {
        int32_t sh = 24 - pass * 8;
        QsAccumRadixHist(xG, rowBuf, cfg, c, sh, pmask, pref, hist);
        int32_t acc = 0;
        int32_t pick = 0;
        for (int32_t b = 0; b < 256; ++b) {
            if (acc + hist[b] > rem) {
                pick = b;
                break;
            }
            acc += hist[b];
        }
        rem -= acc;
        pref |= (static_cast<uint32_t>(pick) << sh);
        pmask |= (0xFFu << sh);
    }
    return pref;
}

static __aicore__ inline float QsUniversalPctScaleOne(
    __gm__ float* xG, __ubuf__ float* rowBuf, const QsChunkCfg& cfg,
    int32_t c, int32_t nValid, float pct, int32_t qmax)
{
    QsPctPos ci = QsComputePctPos(nValid, pct);
    int32_t tg[4] = {ci.lo0, ci.lo1, ci.hi0, ci.hi1};
    uint32_t pf[4] = {0u, 0u, 0u, 0u};
    for (int32_t qi = 0; qi < 4; ++qi) {
        if (qi > 0 && tg[qi] == tg[qi - 1]) {
            pf[qi] = pf[qi - 1];
        } else {
            pf[qi] = QsRadixSelectChannel(xG, rowBuf, cfg, c, tg[qi]);
        }
    }
    float vLo0 = QsKeyToFloat(pf[0]);
    float vLo1 = QsKeyToFloat(pf[1]);
    float vHi0 = QsKeyToFloat(pf[2]);
    float vHi1 = QsKeyToFloat(pf[3]);
    float pLo = (ci.fLo >= 0.5f) ? (vLo1 - ci.omfLo * (vLo1 - vLo0)) : (vLo0 + ci.fLo * (vLo1 - vLo0));
    float pHi = (ci.fHi >= 0.5f) ? (vHi1 - ci.omfHi * (vHi1 - vHi0)) : (vHi0 + ci.fHi * (vHi1 - vHi0));
    float a0 = QsAbsF(pLo);
    float a1 = QsAbsF(pHi);
    float rm = (a0 > a1) ? a0 : a1;
    if (rm <= 0.0f) {
        return 1.0f;
    }
    QsDf2 rmDf = {rm, 0.0f};
    return QsDivDfByF(rmDf, static_cast<float>(qmax));
}

static __aicore__ inline void QsUniversalPctGroup(
    __gm__ float* xG, __ubuf__ float* rowBuf, __ubuf__ float* sU, __ubuf__ int32_t* zU,
    const QsChunkCfg& cfg, int32_t qmax, float pct, float* gS, int32_t* gZ, int32_t* nVal)
{
    for (int32_t c = 0; c < cfg.gC; ++c) {
        nVal[c] = 0;
    }
    for (int64_t r0 = 0; r0 < cfg.M; r0 += cfg.rowsBlk) {
        int32_t rc = static_cast<int32_t>((cfg.M - r0 < cfg.rowsBlk) ? (cfg.M - r0) : cfg.rowsBlk);
        QsLoadChunk(rowBuf, xG, cfg, r0, rc);
        for (int32_t rr = 0; rr < rc; ++rr) {
            for (int32_t c = 0; c < cfg.gC; ++c) {
                float v = rowBuf[rr * cfg.gCPad + c];
                if (v == v) {
                    nVal[c]++;
                }
            }
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
    for (int32_t c = 0; c < cfg.gC; ++c) {
        float sc = (nVal[c] > 0) ? QsUniversalPctScaleOne(xG, rowBuf, cfg, c, nVal[c], pct, qmax) : 1.0f;
        gS[c] = sc;
        gZ[c] = 0;
        sU[c] = sc;
        zU[c] = 0;
    }
}

static __aicore__ inline QsChunkCfg QsMakeChunkCfg(int64_t M, int64_t C, int64_t gC0, int64_t cEnd)
{
    QsChunkCfg cfg;
    cfg.M = M;
    cfg.C = C;
    cfg.gC0 = gC0;
    cfg.gC = static_cast<int32_t>((cEnd - gC0 < 64) ? (cEnd - gC0) : 64);
    cfg.contigAllC = (gC0 == 0 && static_cast<int64_t>(cfg.gC) == C);
    cfg.gCPad = cfg.contigAllC ? cfg.gC : (((cfg.gC + 31) >> 5) << 5);
    int32_t rowsBlk = (cfg.gCPad > 0) ? (32768 / cfg.gCPad) : 1;
    if (rowsBlk < 1) {
        rowsBlk = 1;
    }
    if (rowsBlk > 4095) {
        rowsBlk = 4095;
    }
    if (static_cast<int64_t>(rowsBlk) > M) {
        rowsBlk = static_cast<int32_t>(M);
    }
    cfg.rowsBlk = rowsBlk;
    cfg.fastRow = (!cfg.contigAllC) && ((C - cfg.gC) * 4LL <= 65535LL * 32LL);
    cfg.strideInB = cfg.fastRow ? static_cast<uint32_t>((C - cfg.gC) * 4LL) : 0u;
    cfg.strideOutB = cfg.fastRow ? static_cast<uint32_t>(C - cfg.gC) : 0u;
    return cfg;
}

static __aicore__ __attribute__((noinline)) void QsRunUniversalChunked(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm,
    int64_t M, int64_t C, int32_t mode, int32_t qmin, int32_t qmax, float pct,
    int64_t cBeg, int64_t cEnd)
{
    __gm__ float* xG = reinterpret_cast<__gm__ float*>(xGm);
    __gm__ float* sG = reinterpret_cast<__gm__ float*>(sGm);
    __gm__ int32_t* zG = reinterpret_cast<__gm__ int32_t*>(zGm);
    __gm__ int8_t* qG = reinterpret_cast<__gm__ int8_t*>(qGm);
    __ubuf__ float* rowBuf = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ int8_t* qBuf = reinterpret_cast<__ubuf__ int8_t*>(131072);
    __ubuf__ float* sU = reinterpret_cast<__ubuf__ float*>(163840);
    __ubuf__ int32_t* zU = reinterpret_cast<__ubuf__ int32_t*>(164352);
    float gS[64];
    int32_t nVal[64];
    int32_t gZ[64];

    for (int64_t gC0 = cBeg; gC0 < cEnd; ) {
        QsChunkCfg cfg = QsMakeChunkCfg(M, C, gC0, cEnd);
        if (mode != 2) {
            QsUniversalMinMaxGroup(xG, rowBuf, sU, zU, cfg, mode, qmin, qmax, gS, gZ, nVal);
        } else {
            QsUniversalPctGroup(xG, rowBuf, sU, zU, cfg, qmax, pct, gS, gZ, nVal);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(sG + gC0, sU, 0, 1, static_cast<uint32_t>(cfg.gC * 4), 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b32(zG + gC0, zU, 0, 1, static_cast<uint32_t>(cfg.gC * 4), 0, 0, 0, 0);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        for (int64_t r0 = 0; r0 < M; r0 += cfg.rowsBlk) {
            int32_t rc = static_cast<int32_t>((M - r0 < cfg.rowsBlk) ? (M - r0) : cfg.rowsBlk);
            QsLoadChunk(rowBuf, xG, cfg, r0, rc);
            for (int32_t rr = 0; rr < rc; ++rr) {
                for (int32_t c = 0; c < cfg.gC; ++c) {
                    int8_t qv = (nVal[c] > 0) ? QsQuantScalar(rowBuf[rr * cfg.gCPad + c], gS[c], gZ[c], qmin, qmax) : 0;
                    qBuf[rr * cfg.gCPad + c] = qv;
                }
            }
            QsStoreQChunk(qG, qBuf, cfg, r0, rc);
        }
        gC0 += cfg.gC;
    }
}

#endif

}

#endif
