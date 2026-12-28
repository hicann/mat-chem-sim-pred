/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "cgtp_mix_phase0_tables.h"

namespace cg_v19 {

#if !defined(__DAV_C220_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

constexpr uint32_t C_WRAW  = 0x00000U;
constexpr uint32_t C_WOFF  = 0x02200U;
constexpr uint32_t C_WUNP  = 0x04200U;
constexpr uint32_t C_WLO   = 0x06200U;
constexpr uint32_t C_WSQ   = 0x08200U;
constexpr uint32_t C_TS_S  = 0x0A200U;
constexpr uint32_t C_TS_V  = 0x0B200U;
constexpr uint32_t C_TS_T  = 0x0C200U;
constexpr uint32_t C_ACC   = 0x0D200U;
constexpr uint32_t C_TMP   = 0x0D600U;
constexpr uint32_t SENT_W_BYTES = 32U * 64U * 4U;

static __attribute__((always_inline)) __aicore__ inline void Phase0TwoSumFold(
    __ubuf__ float* hi, __ubuf__ float* lo, __ubuf__ float* sq,
    __ubuf__ float* rHi, __ubuf__ float* rLo, __ubuf__ float* rSq,
    __ubuf__ float* tsS, __ubuf__ float* tsV, __ubuf__ float* tsT, uint8_t reps) {
    vadd(tsS, hi, rHi, reps, 1, 1, 1, 8, 8, 8);
    vadd(lo,  lo, rLo, reps, 1, 1, 1, 8, 8, 8);
    vadd(sq,  sq, rSq, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(tsV, tsS, hi, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(tsT, tsS, tsV, reps, 1, 1, 1, 8, 8, 8);
    vsub(tsV, rHi, tsV, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(tsT, hi, tsT, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(tsT, tsT, tsV, reps, 1, 1, 1, 8, 8, 8);
    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(hi), reinterpret_cast<__ubuf__ uint32_t*>(tsS), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(lo, lo, tsT, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void Phase0BuildWOff(
    const Params& p) {
    __ubuf__ int32_t* wOffI = UbAt<int32_t>(C_WOFF);
    __ubuf__ int32_t* step0 = UbAt<int32_t>(C_TMP);
    __ubuf__ int32_t* step1 = step0 + 64U;
    for (uint32_t c = 0U; c < 8U; ++c) {
        for (uint32_t k = 0U; k < 8U; ++k) {
            uint32_t lane = c * 8U + k;
            bool active = (c < p.ca && k < p.cb);
            wOffI[lane] = active ? static_cast<int32_t>((c * p.cb + k) * 4U) : static_cast<int32_t>(SENT_W_BYTES);
            step0[lane] = active ? 256 : 0;
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    VecMask64();
    __ubuf__ int32_t* st[2] = { step0, step1 };
    uint32_t sIdx = 0U;
    for (uint32_t b = 1U; b < 32U; b <<= 1) {
        vadd(wOffI + b * 64U, wOffI, st[sIdx], static_cast<uint8_t>(b), 1, 1, 1, 8, 8, 0);
        if ((b << 1) < 32U) vadd(st[sIdx ^ 1U], st[sIdx], st[sIdx], 1, 1, 1, 1, 8, 8, 8);
        sIdx ^= 1U;
        pipe_barrier(PIPE_V);
    }
}

static __attribute__((always_inline)) __aicore__ inline void Phase0ReduceChunk(
    uint32_t clen, uint32_t cs, uint32_t gcnt) {
    __ubuf__ uint32_t* wOffU = UbAt<uint32_t>(C_WOFF);
    __ubuf__ float* wHi = UbAt<float>(C_WUNP), *wLo = UbAt<float>(C_WLO), *wSq = UbAt<float>(C_WSQ);
    __ubuf__ float* tsS = UbAt<float>(C_TS_S), *tsV = UbAt<float>(C_TS_V), *tsT = UbAt<float>(C_TS_T);
    __ubuf__ float* accHi = UbAt<float>(C_ACC), *accLo = accHi + 64U, *accSq = accHi + 128U;

    VecMask64();
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(wHi), wOffU, C_WRAW, 8, static_cast<uint8_t>(clen));
    vector_dup(wLo, 0.0f, static_cast<uint8_t>(clen), 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vmul(wSq, wHi, wHi, static_cast<uint8_t>(clen), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    uint32_t remR = clen;
    while (remR > 1U) {
        uint32_t h = remR >> 1;
        Phase0TwoSumFold(wHi, wLo, wSq, wHi + h * 64U, wLo + h * 64U, wSq + h * 64U,
                         tsS, tsV, tsT, static_cast<uint8_t>(h));
        if (remR & 1U) {
            uint32_t oddOff = (remR - 1U) * 64U;
            Phase0TwoSumFold(wHi, wLo, wSq, wHi + oddOff, wLo + oddOff, wSq + oddOff, tsS, tsV, tsT, 1);
        }
        remR = h;
    }
    if (gcnt <= 32U) return;
    if (cs == 0U) {
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(accHi), reinterpret_cast<__ubuf__ uint32_t*>(wHi), 1, 1, 1, 8, 8);
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(accLo), reinterpret_cast<__ubuf__ uint32_t*>(wLo), 1, 1, 1, 8, 8);
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(accSq), reinterpret_cast<__ubuf__ uint32_t*>(wSq), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        Phase0TwoSumFold(accHi, accLo, accSq, wHi, wLo, wSq, tsS, tsV, tsT, 1);
    }
}

static __attribute__((always_inline)) __aicore__ inline void Phase0FinalizeOneCol(
    const Params& p, __gm__ float* wsGlobW, __gm__ float* wsGlobTh,
    uint32_t numAiv, uint32_t o, uint32_t gcnt, float cWeffSq, float cPathSq) {
    __ubuf__ float* accHi   = UbAt<float>(C_ACC);
    __ubuf__ float* fHi     = (gcnt > 32U) ? accHi : UbAt<float>(C_WUNP);
    __ubuf__ float* fLo     = (gcnt > 32U) ? (accHi + 64U) : UbAt<float>(C_WLO);
    __ubuf__ float* sqFin   = (gcnt > 32U) ? (accHi + 128U) : UbAt<float>(C_WSQ);
    __ubuf__ float* wFinBuf = accHi + 192U;
    __ubuf__ float* tmpSq   = UbAt<float>(C_TMP) + 128U;
    __ubuf__ float* weffUb  = UbAt<float>(C_TMP) + 192U;
    __ubuf__ float* sqResUb = UbAt<float>(C_TMP) + 200U;
    __ubuf__ float* thOut   = UbAt<float>(C_TMP) + 208U;

    vadd(wFinBuf, fHi, fLo, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    vmul(tmpSq, wFinBuf, wFinBuf, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vcadd(weffUb, tmpSq, 1, 1, 1, 8, 0);
    vcadd(sqResUb, sqFin, 1, 1, 1, 8, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreBytesB32(wsGlobW + o * 64U, wFinBuf, 256U);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    float gCntF = static_cast<float>(static_cast<int32_t>(gcnt));
    float weffSq = weffUb[0], sq = sqResUb[0];
    float t1 = cWeffSq * weffSq + cPathSq * gCntF * sq;
    if (gcnt > 1U && weffSq < 0.1f * sq) {
        float cThSq = GUARD_CANCEL_THRESH_SQ * gCntF * sq;
        if (cThSq > t1) t1 = cThSq;
    }
    thOut[0] = t1;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    StoreBytesB32(wsGlobTh + o * 128U, thOut, 4U);
    if (o + numAiv < p.width) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
}

static __attribute__((always_inline)) __aicore__ inline void Phase0ProcessOneCol(
    const Params& p, const __gm__ float* wGm, __gm__ float* wsGlobW, __gm__ float* wsGlobTh,
    uint32_t vid, uint32_t numAiv, uint32_t o, float cWeffSq, float cPathSq) {
    uint32_t K = p.ca * p.cb, kBytes = K * 4U;
    uint32_t g = UbAt<uint32_t>(UB_COL_GROUP)[o];
    uint32_t mo = o - UbAt<uint32_t>(UB_OFFSETS)[g];
    uint32_t gcnt = UbAt<uint32_t>(UB_GCNT)[g];
    const __ubuf__ uint32_t* gp = UbAt<uint32_t>(UB_GPATHS) + UbAt<uint32_t>(UB_META + 128U)[g];
    __ubuf__ float* wRaw = UbAt<float>(C_WRAW);

    for (uint32_t cs = 0U; cs < gcnt; cs += 32U) {
        uint32_t clen = (gcnt - cs > 32U) ? 32U : (gcnt - cs);
        if (cs > 0U || o > vid) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            for (uint32_t pi = 0U; pi < clen; ++pi) {
                LoadBytesB32(wRaw + pi * 64U, wGm + (static_cast<uint64_t>(gp[cs + pi]) * p.wm + mo) * K, kBytes);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        Phase0ReduceChunk(clen, cs, gcnt);
    }
    Phase0FinalizeOneCol(p, wsGlobW, wsGlobTh, numAiv, o, gcnt, cWeffSq, cPathSq);
}

static __attribute__((always_inline)) __aicore__ inline void Phase0WritePadAndOk(
    const Params& p, __gm__ float* wsGlobW, __gm__ float* wsGlobOk, uint32_t ncP16, bool waitMte3) {
    if (p.width < ncP16) {
        uint32_t padRows = ncP16 - p.width;
        if (waitMte3) { set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); }
        __ubuf__ float* zBuf = UbAt<float>(0x00000U);
        VecMask64();
        vector_dup(zBuf, 0.0f, static_cast<uint8_t>(padRows), 1, 1, 8, 0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        StoreBytesB32(wsGlobW + p.width * 64U, zBuf, padRows * 256U);
    }
    __ubuf__ float* metaUb = UbAt<float>(UB_META);
    metaUb[0] = 1.0f;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    StoreBytesB32(wsGlobOk, metaUb, 32U);
}

static __attribute__((always_inline)) __aicore__ inline void Phase0SyncAndPrefetchTile0(
    const Params& p, const __gm__ float* aGm, const __gm__ float* bGm, __gm__ float* wsGlobTh,
    uint32_t sub, uint32_t cRowStart, uint32_t cRows, uint32_t op, uint8_t B) {
    pipe_barrier(PIPE_ALL);
    AscendC::SyncAll<true>();
    pipe_barrier(PIPE_ALL);
    ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x2, 4));

    __ubuf__ float* thIn = UbAt<float>(0x04000U);
    copy_gm_to_ubuf_align_b32(thIn, wsGlobTh, 0, static_cast<uint16_t>(p.width), 4U, 0, 0, 508U, 0U);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    UbAt<float>(UB_AIN0)[128U * p.ca] = 0.0f; UbAt<float>(UB_AIN1)[128U * p.ca] = 0.0f;
    UbAt<float>(UB_BIN0)[128U * p.cb] = 0.0f; UbAt<float>(UB_BIN1)[128U * p.cb] = 0.0f;
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);

    uint32_t numTiles = (cRows + 255U) >> 8, myOff = (sub == 0U) ? 0U : 128U;
    if (numTiles > 0U) {
        uint32_t mr0 = (cRows < 256U) ? cRows : 256U;
        uint32_t nr0 = (mr0 > myOff) ? ((mr0 - myOff < 128U) ? (mr0 - myOff) : 128U) : 0U;
        if (nr0 > 0U) {
            uint32_t rowG0 = cRowStart + myOff;
            LoadBytesB32(UbAt<float>(UB_AIN0), aGm + static_cast<uint64_t>(rowG0) * p.ca, nr0 * p.ca * 4U);
            LoadBytesB32(UbAt<float>(UB_BIN0), bGm + static_cast<uint64_t>(rowG0) * p.cb, nr0 * p.cb * 4U);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        }
    }
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    __ubuf__ float* th1Ub = UbAt<float>(UB_TH1);
    for (uint32_t o = 0U; o < p.width; ++o) th1Ub[o] = thIn[o * 8U];
    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    BuildPhase1ThOnly(p, op, B);
}

static __attribute__((always_inline)) __aicore__ inline void Phase0RunActiveCols(
    const Params& p, const __gm__ float* wGm, __gm__ float* wsGlobW, __gm__ float* wsGlobTh,
    __gm__ float* wsGlobOk, uint32_t vid, uint32_t numAiv, uint32_t op, uint32_t ncP16) {
    uint32_t K = p.ca * p.cb, kBytes = K * 4U;
    __ubuf__ float* wRaw = UbAt<float>(C_WRAW);
    wRaw[32U * 64U] = 0.0f;
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);

    uint32_t g0 = UbAt<uint32_t>(UB_COL_GROUP)[vid];
    uint32_t mo0 = vid - UbAt<uint32_t>(UB_OFFSETS)[g0];
    uint32_t gcnt0 = UbAt<uint32_t>(UB_GCNT)[g0];
    uint32_t clen0 = (gcnt0 > 32U) ? 32U : gcnt0;
    const __ubuf__ uint32_t* gp0 = UbAt<uint32_t>(UB_GPATHS) + UbAt<uint32_t>(UB_META + 128U)[g0];
    for (uint32_t pi = 0U; pi < clen0; ++pi) {
        LoadBytesB32(wRaw + pi * 64U, wGm + (static_cast<uint64_t>(gp0[pi]) * p.wm + mo0) * K, kBytes);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    Phase0BuildWOff(p);
    BuildPhase1IdxOnly(p, op);

    bool needFma = (p.ca >= 5U || p.cb >= 5U);
    bool tightGuard = (static_cast<uint64_t>(p.rows) * static_cast<uint64_t>(p.width) < 32768ULL);
    float cWeffSq = tightGuard ? (1.0e-3f * 1.0e-3f) : (needFma ? FMA_WEFF_THRESH_SQ : NOFMA_WEFF_THRESH_SQ);
    float cPathSq = tightGuard ? (2.6e-4f * 2.6e-4f) : (needFma ? FMA_PATH_THRESH_SQ : NOFMA_PATH_THRESH_SQ);
    for (uint32_t o = vid; o < p.width; o += numAiv) {
        Phase0ProcessOneCol(p, wGm, wsGlobW, wsGlobTh, vid, numAiv, o, cWeffSq, cPathSq);
    }
    if (vid == 0U && numAiv <= p.width) Phase0WritePadAndOk(p, wsGlobW, wsGlobOk, ncP16, true);
}

static __attribute__((always_inline)) __aicore__ inline bool CubeAivPhase0(
    const __gm__ float* aGm, const __gm__ float* bGm, const __gm__ float* wGm,
    GM_ADDR path, __gm__ uint8_t* wsAll, const Params& p,
    uint32_t cid, uint32_t sub, uint32_t numClusters, uint32_t cRowStart, uint32_t cRows) {
    uint32_t numAiv = numClusters * 2U, vid = cid * 2U + sub;
    __gm__ uint8_t* wsP0Base = wsAll + static_cast<uint64_t>(numClusters) * CLUSTER_WS_BYTES +
                               static_cast<uint64_t>(numAiv) * (static_cast<uint64_t>(AIV_META_BYTES) +
                                                                static_cast<uint64_t>(AIV_ROW_BYTES));
    __gm__ float* wsGlobW  = reinterpret_cast<__gm__ float*>(wsP0Base + 0x0000U);
    __gm__ float* wsGlobTh = reinterpret_cast<__gm__ float*>(wsP0Base + 0x2000U);
    __gm__ float* wsGlobOk = reinterpret_cast<__gm__ float*>(wsP0Base + 0x6000U);
    uint32_t op = (p.width <= 8U) ? 8U : ((p.width <= 16U) ? 16U : 32U);
    uint8_t B = static_cast<uint8_t>(op >> 3);

    if (!Phase0ValidatePaths(p, path)) {
        if (vid == 0U) {
            __ubuf__ float* metaUb = UbAt<float>(UB_META);
            metaUb[0] = 0.0f;
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            StoreBytesB32(wsGlobOk, metaUb, 32U);
        }
        pipe_barrier(PIPE_ALL); AscendC::SyncAll<true>(); pipe_barrier(PIPE_ALL);
        ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x2, 4));
        return false;
    }
    uint32_t ncP16 = Align16(p.width);
    if (vid < p.width) {
        Phase0RunActiveCols(p, wGm, wsGlobW, wsGlobTh, wsGlobOk, vid, numAiv, op, ncP16);
    } else {
        if (vid == p.width) Phase0WritePadAndOk(p, wsGlobW, wsGlobOk, ncP16, false);
        BuildPhase1IdxOnly(p, op);
    }
    Phase0SyncAndPrefetchTile0(p, aGm, bGm, wsGlobTh, sub, cRowStart, cRows, op, B);
    return true;
}

#endif  // !__DAV_C220_CUBE__ && !ASCENDC_CPU_DEBUG

}  // namespace cg_v19
