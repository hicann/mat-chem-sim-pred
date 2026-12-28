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

#include "cgtp_mix_phase2_sched.h"

namespace cg_v19 {

#if !defined(__DAV_C220_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

static __attribute__((always_inline)) __aicore__ inline void Phase2ScatterLocalQueue(
    const Params& p, uint32_t vid, uint32_t qCnt,
    __gm__ uint32_t* wsMetaBase, __gm__ uint32_t* wsRowBase) {
    __ubuf__ uint32_t* qPk = UbAt<uint32_t>(UB_Q_PK);
    __ubuf__ uint32_t* locMeta = UbAt<uint32_t>(UB_LOC_META);
    __ubuf__ uint32_t* locRows = UbAt<uint32_t>(SB_SCR);
    VecMask64();
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(locMeta), 0, 1, 1, 1, 8, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2); wait_flag(PIPE_V, PIPE_S, EVENT_ID2);

    if (qCnt > 0U) {
        uint32_t cCnt[32], cOff[32];
        for (uint32_t o = 0U; o < 32U; ++o) cCnt[o] = 0U;
        uint32_t i = 0U;
        for (; i + 4U <= qCnt; i += 4U) {
            ++cCnt[qPk[i] & 31U]; ++cCnt[qPk[i + 1U] & 31U];
            ++cCnt[qPk[i + 2U] & 31U]; ++cCnt[qPk[i + 3U] & 31U];
        }
        for (; i < qCnt; ++i) ++cCnt[qPk[i] & 31U];
        uint32_t run = 0U;
        for (uint32_t o = 0U; o < p.width; ++o) {
            locMeta[o] = cCnt[o]; locMeta[32U + o] = run; cOff[o] = run; run += cCnt[o];
        }
        i = 0U;
        for (; i + 4U <= qCnt; i += 4U) {
            uint32_t p0 = qPk[i], p1 = qPk[i + 1U], p2 = qPk[i + 2U], p3 = qPk[i + 3U];
            locRows[cOff[p0 & 31U]++] = p0 >> 5; locRows[cOff[p1 & 31U]++] = p1 >> 5;
            locRows[cOff[p2 & 31U]++] = p2 >> 5; locRows[cOff[p3 & 31U]++] = p3 >> 5;
        }
        for (; i < qCnt; ++i) { uint32_t pk = qPk[i]; locRows[cOff[pk & 31U]++] = pk >> 5; }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
        StoreBytesB32(wsRowBase + static_cast<uint64_t>(vid) * Q_PK_CAP, locRows, qCnt * 4U);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    StoreBytesB32(wsMetaBase + static_cast<uint64_t>(vid) * 64U, locMeta, AIV_META_BYTES);
    pipe_barrier(PIPE_ALL); AscendC::SyncAll<true>(); pipe_barrier(PIPE_ALL);
}

static __attribute__((always_inline)) __aicore__ inline void Phase2ReduceAllMeta(
    uint32_t numAiv, const __gm__ uint32_t* wsMetaBase) {
    __ubuf__ uint32_t* allMeta = UbAt<uint32_t>(UB_ALL_META);
    __ubuf__ int32_t*  sumBuf  = UbAt<int32_t>(SB_SCR);
    __ubuf__ uint32_t* totBuf  = UbAt<uint32_t>(UB_TOT_BUF);
    LoadBytesB32(allMeta, wsMetaBase, numAiv * AIV_META_BYTES);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    VecMask64();
    __ubuf__ int32_t* allMetaI = reinterpret_cast<__ubuf__ int32_t*>(allMeta);
    uint32_t remV = numAiv, half = remV >> 1;
    vadd(sumBuf, allMetaI, allMetaI + half * 64U, static_cast<uint8_t>(half), 1, 1, 1, 8, 8, 8);
    if (remV & 1U) { pipe_barrier(PIPE_V); vadd(sumBuf, sumBuf, allMetaI + (remV - 1U) * 64U, 1, 1, 1, 1, 8, 8, 8); }
    remV = half;
    pipe_barrier(PIPE_V);
    while (remV > 1U) {
        uint32_t h = remV >> 1;
        vadd(sumBuf, sumBuf, sumBuf + h * 64U, static_cast<uint8_t>(h), 1, 1, 1, 8, 8, 8);
        if (remV & 1U) { pipe_barrier(PIPE_V); vadd(sumBuf, sumBuf, sumBuf + (remV - 1U) * 64U, 1, 1, 1, 1, 8, 8, 8); }
        remV = h;
        pipe_barrier(PIPE_V);
    }
    vcopy(totBuf, reinterpret_cast<__ubuf__ uint32_t*>(sumBuf), 1, 1, 1, 8, 8);
    VecMask64();
    set_flag(PIPE_V, PIPE_S, EVENT_ID2); wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
}

struct Phase2SuperMeta {
    uint32_t batCol[4];
    uint32_t batCnt[4];
    uint32_t batSlStart[4];
    uint32_t batSlCnt[4];
};

static __attribute__((always_inline)) __aicore__ inline void Phase2ResolveBatchRange(
    uint32_t width, uint32_t sOff, uint32_t k, uint32_t myStart, bool directAssign,
    const __ubuf__ uint32_t* totBuf, const __ubuf__ uint32_t* colBaseBat,
    const __ubuf__ uint32_t* myCol, const __ubuf__ uint32_t* myRowSt, const __ubuf__ uint32_t* myRowCn,
    uint32_t prevCol, uint32_t prevEnd, uint32_t& curCol, uint32_t& curV, uint32_t& curCum,
    uint32_t& cCol, uint32_t& wStart, uint32_t& wCnt) {
    if (directAssign) {
        cCol = myCol[sOff + k]; wStart = myRowSt[sOff + k]; wCnt = myRowCn[sOff + k];
        if (k == 0U || cCol != prevCol || wStart < prevEnd) { curV = 0U; curCum = 0U; }
        return;
    }
    uint32_t gBat = myStart + sOff + k;
    while (curCol + 1U < width && gBat >= colBaseBat[curCol + 1U]) { ++curCol; curV = 0U; curCum = 0U; }
    while (curCol < width && totBuf[curCol] == 0U) { ++curCol; curV = 0U; curCum = 0U; }
    cCol = curCol;
    wStart = (gBat - colBaseBat[curCol]) << 6;
    uint32_t tot = totBuf[cCol];
    wCnt = (tot - wStart < 64U) ? (tot - wStart) : 64U;
}

static __attribute__((always_inline)) __aicore__ inline void Phase2PackSuperRows(
    uint32_t nSuper, const Phase2SuperMeta& sm) {
    __ubuf__ uint32_t* myRows  = UbAt<uint32_t>(SB_MY_ROWS);
    __ubuf__ uint32_t* locRows = UbAt<uint32_t>(SB_SCR);
    __ubuf__ uint32_t* sliceN  = UbAt<uint32_t>(SB_SCR + 0x16000U);
    for (uint32_t k = 0U; k < nSuper; ++k) {
        __ubuf__ uint32_t* dstBat = myRows + k * 64U;
        uint32_t got = 0U, sEnd = sm.batSlStart[k] + sm.batSlCnt[k];
        for (uint32_t s = sm.batSlStart[k]; s < sEnd; ++s) {
            uint32_t tn = sliceN[s], j = 0U;
            __ubuf__ uint32_t* sp = locRows + s * 64U;
            for (; j + 4U <= tn; j += 4U) {
                dstBat[got + j]      = sp[j];      dstBat[got + j + 1U] = sp[j + 1U];
                dstBat[got + j + 2U] = sp[j + 2U]; dstBat[got + j + 3U] = sp[j + 3U];
            }
            for (; j < tn; ++j) dstBat[got + j] = sp[j];
            got += tn;
        }
    }
}

static __attribute__((always_inline)) __aicore__ inline void Phase2RunSuperBatch(
    const Params& p, const __gm__ float* aGm, const __gm__ float* bGm, const __gm__ float* wGm,
    __gm__ float* outGm, uint32_t nSuper, bool needFma, const Phase2SuperMeta& sm,
    bool pendingFix[2], uint32_t& globalFixIdx, uint32_t& lastLoadedCol, bool& wLoaded) {
    __ubuf__ uint32_t* myRows = UbAt<uint32_t>(SB_MY_ROWS);
    __ubuf__ float* aBuf[2] = { UbAt<float>(SB_AIN0), UbAt<float>(SB_AIN1) };
    __ubuf__ float* bBuf[2] = { UbAt<float>(SB_BIN0), UbAt<float>(SB_BIN1) };
    PrefetchABBatch(p, aGm, bGm, aBuf[0], bBuf[0], myRows, sm.batCnt[0], 0U);
    for (uint32_t k = 0U; k < nSuper; ++k) {
        uint32_t slot = k & 1U, nextSlot = (k + 1U) & 1U, o = sm.batCol[k];
        bool sameCol = (o == lastLoadedCol) && wLoaded;
        bool relSlot = (k + 2U < nSuper), doNextPref = (k + 1U < nSuper), waitNextRel = (k >= 1U);
        uint32_t flags = (needFma ? 1U : 0U) | (relSlot ? 2U : 0U) | (doNextPref ? 4U : 0U) |
                         (waitNextRel ? 8U : 0U) | (sameCol ? 16U : 0U) | 32U;
        BatchArgs p2Ba;
        p2Ba.aGm = aGm; p2Ba.bGm = bGm; p2Ba.wGm = wGm; p2Ba.outGm = outGm;
        p2Ba.aInBuf = aBuf[slot]; p2Ba.bInBuf = bBuf[slot]; p2Ba.rowBatch = myRows + k * 64U;
        p2Ba.nextABuf = doNextPref ? aBuf[nextSlot] : nullptr;
        p2Ba.nextBBuf = doNextPref ? bBuf[nextSlot] : nullptr;
        p2Ba.nextRowBatch = doNextPref ? (myRows + (k + 1U) * 64U) : nullptr;
        p2Ba.o = o; p2Ba.cnt = sm.batCnt[k]; p2Ba.abSlot = slot;
        p2Ba.nextCnt = doNextPref ? sm.batCnt[k + 1U] : 0U; p2Ba.nextAbSlot = nextSlot;
        p2Ba.wFlatAddr = SB_WFLAT_PH2; p2Ba.maxChunk = 27U; p2Ba.fixSlot = globalFixIdx & 1U;
        p2Ba.flags = flags;
        ComputeColBatchV6(p, p2Ba, wLoaded, pendingFix);
        lastLoadedCol = o;
        ++globalFixIdx;
    }
}

static __attribute__((always_inline)) __aicore__ inline void Phase2GatherSuperMeta(
    const Params& p, uint32_t numAiv, uint32_t sOff, uint32_t nSuper, uint32_t myStart, bool directAssign,
    const __gm__ uint32_t* wsMetaBase, const __gm__ uint32_t* wsRowBase, Phase2SuperMeta& sm) {
    __ubuf__ uint32_t* allMeta = UbAt<uint32_t>(UB_ALL_META);
    __ubuf__ uint32_t* totBuf  = UbAt<uint32_t>(UB_TOT_BUF);
    __ubuf__ uint32_t* colBaseBat = UbAt<uint32_t>(UB_CUR_OFF);
    __ubuf__ uint32_t* myCol = colBaseBat + 32U, *myRowSt = colBaseBat + 40U, *myRowCn = colBaseBat + 48U;
    if (sOff > 0U) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        LoadBytesB32(allMeta, wsMetaBase, numAiv * AIV_META_BYTES);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
    }
    uint32_t totalSlices = 0U, curCol = 0U, curV = 0U, curCum = 0U, prevEnd = 0U;
    for (uint32_t k = 0U; k < nSuper; ++k) {
        uint32_t cCol = 0U, wStart = 0U, wCnt = 0U;
        uint32_t prevCol = (k > 0U) ? sm.batCol[k - 1U] : 0U;
        Phase2ResolveBatchRange(p.width, sOff, k, myStart, directAssign, totBuf, colBaseBat,
                                myCol, myRowSt, myRowCn, prevCol, prevEnd, curCol, curV, curCum, cCol, wStart, wCnt);
        sm.batCol[k] = cCol; prevEnd = wStart + wCnt;
        IssueGatherRange(wStart, wCnt, cCol, numAiv, allMeta, wsRowBase, UbAt<uint32_t>(SB_SCR),
                         UbAt<uint32_t>(SB_SCR + 0x16000U), totalSlices, curV, curCum,
                         sm.batSlStart[k], sm.batSlCnt[k], sm.batCnt[k]);
    }
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
    if (sOff == 0U) {
        BuildWOff0Fast(UbAt<uint32_t>(SB_WOFF0_PH2), 27U, 9U, p.ca, p.cb, 27U * 64U * 4U);
        set_flag(PIPE_S, PIPE_V, EVENT_ID3); wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    }
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
}

static __attribute__((always_inline)) __aicore__ inline void CubeAivPhase2(
    const __gm__ float* aGm, const __gm__ float* bGm, const __gm__ float* wGm,
    __gm__ float* outGm, __gm__ uint8_t* wsAll, const Params& p,
    uint32_t cid, uint32_t sub, uint32_t numClusters, uint32_t qCnt) {
    uint32_t numAiv = numClusters * 2U, vid = cid * 2U + sub;
    bool needFma = (p.ca >= 5U || p.cb >= 5U);
    __gm__ uint8_t*  wsGlobBase = wsAll + static_cast<uint64_t>(numClusters) * CLUSTER_WS_BYTES;
    __gm__ uint32_t* wsMetaBase = reinterpret_cast<__gm__ uint32_t*>(wsGlobBase);
    __gm__ uint32_t* wsRowBase  = reinterpret_cast<__gm__ uint32_t*>(wsGlobBase + static_cast<uint64_t>(numAiv) * AIV_META_BYTES);

    Phase2ScatterLocalQueue(p, vid, qCnt, wsMetaBase, wsRowBase);
    Phase2ReduceAllMeta(numAiv, wsMetaBase);

    __ubuf__ uint32_t* colBaseBat = UbAt<uint32_t>(UB_CUR_OFF);
    uint32_t totBat = 0U, myStart = 0U, myCnt = 0U;
    bool directAssign = false;
    SchedulePhase2(p.width, numAiv, vid, (needFma && p.ca == 7U && p.cb == 7U),
                   UbAt<uint32_t>(UB_TOT_BUF), colBaseBat,
                   colBaseBat + 32U, colBaseBat + 40U, colBaseBat + 48U,
                   totBat, myStart, myCnt, directAssign);
    if (totBat == 0U || myCnt == 0U) { pipe_barrier(PIPE_ALL); return; }

    bool pendingFix[2] = {false, false};
    uint32_t globalFixIdx = 0U, lastLoadedCol = 0xFFFFFFFFU;
    bool wLoaded = false;
    for (uint32_t sOff = 0U; sOff < myCnt; sOff += 4U) {
        uint32_t nSuper = (myCnt - sOff > 4U) ? 4U : (myCnt - sOff);
        Phase2SuperMeta sm;
        Phase2GatherSuperMeta(p, numAiv, sOff, nSuper, myStart, directAssign, wsMetaBase, wsRowBase, sm);
        Phase2PackSuperRows(nSuper, sm);
        Phase2RunSuperBatch(p, aGm, bGm, wGm, outGm, nSuper, needFma, sm,
                            pendingFix, globalFixIdx, lastLoadedCol, wLoaded);
    }
    if (pendingFix[0]) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6); pendingFix[0] = false; }
    if (pendingFix[1]) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7); pendingFix[1] = false; }
    pipe_barrier(PIPE_ALL);
}

static __attribute__((always_inline)) __aicore__ inline void RunCubeMixAiv(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out, GM_ADDR wsBase, const Params& p) {
    if (p.rows == 0U || p.paths == 0U) return;
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    uint32_t sub = static_cast<uint32_t>(get_subblockid());
    uint32_t numClusters = static_cast<uint32_t>(get_block_num());
    uint32_t baseRows = p.rows / numClusters, rem = p.rows % numClusters;
    uint32_t cRowStart = cid * baseRows + (cid < rem ? cid : rem);
    uint32_t cRows = baseRows + (cid < rem ? 1U : 0U);
    if (cRows == 0U) return;

    const __gm__ float* aGm   = reinterpret_cast<const __gm__ float*>(a);
    const __gm__ float* bGm   = reinterpret_cast<const __gm__ float*>(b);
    const __gm__ float* wGm   = reinterpret_cast<const __gm__ float*>(w);
    __gm__ float*       outGm = reinterpret_cast<__gm__ float*>(out);
    __gm__ uint8_t*     wsAll = reinterpret_cast<__gm__ uint8_t*>(wsBase);

    if (!CubeAivPhase0(aGm, bGm, wGm, path, wsAll, p, cid, sub, numClusters, cRowStart, cRows)) return;
    uint32_t qCnt = CubeAivPhase1(aGm, bGm, wGm, outGm, wsAll, p, cid, sub, cRowStart, cRows);
    CubeAivPhase2(aGm, bGm, wGm, outGm, wsAll, p, cid, sub, numClusters, qCnt);
}

#endif  // !__DAV_C220_CUBE__ && !ASCENDC_CPU_DEBUG

}  // namespace cg_v19
