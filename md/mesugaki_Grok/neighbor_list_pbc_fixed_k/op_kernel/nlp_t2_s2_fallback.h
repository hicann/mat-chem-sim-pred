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

namespace neighbor_v5 {

__aicore__ inline void LoadSoaSliceToCand(
    const T2WsLayout& ws, int32_t gStart, int32_t cnt, int32_t chunkFill)
{
    using namespace s2_ub;
    int64_t gOff = static_cast<int64_t>(gStart) * 4LL;
    uint32_t bytes = static_cast<uint32_t>(cnt) * 4u;
    if ((chunkFill & 7) == 0) {
        uint32_t uOff = static_cast<uint32_t>(chunkFill) * 4u;
        CopyGmToUbBytes(ws.compactBase, ws.offSortedX + gOff, CX + uOff, bytes);
        CopyGmToUbBytes(ws.compactBase, ws.offSortedY + gOff, CY + uOff, bytes);
        CopyGmToUbBytes(ws.compactBase, ws.offSortedZ + gOff, CZ + uOff, bytes);
        CopyGmToUbBytes(ws.compactBase, ws.offSortedId + gOff, CID + uOff, bytes);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        return;
    }
    CopyGmToUbBytes(ws.compactBase, ws.offSortedX + gOff, FB_T0, bytes);
    CopyGmToUbBytes(ws.compactBase, ws.offSortedY + gOff, FB_T1, bytes);
    CopyGmToUbBytes(ws.compactBase, ws.offSortedZ + gOff, FB_T2, bytes);
    CopyGmToUbBytes(ws.compactBase, ws.offSortedId + gOff, FB_T3, bytes);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
    const __ubuf__ float* sx = UbF32(FB_T0);
    const __ubuf__ float* sy = UbF32(FB_T1);
    const __ubuf__ float* sz = UbF32(FB_T2);
    const __ubuf__ int32_t* si = UbI32(FB_T3);
    __ubuf__ float* dx = UbF32(CX) + chunkFill;
    __ubuf__ float* dy = UbF32(CY) + chunkFill;
    __ubuf__ float* dz = UbF32(CZ) + chunkFill;
    __ubuf__ int32_t* di = UbI32(CID) + chunkFill;
    for (int32_t k = 0; k < cnt; ++k) { dx[k] = sx[k]; dy[k] = sy[k]; dz[k] = sz[k]; di[k] = si[k]; }
}

static __aicore__ __attribute__((always_inline)) inline void Stage2ReadCellMetaGm(
    const T2WsLayout& ws, int32_t tx, int32_t ty, int32_t tz, int32_t n1, int32_t cellStride,
    int32_t& cStartN, int32_t& cCntN)
{
    using namespace s2_ub;
    int64_t tcMeta = static_cast<int64_t>(tx * n1 + ty) * cellStride + tz;
    CopyGmToUbBytes(ws.compactBase, ws.offCellStart + tcMeta * 4LL, META_CNT, 4u);
    CopyGmToUbBytes(ws.compactBase, ws.offCellCnt + tcMeta * 4LL, META_OFF, 4u);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
    cStartN = UbI32(META_CNT)[0];
    cCntN = UbI32(META_OFF)[0];
}

static __aicore__ __attribute__((always_inline)) inline void Stage2RunCandChunk(
    FastBox& fb, GM_ADDR posGm, int64_t posBatchByte,
    int32_t origId, float xi, float yi, float zi, int32_t K, bool preShifted,
    int32_t& chunkFill, int32_t& runTake)
{
    using namespace s2_ub;
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Stage2ProcessGeneralChunk(fb, posGm, posBatchByte, origId, xi, yi, zi,
                              0.0f, 0.0f, 0.0f, chunkFill, preShifted, K, false,
                              UbF32(FB_RUN_D), UbI32(FB_RUN_I), runTake);
    chunkFill = 0;
}

static __aicore__ __attribute__((always_inline)) inline void Stage2GenCellLoadQueries(
    const T2WsLayout& ws, int32_t qStart, int32_t qOff, int32_t qStrip,
    bool pencilCached, int32_t selfP, const int32_t pBaseUb[9], int32_t selfP0Gm,
    float qShiftX, float qShiftY,
    float qxArr[64], float qyArr[64], float qzArr[64], int32_t qidArr[64])
{
    using namespace s2_ub;
    if (pencilCached) {
        int32_t qRel = pBaseUb[selfP] + (qStart + qOff - selfP0Gm);
        const __ubuf__ float* px = UbF32(P_X) + qRel;
        const __ubuf__ float* py = UbF32(P_Y) + qRel;
        const __ubuf__ float* pz = UbF32(P_Z) + qRel;
        const __ubuf__ int32_t* pi = UbI32(P_ID) + qRel;
        for (int32_t k = 0; k < qStrip; ++k) {
            qxArr[k] = px[k] + qShiftX; qyArr[k] = py[k] + qShiftY;
            qzArr[k] = pz[k]; qidArr[k] = pi[k];
        }
        return;
    }
    int64_t gOff = static_cast<int64_t>(qStart + qOff) * 4LL;
    uint32_t bytes = static_cast<uint32_t>(qStrip) * 4u;
    CopyGmToUbBytes(ws.compactBase, ws.offSortedX + gOff, FB_T0, bytes);
    CopyGmToUbBytes(ws.compactBase, ws.offSortedY + gOff, FB_T1, bytes);
    CopyGmToUbBytes(ws.compactBase, ws.offSortedZ + gOff, FB_T2, bytes);
    CopyGmToUbBytes(ws.compactBase, ws.offSortedId + gOff, FB_T3, bytes);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    for (int32_t k = 0; k < qStrip; ++k) {
        qxArr[k] = UbF32(FB_T0)[k]; qyArr[k] = UbF32(FB_T1)[k];
        qzArr[k] = UbF32(FB_T2)[k]; qidArr[k] = UbI32(FB_T3)[k];
    }
}

static __aicore__ __attribute__((always_inline)) inline void Stage2GenCellAppendCell(
    FastBox& fb, const T2WsLayout& ws, GM_ADDR posGm, int64_t posBatchByte,
    int32_t origId, float xi, float yi, float zi, int32_t K,
    int32_t cStartN, int32_t cCntN, bool useCachedUb, int32_t qIdx, const int32_t pBaseUb[9],
    int32_t& chunkFill, int32_t& runTake)
{
    using namespace s2_ub;
    int32_t cDone = 0;
    while (cDone < cCntN) {
        int32_t takeC = cCntN - cDone;
        if (takeC > 512 - chunkFill) takeC = 512 - chunkFill;
        if (useCachedUb) {
            int32_t p0Gm = UbI32(P_START + static_cast<uint32_t>(qIdx) * 1024u)[0];
            int32_t rel = pBaseUb[qIdx] + (cStartN + cDone - p0Gm);
            const __ubuf__ float* sxp = UbF32(P_X) + rel;
            const __ubuf__ float* syp = UbF32(P_Y) + rel;
            const __ubuf__ float* szp = UbF32(P_Z) + rel;
            const __ubuf__ int32_t* sip = UbI32(P_ID) + rel;
            __ubuf__ float* dx = UbF32(CX) + chunkFill;
            __ubuf__ float* dy = UbF32(CY) + chunkFill;
            __ubuf__ float* dz = UbF32(CZ) + chunkFill;
            __ubuf__ int32_t* di = UbI32(CID) + chunkFill;
            for (int32_t w = 0; w < takeC; ++w) { dx[w] = sxp[w]; dy[w] = syp[w]; dz[w] = szp[w]; di[w] = sip[w]; }
        } else {
            LoadSoaSliceToCand(ws, cStartN + cDone, takeC, chunkFill);
        }
        chunkFill += takeC;
        cDone += takeC;
        if (chunkFill == 512) {
            Stage2RunCandChunk(fb, posGm, posBatchByte, origId, xi, yi, zi, K, false, chunkFill, runTake);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void Stage2GenCellScanPencilZ(
    FastBox& fb, const T2WsLayout& ws, GM_ADDR posGm, int64_t posBatchByte,
    const int32_t ns[3], int32_t cellStride, int32_t tx, int32_t ty, int32_t cz,
    int32_t origId, float xi, float yi, float zi, int32_t K,
    bool pencilCached, bool fastShiftEligible, int32_t qIdx, const int32_t pBaseUb[9],
    int32_t& chunkFill, int32_t& runTake)
{
    using namespace s2_ub;
    int32_t n2 = ns[2];
    int32_t dzLim = n2 < 3 ? n2 : 3;
    for (int32_t oz = 0; oz < dzLim; ++oz) {
        int32_t tz = cz + ((dzLim == 3) ? (oz - 1) : oz);
        if (tz < 0) tz += n2; else if (tz >= n2) tz -= n2;
        int32_t cStartN = 0, cCntN = 0;
        if (pencilCached) {
            cStartN = UbI32(P_START + static_cast<uint32_t>(qIdx) * 1024u)[tz];
            cCntN = UbI32(P_CNT + static_cast<uint32_t>(qIdx) * 1024u)[tz];
        } else {
            Stage2ReadCellMetaGm(ws, tx, ty, tz, ns[1], cellStride, cStartN, cCntN);
        }
        Stage2GenCellAppendCell(fb, ws, posGm, posBatchByte, origId, xi, yi, zi, K,
                                cStartN, cCntN, pencilCached && !fastShiftEligible,
                                qIdx, pBaseUb, chunkFill, runTake);
    }
}

static __aicore__ __attribute__((always_inline)) inline void Stage2GenCellRunAtom(
    FastBox& fb, const T2WsLayout& ws,
    GM_ADDR posGm, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int64_t posBatchByte, int64_t idxBatchByte, int64_t distBatchByte, int64_t numBatchByte,
    const int32_t ns[3], int32_t cellStride, int32_t cx, int32_t cy, int32_t cz,
    int32_t origId, float xi, float yi, float zi, int32_t K,
    bool pencilCached, bool fastShiftEligible, const int32_t pBaseUb[9])
{
    using namespace s2_ub;
    int32_t n0 = ns[0], n1 = ns[1];
    int32_t dxLim = n0 < 3 ? n0 : 3;
    int32_t dyLim = n1 < 3 ? n1 : 3;
    int32_t runTake = 0, chunkFill = 0;
    for (int32_t ox = 0; ox < dxLim; ++ox) {
        int32_t tx = cx + ((dxLim == 3) ? (ox - 1) : ox);
        if (tx < 0) tx += n0; else if (tx >= n0) tx -= n0;
        for (int32_t oy = 0; oy < dyLim; ++oy) {
            int32_t ty = cy + ((dyLim == 3) ? (oy - 1) : oy);
            if (ty < 0) ty += n1; else if (ty >= n1) ty -= n1;
            Stage2GenCellScanPencilZ(fb, ws, posGm, posBatchByte, ns, cellStride, tx, ty, cz,
                                     origId, xi, yi, zi, K, pencilCached, fastShiftEligible,
                                     ox * dyLim + oy, pBaseUb, chunkFill, runTake);
        }
    }
    if (chunkFill > 0) {
        Stage2RunCandChunk(fb, posGm, posBatchByte, origId, xi, yi, zi, K, false, chunkFill, runTake);
    }
    float pinf = PosInfF();
    __ubuf__ float* rd = UbF32(FB_RUN_D);
    __ubuf__ int32_t* ri = UbI32(FB_RUN_I);
    for (int32_t k = runTake; k < K; ++k) { ri[k] = -1; rd[k] = pinf; }
    UbI32(NUM_TMP)[0] = runTake;
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    CopyUbToGmBytes(idxGm, idxBatchByte + static_cast<int64_t>(origId) * K * 4LL, FB_RUN_I, static_cast<uint32_t>(K) * 4u);
    CopyUbToGmBytes(distGm, distBatchByte + static_cast<int64_t>(origId) * K * 4LL, FB_RUN_D, static_cast<uint32_t>(K) * 4u);
    CopyUbToGmBytes(numGm, numBatchByte + static_cast<int64_t>(origId) * 4LL, NUM_TMP, 4u);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

__attribute__((noinline)) __aicore__ inline void Stage2GeneralCellFallback(
    FastBox& fb, const T2WsLayout& ws,
    GM_ADDR posGm, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int64_t posBatchByte, int64_t idxBatchByte, int64_t distBatchByte, int64_t numBatchByte,
    const int32_t ns[3], int32_t cellStride, int32_t cx, int32_t cy, int32_t cz,
    int32_t qStart, int32_t qCnt, int32_t K,
    bool pencilCached, bool fastShiftEligible, int32_t selfP, const int32_t pBaseUb[9],
    float qShiftX, float qShiftY)
{
    using namespace s2_ub;
    int32_t selfP0Gm = pencilCached ? UbI32(P_START + static_cast<uint32_t>(selfP) * 1024u)[0] : 0;
    for (int32_t qOff = 0; qOff < qCnt; qOff += 64) {
        int32_t qStrip = qCnt - qOff;
        if (qStrip > 64) qStrip = 64;
        float qxArr[64], qyArr[64], qzArr[64];
        int32_t qidArr[64];
        Stage2GenCellLoadQueries(ws, qStart, qOff, qStrip, pencilCached, selfP, pBaseUb, selfP0Gm,
                                 qShiftX, qShiftY, qxArr, qyArr, qzArr, qidArr);
        for (int32_t qi = 0; qi < qStrip; ++qi) {
            Stage2GenCellRunAtom(fb, ws, posGm, idxGm, distGm, numGm,
                                 posBatchByte, idxBatchByte, distBatchByte, numBatchByte,
                                 ns, cellStride, cx, cy, cz, qidArr[qi],
                                 qxArr[qi], qyArr[qi], qzArr[qi], K,
                                 pencilCached, fastShiftEligible, pBaseUb);
        }
    }
    set_mask_norm();
    ResetMaskAll();
}

static __aicore__ __attribute__((always_inline)) inline void Stage2AtomLocateCell(
    const FastBox& fb, const int32_t ns[3], float xi, float yi, float zi,
    int32_t& cx, int32_t& cy, int32_t& cz)
{
    int32_t cxyz[3];
    for (int32_t ax = 0; ax < 3; ++ax) {
        float fVal = fb.isOrtho
            ? ((ax == 0 ? xi : (ax == 1 ? yi : zi)) * fb.inv[ax * 4])
            : (xi * fb.inv[ax] + yi * fb.inv[ax + 3] + zi * fb.inv[ax + 6]);
        float v = fVal * static_cast<float>(ns[ax]);
        int32_t cc = static_cast<int32_t>(v);
        if (static_cast<float>(cc) > v) --cc;
        cc %= ns[ax];
        if (cc < 0) cc += ns[ax];
        cxyz[ax] = cc;
    }
    cx = cxyz[0]; cy = cxyz[1]; cz = cxyz[2];
}

static __aicore__ __attribute__((always_inline)) inline void Stage2AtomScanPencilZ(
    FastBox& fb, const T2WsLayout& ws, GM_ADDR posGm, int64_t posBatchByte,
    const int32_t ns[3], int32_t cellStride, int32_t tx, int32_t ty, int32_t cz,
    int32_t origId, float xi, float yi, float zi, int32_t K, bool interiorCell,
    int32_t& chunkFill, int32_t& runTake)
{
    int32_t n2 = ns[2];
    int32_t dzLim = n2 < 3 ? n2 : 3;
    for (int32_t oz = 0; oz < dzLim; ++oz) {
        int32_t tz = cz + ((dzLim == 3) ? (oz - 1) : oz);
        if (tz < 0) tz += n2; else if (tz >= n2) tz -= n2;
        int32_t cStartN = 0, cCntN = 0;
        Stage2ReadCellMetaGm(ws, tx, ty, tz, ns[1], cellStride, cStartN, cCntN);
        int32_t cDone = 0;
        while (cDone < cCntN) {
            int32_t takeC = cCntN - cDone;
            if (takeC > 512 - chunkFill) takeC = 512 - chunkFill;
            LoadSoaSliceToCand(ws, cStartN + cDone, takeC, chunkFill);
            chunkFill += takeC;
            cDone += takeC;
            if (chunkFill == 512) {
                Stage2RunCandChunk(fb, posGm, posBatchByte, origId, xi, yi, zi, K, interiorCell, chunkFill, runTake);
            }
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline int32_t Stage2AtomEvalQuery(
    FastBox& fb, const T2WsLayout& ws, GM_ADDR posGm, int64_t posBatchByte,
    const int32_t ns[3], int32_t cellStride, int32_t origId,
    float xi, float yi, float zi, int32_t K, bool fastShiftEligible)
{
    int32_t n0 = ns[0], n1 = ns[1], n2 = ns[2];
    int32_t dxLim = n0 < 3 ? n0 : 3;
    int32_t dyLim = n1 < 3 ? n1 : 3;
    int32_t cx = 0, cy = 0, cz = 0;
    Stage2AtomLocateCell(fb, ns, xi, yi, zi, cx, cy, cz);
    bool interiorCell = fastShiftEligible &&
        (cx >= 1 && cx <= n0 - 2) && (cy >= 1 && cy <= n1 - 2) && (cz >= 1 && cz <= n2 - 2);
    int32_t runTake = 0, chunkFill = 0;
    for (int32_t ox = 0; ox < dxLim; ++ox) {
        int32_t tx = cx + ((dxLim == 3) ? (ox - 1) : ox);
        if (tx < 0) tx += n0; else if (tx >= n0) tx -= n0;
        for (int32_t oy = 0; oy < dyLim; ++oy) {
            int32_t ty = cy + ((dyLim == 3) ? (oy - 1) : oy);
            if (ty < 0) ty += n1; else if (ty >= n1) ty -= n1;
            Stage2AtomScanPencilZ(fb, ws, posGm, posBatchByte, ns, cellStride, tx, ty, cz,
                                  origId, xi, yi, zi, K, interiorCell, chunkFill, runTake);
        }
    }
    if (chunkFill > 0) {
        Stage2RunCandChunk(fb, posGm, posBatchByte, origId, xi, yi, zi, K, interiorCell, chunkFill, runTake);
    }
    return runTake;
}

static __aicore__ __attribute__((always_inline)) inline void Stage2AtomFlushOut(
    GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int64_t idxBatchByte, int64_t distBatchByte, int64_t numBatchByte,
    int32_t K, int32_t nextBaseA, int32_t& outBaseA, int32_t& outCntA)
{
    using namespace s2_ub;
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    CopyUbToGmBytes(idxGm, idxBatchByte + static_cast<int64_t>(outBaseA) * K * 4LL,
                    AO_OUT_IDX, static_cast<uint32_t>(outCntA * K) * 4u);
    CopyUbToGmBytes(distGm, distBatchByte + static_cast<int64_t>(outBaseA) * K * 4LL,
                    AO_OUT_DIST, static_cast<uint32_t>(outCntA * K) * 4u);
    CopyUbToGmBytes(numGm, numBatchByte + static_cast<int64_t>(outBaseA) * 4LL,
                    AO_OUT_NUM, static_cast<uint32_t>(outCntA) * 4u);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    outBaseA = nextBaseA;
    outCntA = 0;
}

__attribute__((noinline)) __aicore__ inline void Stage2AtomOrderFallback(
    FastBox& fb, const T2WsLayout& ws,
    GM_ADDR posGm, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int64_t posBatchByte, int64_t idxBatchByte, int64_t distBatchByte, int64_t numBatchByte,
    const int32_t ns[3], int32_t cellStride, int32_t a0, int32_t a1, int32_t K, bool fastShiftEligible)
{
    using namespace s2_ub;
    int32_t myAtoms = a1 - a0;
    if (myAtoms <= 0) return;
    int32_t maxBufA = 7168 / K;
    if (maxBufA > 1024) maxBufA = 1024;
    if (maxBufA < 1) maxBufA = 1;
    int32_t outBaseA = a0, outCntA = 0;
    float pinf = PosInfF();
    for (int32_t qOff = 0; qOff < myAtoms; qOff += 256) {
        int32_t qStrip = myAtoms - qOff;
        if (qStrip > 256) qStrip = 256;
        CopyGmToUbBytes(posGm, posBatchByte + static_cast<int64_t>(a0 + qOff) * 12LL,
                        AO_Q_POS, static_cast<uint32_t>(qStrip) * 12u);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for (int32_t qiLocal = 0; qiLocal < qStrip; ++qiLocal) {
            int32_t origId = a0 + qOff + qiLocal;
            const __ubuf__ float* qf = UbF32(AO_Q_POS) + qiLocal * 3;
            int32_t runTake = Stage2AtomEvalQuery(fb, ws, posGm, posBatchByte, ns, cellStride,
                                                  origId, qf[0], qf[1], qf[2], K, fastShiftEligible);
            __ubuf__ int32_t* dstI = UbI32(AO_OUT_IDX) + outCntA * K;
            __ubuf__ float* dstD = UbF32(AO_OUT_DIST) + outCntA * K;
            for (int32_t k = 0; k < runTake; ++k) { dstI[k] = UbI32(FB_RUN_I)[k]; dstD[k] = UbF32(FB_RUN_D)[k]; }
            for (int32_t k = runTake; k < K; ++k) { dstI[k] = -1; dstD[k] = pinf; }
            UbI32(AO_OUT_NUM)[outCntA] = runTake;
            ++outCntA;
            if (outCntA == maxBufA || origId + 1 == a1) {
                Stage2AtomFlushOut(idxGm, distGm, numGm, idxBatchByte, distBatchByte, numBatchByte,
                                   K, origId + 1, outBaseA, outCntA);
            }
        }
    }
    set_mask_norm();
    ResetMaskAll();
}

}  // namespace neighbor_v5
