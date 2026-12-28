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

static __aicore__ __attribute__((always_inline)) inline void Stage2FlushPendMte3ColdRt(
    const S2LoopArgs& la, S2LoopRt& rt)
{
    if (!rt.pendMte3) return;
    S2Mte3SlowArgs ma = {
        la.idxGm, la.distGm, la.numGm, la.idxBatchByte, la.distBatchByte, la.numBatchByte,
        rt.ringI[rt.pendSlot], rt.ringD[rt.pendSlot], rt.numRing[rt.pendSlot],
        rt.rowBytes, rt.rowBlk, rt.fastOutAlign ? 1 : 0, rt.pendQb, la.K
    };
    Stage2FlushPendMte3Cold(ma, rt.pendQiP, rt.pendSlot, rt.ringBusy);
    rt.pendMte3 = false;
}

static __aicore__ __attribute__((always_inline)) inline bool Stage2HandleAnyFixOrOvf(
    FastBox& fb, const S2PencilCtx& pc, const S2LoopArgs& la, S2LoopRt& rt,
    int32_t qb, int32_t cPad, int32_t ubPosExact, float qShiftZ,
    const __ubuf__ float* qxP, const __ubuf__ float* qyP, const __ubuf__ float* qzP,
    const __ubuf__ int32_t* qiP, S2SlabPrep& pref)
{
    using namespace s2_ub;
    if (rt.vecPackK) WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    const __ubuf__ uint64_t* pOvf64 = UbU64(CMP2);
    uint64_t ovfOr64 = 0ULL;
    int32_t qPairs = (qb + 1) >> 1;
#pragma clang loop unroll(disable)
    for (int32_t qpi = 0; qpi < qPairs; ++qpi) {
        uint64_t o64 = pOvf64[qpi];
        ovfOr64 |= (qpi * 2 + 1 < qb) ? o64 : static_cast<uint32_t>(o64);
    }
    if (ovfOr64 != 0ULL) {
        S2ColdFallbackArgs ca;
        ca.posGm = la.posGm; ca.idxGm = la.idxGm; ca.distGm = la.distGm; ca.numGm = la.numGm;
        ca.posBatchByte = la.posBatchByte; ca.idxBatchByte = la.idxBatchByte;
        ca.distBatchByte = la.distBatchByte; ca.numBatchByte = la.numBatchByte;
        ca.rowBytes = rt.rowBytes; ca.qb = qb; ca.cPad = cPad; ca.K = la.K;
        ca.epsCut = rt.epsCut; ca.epsTie = rt.epsTie;
        ca.pQX = qxP; ca.pQY = qyP; ca.pQZ = qzP; ca.pQI = qiP;
        Stage2HandleBigSlabCold(fb, pc, ca, rt.ringBusy);
        pref.valid = false;
        return true;
    }
    S2FixupParams fp;
    fp.qb = qb; fp.K = la.K; fp.vecPackK = rt.vecPackK ? 1 : 0;
    fp.ubPosExact = ubPosExact;
    fp.ringI = rt.ringI[rt.ringSlot]; fp.ringD = rt.ringD[rt.ringSlot]; fp.ringN = rt.numRing[rt.ringSlot];
    fp.qShiftX = pc.qShiftX; fp.qShiftY = pc.qShiftY; fp.qShiftZ = qShiftZ;
    fp.pQX = qxP; fp.pQY = qyP; fp.pQZ = qzP;
    Stage2FastBatchFixup(fb, la.posGm, la.posBatchByte, fp);
    if (!rt.vecPackK) Stage2SlowKPack(rt.ringI[rt.ringSlot], rt.ringD[rt.ringSlot], rt.numRing[rt.ringSlot], qb, la.K, 0);
    return false;
}

static __aicore__ __attribute__((always_inline)) inline void Stage2GatherCandSlab(
    const FastBox& fb, const S2PencilCtx& pc, const S2LoopRt& rt,
    int32_t cz, int32_t slabEnd, int32_t czHi, bool zWrap, const S2ZWrapOut& zw,
    uint32_t curGmUb, uint8_t cReps, int32_t nextGmSlot, float& qShiftZ, bool& prefArmed)
{
    using namespace s2_ub;
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    set_mask_norm();
    ResetMaskAll();
    vector_dup(UbF32(CX), 1e18f, cReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(pc.tot9));
    vreducev2(UbU32(CX), UbU32(P_X), UbU32(curGmUb), 1, 1, 0, 8, 0);
    vreducev2(UbU32(CY), UbU32(P_Y), UbU32(curGmUb), 1, 1, 0, 8, 0);
    vreducev2(UbU32(CZ), UbU32(P_Z), UbU32(curGmUb), 1, 1, 0, 8, 0);
    vreducev2(UbU32(CID), UbU32(P_ID), UbU32(curGmUb), 1, 1, 0, 8, 0);
    qShiftZ = 0.0f;
    if (zWrap && zw.mWrap > 0) Stage2ZWrapApplyInline(fb, cz, pc.tot9, zw, qShiftZ);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    prefArmed = (slabEnd < czHi && slabEnd <= pc.n2 - 2);
    if (prefArmed) {
        vector_dup(UbU32(rt.gmAddr[nextGmSlot]), 0u, 1, 1, 1, 8, 8);
        SetFlag<HardEvent::V_S>(EVENT_ID3);
    }
}

static __aicore__ __attribute__((always_inline)) inline void Stage2RunOneFastBatch(
    FastBox& fb, const S2PencilCtx& pc, const S2LoopArgs& la, S2LoopRt& rt,
    int32_t qBase, int32_t qb, int32_t mCand, int32_t cPad, uint8_t cReps, int32_t selfBase,
    int32_t slabEnd, int32_t czHi, int32_t nextGmSlot, int32_t ubPosExact, float qShiftZ,
    const __ubuf__ float* pQX, const __ubuf__ float* pQY, const __ubuf__ float* pQZ,
    const __ubuf__ int32_t* pQI, bool& prefArmed, S2SlabPrep& pref)
{
    uint32_t cPadB = static_cast<uint32_t>(cPad) * 4u;
    uint8_t totReps = static_cast<uint8_t>((qb * cPad) >> 6);
    int32_t packR = qb * 32;
    uint8_t pReps = static_cast<uint8_t>((packR + 63) >> 6);
    Stage2EvalBatchD2(pQX + qBase, pQY + qBase, pQZ + qBase, qShiftZ, qb, cPadB, cReps, totReps);
    Stage2ReduceBatchSurv(fb, qb, mCand, cPad, cPadB, cReps, totReps, pReps, selfBase, qBase);
    Stage2SortAndShiftBatch(la.rc, qb, packR, pReps);
    Stage2MaskAndPackBatch(la, rt, qb, pReps);
    if (rt.pendMte3) Stage2FlushPendMte3Fast(la, rt);
    if (qBase == 0 && prefArmed) {
        WaitFlag<HardEvent::V_S>(EVENT_ID3);
        PrepInteriorSlabInline(pc, slabEnd, czHi, rt.maxSlabQ, rt.gmAddr[nextGmSlot], nextGmSlot, pref);
        prefArmed = false;
    }
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    if (Stage2CountValidAndAny(rt, qb, la.K) == 0ULL) {
        if (rt.vecPackK) WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        else Stage2SlowKPack(rt.ringI[rt.ringSlot], rt.ringD[rt.ringSlot], rt.numRing[rt.ringSlot], qb, la.K, 1);
    } else if (Stage2HandleAnyFixOrOvf(fb, pc, la, rt, qb, cPad, ubPosExact, qShiftZ,
                                       pQX + qBase, pQY + qBase, pQZ + qBase, pQI + qBase, pref)) {
        return;
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
    rt.pendMte3 = true; rt.pendSlot = rt.ringSlot; rt.pendQb = qb; rt.pendQiP = pQI + qBase;
    rt.ringSlot ^= 1;
}

static __aicore__ __attribute__((always_inline)) inline void Stage2RunFastSlab(
    FastBox& fb, const S2PencilCtx& pc, const S2LoopArgs& la, S2LoopRt& rt,
    int32_t cz, int32_t slabEnd, int32_t czHi, bool zWrap, const S2ZWrapOut& zw,
    int32_t qStart, int32_t qCnt, int32_t mCand, int32_t selfBase,
    int32_t gmSlot, uint32_t curGmUb, S2SlabPrep& pref)
{
    using namespace s2_ub;
    int32_t cPad = (mCand + 63) & ~63;
    if (cPad < 64) cPad = 64;
    uint8_t cReps = static_cast<uint8_t>(cPad >> 6);
    int32_t qbMax = 4096 / cPad;
    if (qbMax > rt.maxSlabQ) qbMax = rt.maxSlabQ;
    if (qbMax < 1) qbMax = 1;
    int32_t nextGmSlot = gmSlot ^ 1;
    float qShiftZ = 0.0f;
    bool prefArmed = false;
    Stage2GatherCandSlab(fb, pc, rt, cz, slabEnd, czHi, zWrap, zw, curGmUb, cReps, nextGmSlot, qShiftZ, prefArmed);
    int32_t qRelBase = pc.pBaseUb[pc.selfP] + (qStart - pc.pGmStart[pc.selfP]);
    const __ubuf__ float* pQX = UbF32(P_X) + qRelBase;
    const __ubuf__ float* pQY = UbF32(P_Y) + qRelBase;
    const __ubuf__ float* pQZ = UbF32(P_Z) + qRelBase;
    const __ubuf__ int32_t* pQI = UbI32(P_ID) + qRelBase;
    int32_t ubPosExact = (fb.isOrtho && rt.fastShiftEligible) ? 2 : (((pc.pencilUnshifted != 0) && !zWrap) ? 1 : 0);
    for (int32_t qBase = 0; qBase < qCnt; qBase += qbMax) {
        int32_t qb = qCnt - qBase;
        if (qb > qbMax) qb = qbMax;
        Stage2RunOneFastBatch(fb, pc, la, rt, qBase, qb, mCand, cPad, cReps, selfBase,
                              slabEnd, czHi, nextGmSlot, ubPosExact, qShiftZ,
                              pQX, pQY, pQZ, pQI, prefArmed, pref);
    }
}

static __aicore__ __attribute__((always_inline)) inline void Stage2RunFallbackCell(
    FastBox& fb, const T2WsLayout& ws, const S2PencilCtx& pc, const S2LoopArgs& la, S2LoopRt& rt,
    int32_t cx, int32_t cy, int32_t cz, int32_t qStart, int32_t qCnt, S2SlabPrep& pref)
{
    Stage2FlushPendMte3ColdRt(la, rt);
    S2ColdFallbackArgs ca;
    ca.posGm = la.posGm; ca.idxGm = la.idxGm; ca.distGm = la.distGm; ca.numGm = la.numGm;
    ca.posBatchByte = la.posBatchByte; ca.idxBatchByte = la.idxBatchByte;
    ca.distBatchByte = la.distBatchByte; ca.numBatchByte = la.numBatchByte;
    ca.ns[0] = la.n0; ca.ns[1] = la.n1; ca.ns[2] = la.n2;
    ca.cellStride = la.cellStride; ca.cx = cx; ca.cy = cy; ca.cz = cz;
    ca.qStart = qStart; ca.qCnt = qCnt; ca.K = la.K;
    Stage2HandleGenCellCold(fb, ws, pc, ca, rt.ringBusy);
    pref.valid = false;
}

static __aicore__ __attribute__((always_inline)) inline bool Stage2TryFastSlabForCz(
    FastBox& fb, const S2PencilCtx& pc, const S2LoopArgs& la, S2LoopRt& rt,
    int32_t cz, int32_t czHi, int32_t& slabEnd, int32_t& qStart, int32_t& qCnt,
    int32_t& gmSlot, S2SlabPrep& pref, bool& emptyCell)
{
    using namespace s2_ub;
    bool zWrap = (cz == 0 || cz == la.n2 - 1);
    int32_t mCand = 0, selfBase = 0;
    uint32_t curGmUb = GATHER_M;
    S2ZWrapOut zw;
    zw.mWrap = 0;
    if (!zWrap) {
        if (pref.valid && pref.cz == cz) {
            gmSlot = pref.gmSlot;
            curGmUb = rt.gmAddr[gmSlot];
        } else {
            Stage2PrepSlabMissCold(pc, cz, czHi, rt.maxSlabQ, rt.gmAddr[gmSlot], gmSlot, pref);
            curGmUb = rt.gmAddr[gmSlot];
        }
        slabEnd = pref.slabEnd; qStart = pref.qStart; qCnt = pref.qCnt;
        mCand = pref.mCand; selfBase = pref.selfBase;
        pref.valid = false;
        if (qCnt <= 0) { emptyCell = true; return false; }
    } else {
        Stage2ZWrapPrepInline(pc, cz, zw);
        qStart = zw.qStart; qCnt = zw.qCnt;
        if (qCnt <= 0) { emptyCell = true; return false; }
        mCand = zw.mCand; selfBase = zw.selfBase;
        gmSlot = 0; curGmUb = GATHER_M;
    }
    if (mCand > 256) return false;
    Stage2RunFastSlab(fb, pc, la, rt, cz, slabEnd, czHi, zWrap, zw,
                      qStart, qCnt, mCand, selfBase, gmSlot, curGmUb, pref);
    return true;
}

static __aicore__ __attribute__((always_inline)) inline bool Stage2CanSlideHit(
    const BucketScheme& bs, const S2LoopArgs& la, const S2PencilCtx& pc, int32_t cx, int32_t cy)
{
    return bs.byPencil && la.n2 <= 256 && la.dxLim == 3 && la.dyLim == 3 &&
        pc.slideValid != 0 && cx == pc.slideCx && cy == pc.slideCy + 1;
}

static __aicore__ __attribute__((always_inline)) inline void Stage2SelectPencilLoad(
    const FastBox& fb, const BucketScheme& bs, const T2WsLayout& ws,
    const S2LoopArgs& la, const S2LoopRt& rt, S2PencilCtx& pc, int32_t cx, int32_t cy)
{
    pc.cx = cx; pc.cy = cy;
    bool pencilUnshifted = rt.fastShiftEligible && (cx >= 1 && cx <= la.n0 - 2 && cy >= 1 && cy <= la.n1 - 2);
    pc.pencilUnshifted = pencilUnshifted ? 1 : 0;
    bool slideOk = pencilUnshifted || (rt.fastShiftEligible && fb.isOrtho && cy >= 1 && cy <= la.n1 - 2);
    if (slideOk && Stage2CanSlideHit(bs, la, pc, cx, cy)) {
        Stage2LoadSlideHitInline(fb, ws, pc);
        if (pc.usedSlide == 0) Stage2LoadPencilCold(fb, bs, ws, pc);
    } else {
        Stage2LoadPencilCold(fb, bs, ws, pc);
    }
}

static __aicore__ __attribute__((always_inline)) inline int32_t Stage2ProcessCzCell(
    FastBox& fb, const T2WsLayout& ws, const S2PencilCtx& pc,
    const S2LoopArgs& la, S2LoopRt& rt, int32_t cx, int32_t cy, int32_t cz, int32_t czHi,
    const __ubuf__ int32_t* psSelf, const __ubuf__ int32_t* pcSelf,
    int32_t& gmSlot, S2SlabPrep& pref)
{
    bool pencilCached = (pc.pencilCached != 0);
    int32_t slabEnd = cz + 1, qStart = 0, qCnt = 0;
    bool emptyCell = false, usedFast = false;
    if (pencilCached && rt.fastShiftEligible && pc.tot9 > 0) {
        usedFast = Stage2TryFastSlabForCz(fb, pc, la, rt, cz, czHi, slabEnd, qStart, qCnt, gmSlot, pref, emptyCell);
    } else if (pencilCached) {
        qStart = psSelf[cz]; qCnt = pcSelf[cz];
        if (qCnt <= 0) emptyCell = true;
    } else {
        Stage2ReadCellMetaGm(ws, cx, cy, cz, la.n1, la.cellStride, qStart, qCnt);
        if (qCnt <= 0) emptyCell = true;
    }
    if (!emptyCell && !usedFast) Stage2RunFallbackCell(fb, ws, pc, la, rt, cx, cy, cz, qStart, qCnt, pref);
    return slabEnd;
}

static __aicore__ __attribute__((always_inline)) inline void Stage2RunPencil(
    FastBox& fb, const BucketScheme& bs, const T2WsLayout& ws,
    const S2LoopArgs& la, S2LoopRt& rt, S2PencilCtx& pc,
    int32_t cx, int32_t cy, int32_t czLo, int32_t czHi)
{
    using namespace s2_ub;
    Stage2SelectPencilLoad(fb, bs, ws, la, rt, pc, cx, cy);
    const __ubuf__ int32_t* psSelf = UbI32(P_START + static_cast<uint32_t>(pc.selfP) * 1024u);
    const __ubuf__ int32_t* pcSelf = UbI32(P_CNT + static_cast<uint32_t>(pc.selfP) * 1024u);
    S2SlabPrep pref;
    pref.valid = false;
    int32_t gmSlot = 0;
    for (int32_t cz = czLo; cz < czHi; ) {
        cz = Stage2ProcessCzCell(fb, ws, pc, la, rt, cx, cy, cz, czHi, psSelf, pcSelf, gmSlot, pref);
    }
    if (rt.pendMte3 && rt.pendQiP != UbI32(NUM_TMP)) {
        __ubuf__ int32_t* pSav = UbI32(NUM_TMP);
#pragma clang loop unroll(disable)
        for (int32_t qm = 0; qm < rt.pendQb; ++qm) pSav[qm] = rt.pendQiP[qm];
        rt.pendQiP = pSav;
    }
}

__attribute__((noinline)) __aicore__ inline void Stage2FastCellLoop(
    FastBox& fb, const BucketScheme& bs, const T2WsLayout& ws, S2LoopArgs& la)
{
    S2LoopRt rt;
    Stage2InitLoopRt(fb, la, rt);
    S2PencilCtx pc;
    pc.n0 = la.n0; pc.n1 = la.n1; pc.n2 = la.n2;
    pc.dxLim = la.dxLim; pc.dyLim = la.dyLim; pc.cellStride = la.cellStride;
    pc.fastShiftEligible = rt.fastShiftEligible ? 1 : 0;
    pc.slideValid = 0; pc.slideCx = -1; pc.slideCy = -1;
    pc.colSlotMap[0] = 0; pc.colSlotMap[1] = 1; pc.colSlotMap[2] = 2;
    int32_t scanEnd = la.scanEnd;
    int32_t c = la.scanStart;
    while (c < scanEnd) {
        int32_t pId = c / la.n2;
        int32_t cx = pId / la.n1;
        int32_t cy = pId - cx * la.n1;
        int32_t czLo = c - pId * la.n2;
        int32_t czHi = la.n2;
        if (pId * la.n2 + czHi > scanEnd) czHi = scanEnd - pId * la.n2;
        Stage2RunPencil(fb, bs, ws, la, rt, pc, cx, cy, czLo, czHi);
        c = rt.cyclicPencils ? (pId + la.cores) * la.n2 : pId * la.n2 + czHi;
    }
    Stage2FlushPendMte3ColdRt(la, rt);
    Stage2DrainRings(rt.ringBusy);
}

}  // namespace neighbor_v5
