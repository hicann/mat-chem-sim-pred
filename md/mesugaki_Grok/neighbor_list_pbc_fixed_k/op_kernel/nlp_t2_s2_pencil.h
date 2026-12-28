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

__aicore__ inline int32_t FindBalCellBound(
    const __ubuf__ int32_t* pPref, int32_t numPencilsAll, int32_t n2,
    int64_t totA, int32_t cores, int32_t k)
{
    if (k <= 0) return 0;
    if (k >= cores) return numPencilsAll * n2;
    int64_t tgt = (static_cast<int64_t>(k) * totA) / cores;
    int32_t lo = 0, hi = numPencilsAll - 1;
    while (lo < hi) {
        int32_t mid = (lo + hi) >> 1;
        if (static_cast<int64_t>(pPref[mid]) < tgt) lo = mid + 1;
        else hi = mid;
    }
    int64_t prevV = (lo > 0) ? static_cast<int64_t>(pPref[lo - 1]) : 0LL;
    int64_t span = static_cast<int64_t>(pPref[lo]) - prevV;
    int32_t zOff = (span > 0LL) ? static_cast<int32_t>(((tgt - prevV) * n2 + (span >> 1)) / span) : 0;
    if (n2 >= 6) {
        if (zOff <= 2) zOff = 0;
        else if (zOff >= n2 - 2) zOff = n2;
    } else {
        if (zOff < 0) zOff = 0;
        else if (zOff > n2) zOff = n2;
    }
    return lo * n2 + zOff;
}

static __aicore__ __attribute__((always_inline)) inline void Stage2InitBalBounds(
    const T2WsLayout& ws, const T2StageParams& sp, int32_t& balC0, int32_t& balC1)
{
    using namespace s2_ub;
    int32_t numPencilsAll = sp.ns[0] * sp.ns[1];
    CopyGmToUbBytes(ws.compactBase, ws.offPencilLen, P_START, static_cast<uint32_t>(numPencilsAll) * 4u);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const __ubuf__ int32_t* pLens = UbI32(P_START);
    __ubuf__ int32_t* pPref = UbI32(P_CNT);
    int32_t n0b = sp.ns[0], n1b = sp.ns[1], n2b = sp.ns[2];
    int32_t accP = 0, idxP = 0;
#pragma clang loop unroll(disable)
    for (int32_t cxp = 0; cxp < n0b; ++cxp) {
        int32_t xAdd = (cxp == 0 || cxp == n0b - 1) ? 4 : 0;
#pragma clang loop unroll(disable)
        for (int32_t cyp = 0; cyp < n1b; ++cyp) {
            int32_t yAdd = (cyp == n1b - 1) ? 48 : ((cyp == 0) ? 8 : 0);
            accP += pLens[idxP] + 64 + xAdd + yAdd;
            pPref[idxP] = accP;
            ++idxP;
        }
    }
    int64_t totA = static_cast<int64_t>(accP);
    balC0 = FindBalCellBound(pPref, numPencilsAll, n2b, totA, sp.cores, sp.cid);
    balC1 = FindBalCellBound(pPref, numPencilsAll, n2b, totA, sp.cores, sp.cid + 1);
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
}

__attribute__((noinline)) __aicore__ inline void Stage2InitTables(
    const T2WsLayout& ws, const T2StageParams& sp,
    int32_t balPencils, int32_t cellOrderFast, int32_t& balC0, int32_t& balC1)
{
    using namespace s2_ub;
    balC0 = 0; balC1 = 0;
    if (balPencils != 0) Stage2InitBalBounds(ws, sp, balC0, balC1);
    set_mask_norm();
    ResetMaskAll();
    vector_dup(UbI32(M_EVEN), 0x55555555, 4, 1, 1, 8, 8);
    vector_dup(UbI32(M_ODD), static_cast<int32_t>(0xAAAAAAAAu), 4, 1, 1, 8, 8);
    vector_dup(UbU32(CMP_PTR), CMP1, 1, 1, 1, 8, 0);
    vector_dup(UbF32(POSINF), PosInfF(), 1, 1, 1, 8, 8);
    vector_dup(UbI32(NEG1), -1, 1, 1, 1, 8, 8);
    vector_dup(UbU32(MASK_BIT31), 0x80000000u, 1, 1, 1, 8, 8);
    if (cellOrderFast != 0) {
        vector_dup(UbU32(NOT_BIT), 0xFFFFFFFFu, 34, 1, 1, 8, 8);
        vector_dup(UbF32(CY), 0.0f, 4, 1, 1, 8, 8);
        vector_dup(UbF32(CZ), 0.0f, 4, 1, 1, 8, 8);
        vector_dup(UbI32(CID + 1024u), -1, 1, 1, 1, 8, 8);
        vector_dup(UbU32(SORT_B), 1024u, 8, 1, 1, 8, 8);
        BuildIotaI32AndF32(LOC_BYTE, 0xFFFFFFFFu, 256);
        pipe_barrier(PIPE_V);
        vadd(UbI32(LOC_BYTE), UbI32(LOC_BYTE), UbI32(LOC_BYTE), 4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(UbI32(LOC_BYTE), UbI32(LOC_BYTE), UbI32(LOC_BYTE), 4, 1, 1, 1, 8, 8, 8);
        if (sp.K == 64 || sp.K == 128) {
            vector_dup(UbI32(OUT_I0), -1, 32, 1, 1, 8, 8);
            vector_dup(UbF32(OUT_D0), PosInfF(), 32, 1, 1, 8, 8);
        }
    }
    pipe_barrier(PIPE_V);
    set_cmpmask(UbU32(CMP_PTR));
    if (cellOrderFast != 0) {
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        __ubuf__ uint8_t* pNB = UbU8(NOT_BIT);
        for (int32_t k = 0; k < 256; ++k) pNB[k * 32 + (k >> 3)] = static_cast<uint8_t>(~(1u << (k & 7)));
    }
    __ubuf__ uint64_t* pSh = UbU64(SHIFT1);
    pSh[0] = 0xFFFFFFFFFFFFFFFEULL;
    for (int32_t k = 1; k < 16; ++k) pSh[k] = 0xFFFFFFFFFFFFFFFFULL;
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void Stage2CopyPencilAtomsToUb(
    const T2WsLayout& ws, int32_t gStart, int32_t baseUb, int32_t len)
{
    using namespace s2_ub;
    if (len <= 0) return;
    int64_t gOff = static_cast<int64_t>(gStart) * 4LL;
    uint32_t uOff = static_cast<uint32_t>(baseUb) * 4u;
    uint32_t bytes = static_cast<uint32_t>(len) * 4u;
    CopyGmToUbBytes(ws.compactBase, ws.offSortedX + gOff, P_X + uOff, bytes);
    CopyGmToUbBytes(ws.compactBase, ws.offSortedY + gOff, P_Y + uOff, bytes);
    CopyGmToUbBytes(ws.compactBase, ws.offSortedZ + gOff, P_Z + uOff, bytes);
    CopyGmToUbBytes(ws.compactBase, ws.offSortedId + gOff, P_ID + uOff, bytes);
}

static __aicore__ __attribute__((always_inline)) inline void Stage2LoadPencilMetaRow(
    const T2WsLayout& ws, int32_t tx, int32_t ty, int32_t n1, int32_t cellStride,
    int32_t qSlot, uint32_t metaB)
{
    using namespace s2_ub;
    int64_t tP = static_cast<int64_t>(tx * n1 + ty) * cellStride;
    CopyGmToUbBytes(ws.compactBase, ws.offCellStart + tP * 4LL,
                    P_START + static_cast<uint32_t>(qSlot) * 1024u, metaB);
    CopyGmToUbBytes(ws.compactBase, ws.offCellCnt + tP * 4LL,
                    P_CNT + static_cast<uint32_t>(qSlot) * 1024u, metaB);
}

static __aicore__ __attribute__((always_inline)) inline void Stage2ShiftSlideX(
    const FastBox& fb, const S2PencilCtx& pc, bool& anySh)
{
    using namespace s2_ub;
    int32_t oxLim = (pc.cx == 0) ? 1 : 2;
    for (int32_t s = 0; s < 3; ++s) {
        for (int32_t ox = 0; ox < oxLim; ++ox) {
            int32_t pLen = pc.colAtomLen[s][ox];
            if (pLen <= 0) continue;
            uint32_t uOff = static_cast<uint32_t>(pc.colBaseUb[s][ox]) * 4u;
            set_vector_mask(0ULL, static_cast<uint64_t>(pLen));
            vadds(UbF32(P_X + uOff), UbF32(P_X + uOff), -fb.L[0], 1, 1, 1, 8, 8);
            anySh = true;
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void Stage2ShiftSlideXY(
    const FastBox& fb, S2PencilCtx& pc)
{
    using namespace s2_ub;
    bool doXSh = (pc.cx == 0 || pc.cx == pc.n0 - 1);
    bool doYSh = (pc.cy == 0);
    if (!doXSh && !doYSh) return;
    if (pc.cx == pc.n0 - 1) pc.qShiftX = fb.L[0];
    bool anySh = false;
    set_mask_count();
    if (doXSh) Stage2ShiftSlideX(fb, pc, anySh);
    if (doYSh) {
        for (int32_t ox = 0; ox < 3; ++ox) {
            int32_t pLen = pc.colAtomLen[0][ox];
            if (pLen <= 0) continue;
            uint32_t uOff = static_cast<uint32_t>(pc.colBaseUb[0][ox]) * 4u;
            set_vector_mask(0ULL, static_cast<uint64_t>(pLen));
            vadds(UbF32(P_Y + uOff), UbF32(P_Y + uOff), -fb.L[4], 1, 1, 1, 8, 8);
            anySh = true;
        }
    }
    set_mask_norm();
    ResetMaskAll();
    if (anySh) { SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0); }
}

static __aicore__ __attribute__((always_inline)) inline void Stage2LoadPencilSlideAtoms(
    const FastBox& fb, const T2WsLayout& ws, S2PencilCtx& pc, uint8_t zReps)
{
    using namespace s2_ub;
    for (int32_t s = 0; s < 3; ++s) {
        for (int32_t ox = 0; ox < 3; ++ox) {
            int32_t q = s * 3 + ox;
            pc.pGmStart[q] = pc.colGmStart[s][ox];
            pc.pAtomLen[q] = pc.colAtomLen[s][ox];
            pc.pBaseUb[q] = pc.colBaseUb[s][ox];
            Stage2CopyPencilAtomsToUb(ws, pc.pGmStart[q], pc.pBaseUb[q], pc.pAtomLen[q]);
        }
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    set_mask_norm();
    ResetMaskAll();
    vadd(UbI32(COL_ZTOT + 0u), UbI32(P_CNT + 0u), UbI32(P_CNT + 1024u), zReps, 1, 1, 1, 8, 8, 8);
    vadd(UbI32(COL_ZTOT + 1024u), UbI32(P_CNT + 3072u), UbI32(P_CNT + 4096u), zReps, 1, 1, 1, 8, 8, 8);
    vadd(UbI32(COL_ZTOT + 2048u), UbI32(P_CNT + 6144u), UbI32(P_CNT + 7168u), zReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbI32(COL_ZTOT + 0u), UbI32(COL_ZTOT + 0u), UbI32(P_CNT + 2048u), zReps, 1, 1, 1, 8, 8, 8);
    vadd(UbI32(COL_ZTOT + 1024u), UbI32(COL_ZTOT + 1024u), UbI32(P_CNT + 5120u), zReps, 1, 1, 1, 8, 8, 8);
    vadd(UbI32(COL_ZTOT + 2048u), UbI32(COL_ZTOT + 2048u), UbI32(P_CNT + 8192u), zReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbI32(Z_TOT), UbI32(COL_ZTOT + 0u), UbI32(COL_ZTOT + 1024u), zReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbI32(Z_TOT), UbI32(Z_TOT), UbI32(COL_ZTOT + 2048u), zReps, 1, 1, 1, 8, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID1);
    Stage2ShiftSlideXY(fb, pc);
    pc.selfP = 4;
    pc.tot9 = pc.colBaseUb[2][2] + ((pc.colAtomLen[2][2] + 7) & ~7);
    pc.numNP = 9;
    pc.slideValid = 1;
    pc.slideCx = pc.cx;
    pc.slideCy = pc.cy;
    pc.pencilCached = 1;
    pc.usedSlide = 1;
}

static __aicore__ __attribute__((always_inline)) inline void Stage2LoadPencilSlideCold(
    const FastBox& fb, const T2WsLayout& ws, S2PencilCtx& pc)
{
    using namespace s2_ub;
    uint32_t metaB = static_cast<uint32_t>(pc.cellStride) * 4u;
    uint8_t zReps = static_cast<uint8_t>((pc.n2 + 63) >> 6);
    pc.colSlotMap[0] = 0; pc.colSlotMap[1] = 1; pc.colSlotMap[2] = 2;
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0); WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    for (int32_t oy = 0; oy < 3; ++oy) {
        int32_t ty = pc.cy - 1 + oy;
        if (ty < 0) ty += pc.n1;
        for (int32_t ox = 0; ox < 3; ++ox) {
            int32_t tx = pc.cx - 1 + ox;
            if (tx < 0) tx += pc.n0; else if (tx >= pc.n0) tx -= pc.n0;
            Stage2LoadPencilMetaRow(ws, tx, ty, pc.n1, pc.cellStride, oy * 3 + ox, metaB);
        }
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    bool allFitSlide = true;
    for (int32_t s = 0; s < 3; ++s) {
        int32_t cTot = 0;
        for (int32_t ox = 0; ox < 3; ++ox) {
            int32_t q = s * 3 + ox;
            const __ubuf__ int32_t* ps = UbI32(P_START + static_cast<uint32_t>(q) * 1024u);
            const __ubuf__ int32_t* pcnt = UbI32(P_CNT + static_cast<uint32_t>(q) * 1024u);
            int32_t firstStart = ps[0];
            int32_t pLen = (ps[pc.n2 - 1] + pcnt[pc.n2 - 1]) - firstStart;
            pc.colGmStart[s][ox] = firstStart;
            pc.colAtomLen[s][ox] = pLen;
            pc.colBaseUb[s][ox] = s * COL_CAP + cTot;
            cTot += (pLen + 7) & ~7;
        }
        if (cTot > COL_CAP) allFitSlide = false;
    }
    if (allFitSlide) Stage2LoadPencilSlideAtoms(fb, ws, pc, zReps);
    else pc.slideValid = 0;
}

static __aicore__ __attribute__((always_inline)) inline void Stage2ShiftGenOrtho(
    const FastBox& fb, S2PencilCtx& pc, bool& anyShift)
{
    using namespace s2_ub;
    if (pc.cx == pc.n0 - 1) pc.qShiftX = fb.L[0];
    if (pc.cy == pc.n1 - 1) pc.qShiftY = fb.L[4];
    for (int32_t ox = 0; ox < 3; ++ox) {
        int32_t sx = ox - 1;
        float shX = ((pc.cx == 0 && sx == -1) || (pc.cx == pc.n0 - 1 && sx <= 0)) ? -fb.L[0] : 0.0f;
        for (int32_t oy = 0; oy < 3; ++oy) {
            int32_t sy = oy - 1;
            float shY = ((pc.cy == 0 && sy == -1) || (pc.cy == pc.n1 - 1 && sy <= 0)) ? -fb.L[4] : 0.0f;
            int32_t q = ox * 3 + oy;
            int32_t pLen = pc.pAtomLen[q];
            if (pLen <= 0 || (shX == 0.0f && shY == 0.0f)) continue;
            uint32_t uOff = static_cast<uint32_t>(pc.pBaseUb[q]) * 4u;
            set_vector_mask(0ULL, static_cast<uint64_t>(pLen));
            if (shX != 0.0f) vadds(UbF32(P_X + uOff), UbF32(P_X + uOff), shX, 1, 1, 1, 8, 8);
            if (shY != 0.0f) vadds(UbF32(P_Y + uOff), UbF32(P_Y + uOff), shY, 1, 1, 1, 8, 8);
            anyShift = true;
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void Stage2ShiftGenTric(
    const FastBox& fb, const S2PencilCtx& pc, bool& anyShift)
{
    using namespace s2_ub;
    for (int32_t ox = 0; ox < 3; ++ox) {
        int32_t sx = ox - 1;
        float bx = 0.0f, by = 0.0f, bz = 0.0f;
        if (pc.cx == 0 && sx == -1) { bx -= fb.L[0]; by -= fb.L[1]; bz -= fb.L[2]; }
        else if (pc.cx == pc.n0 - 1 && sx == 1) { bx += fb.L[0]; by += fb.L[1]; bz += fb.L[2]; }
        for (int32_t oy = 0; oy < 3; ++oy) {
            int32_t sy = oy - 1;
            float shX = bx, shY = by, shZ = bz;
            if (pc.cy == 0 && sy == -1) { shX -= fb.L[3]; shY -= fb.L[4]; shZ -= fb.L[5]; }
            else if (pc.cy == pc.n1 - 1 && sy == 1) { shX += fb.L[3]; shY += fb.L[4]; shZ += fb.L[5]; }
            int32_t q = ox * 3 + oy;
            int32_t pLen = pc.pAtomLen[q];
            if (pLen <= 0 || (shX == 0.0f && shY == 0.0f && shZ == 0.0f)) continue;
            uint32_t uOff = static_cast<uint32_t>(pc.pBaseUb[q]) * 4u;
            set_vector_mask(0ULL, static_cast<uint64_t>(pLen));
            if (shX != 0.0f) vadds(UbF32(P_X + uOff), UbF32(P_X + uOff), shX, 1, 1, 1, 8, 8);
            if (shY != 0.0f) vadds(UbF32(P_Y + uOff), UbF32(P_Y + uOff), shY, 1, 1, 1, 8, 8);
            if (shZ != 0.0f) vadds(UbF32(P_Z + uOff), UbF32(P_Z + uOff), shZ, 1, 1, 1, 8, 8);
            anyShift = true;
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline bool Stage2MeasureGenPencilLen(
    const BucketScheme& bs, int32_t n2, int32_t q, int32_t& firstStart, int32_t& pLen)
{
    using namespace s2_ub;
    const __ubuf__ int32_t* ps = UbI32(P_START + static_cast<uint32_t>(q) * 1024u);
    const __ubuf__ int32_t* pcnt = UbI32(P_CNT + static_cast<uint32_t>(q) * 1024u);
    firstStart = ps[0];
    if (bs.byPencil) {
        pLen = (ps[n2 - 1] + pcnt[n2 - 1]) - firstStart;
        return true;
    }
    int32_t curEnd = firstStart;
    for (int32_t z = 0; z < n2; ++z) {
        if (ps[z] != curEnd) return false;
        curEnd += pcnt[z];
    }
    pLen = curEnd - firstStart;
    return true;
}

static __aicore__ __attribute__((always_inline)) inline bool Stage2LoadPencilGenMeta(
    const BucketScheme& bs, const T2WsLayout& ws, S2PencilCtx& pc)
{
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0); WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    int32_t np = 0;
    uint32_t metaB = static_cast<uint32_t>(pc.cellStride) * 4u;
    for (int32_t ox = 0; ox < pc.dxLim; ++ox) {
        int32_t tx = pc.cx + ((pc.dxLim == 3) ? (ox - 1) : ox);
        if (tx < 0) tx += pc.n0; else if (tx >= pc.n0) tx -= pc.n0;
        for (int32_t oy = 0; oy < pc.dyLim; ++oy) {
            int32_t ty = pc.cy + ((pc.dyLim == 3) ? (oy - 1) : oy);
            if (ty < 0) ty += pc.n1; else if (ty >= pc.n1) ty -= pc.n1;
            Stage2LoadPencilMetaRow(ws, tx, ty, pc.n1, pc.cellStride, np++, metaB);
        }
    }
    pc.numNP = np;
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0); SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    int32_t tot9 = 0;
    for (int32_t q = 0; q < np; ++q) {
        int32_t firstStart = 0, pLen = 0;
        if (!Stage2MeasureGenPencilLen(bs, pc.n2, q, firstStart, pLen)) { pc.tot9 = tot9; return false; }
        pc.pGmStart[q] = firstStart;
        pc.pAtomLen[q] = pLen;
        pc.pBaseUb[q] = tot9;
        tot9 += (pLen + 7) & ~7;
    }
    pc.tot9 = tot9;
    return (tot9 <= s2_ub::P_CAP);
}

static __aicore__ __attribute__((always_inline)) inline void Stage2LoadPencilGenCold(
    const FastBox& fb, const BucketScheme& bs, const T2WsLayout& ws, S2PencilCtx& pc)
{
    using namespace s2_ub;
    if (!Stage2LoadPencilGenMeta(bs, ws, pc)) return;
    for (int32_t q = 0; q < pc.numNP; ++q) {
        Stage2CopyPencilAtomsToUb(ws, pc.pGmStart[q], pc.pBaseUb[q], pc.pAtomLen[q]);
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    bool builtZTot = (pc.fastShiftEligible != 0 && pc.numNP == 9);
    if (builtZTot) {
        uint8_t zReps = static_cast<uint8_t>((pc.n2 + 63) >> 6);
        set_mask_norm();
        ResetMaskAll();
        vadd(UbI32(Z_TOT), UbI32(P_CNT + 0u), UbI32(P_CNT + 1024u), zReps, 1, 1, 1, 8, 8, 8);
        vadd(UbI32(T0), UbI32(P_CNT + 2048u), UbI32(P_CNT + 3072u), zReps, 1, 1, 1, 8, 8, 8);
        vadd(UbI32(T1), UbI32(P_CNT + 4096u), UbI32(P_CNT + 5120u), zReps, 1, 1, 1, 8, 8, 8);
        vadd(UbI32(T2), UbI32(P_CNT + 6144u), UbI32(P_CNT + 7168u), zReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(UbI32(Z_TOT), UbI32(Z_TOT), UbI32(T0), zReps, 1, 1, 1, 8, 8, 8);
        vadd(UbI32(T1), UbI32(T1), UbI32(T2), zReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(UbI32(Z_TOT), UbI32(Z_TOT), UbI32(T1), zReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(UbI32(Z_TOT), UbI32(Z_TOT), UbI32(P_CNT + 8192u), zReps, 1, 1, 1, 8, 8, 8);
        SetFlag<HardEvent::V_S>(EVENT_ID1);
    }
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if (pc.fastShiftEligible != 0) {
        bool anyShift = false;
        set_mask_count();
        if (fb.isOrtho) Stage2ShiftGenOrtho(fb, pc, anyShift);
        else Stage2ShiftGenTric(fb, pc, anyShift);
        set_mask_norm();
        ResetMaskAll();
        if (anyShift) { SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0); }
    }
    if (builtZTot) WaitFlag<HardEvent::V_S>(EVENT_ID1);
    pc.pencilCached = 1;
}

__attribute__((noinline)) __aicore__ inline void Stage2LoadPencilCold(
    const FastBox& fb, const BucketScheme& bs, const T2WsLayout& ws, S2PencilCtx& pc)
{
    pc.pencilCached = 0;
    pc.usedSlide = 0;
    pc.tot9 = 0;
    pc.numNP = 0;
    pc.selfP = (pc.dxLim == 3 ? 1 : 0) * pc.dyLim + (pc.dyLim == 3 ? 1 : 0);
    pc.qShiftX = 0.0f;
    pc.qShiftY = 0.0f;
    bool slideOrtho = (pc.fastShiftEligible != 0) && fb.isOrtho && (pc.cy < pc.n1 - 1);
    bool slideElig = ((pc.pencilUnshifted != 0) || slideOrtho) && bs.byPencil &&
        (pc.n2 <= 256) && (pc.dxLim == 3 && pc.dyLim == 3);
    if (slideElig) Stage2LoadPencilSlideCold(fb, ws, pc);
    else pc.slideValid = 0;
    if (pc.usedSlide == 0 && pc.n2 <= 256) Stage2LoadPencilGenCold(fb, bs, ws, pc);
    if (pc.pencilCached != 0) {
        for (int32_t q = 0; q < pc.numNP; ++q) {
            pc.pDelta[q] = pc.pBaseUb[q] - pc.pGmStart[q];
            pc.pEndGm[q] = pc.pGmStart[q] + pc.pAtomLen[q];
        }
    }
}

}  // namespace neighbor_v5
