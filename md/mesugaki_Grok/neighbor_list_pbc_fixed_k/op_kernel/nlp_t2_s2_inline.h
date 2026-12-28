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

static __aicore__ __attribute__((always_inline)) inline void PrepInteriorSlabEmitMask(
    const S2PencilCtx& pc, int32_t cz, int32_t slabEnd, int32_t qStart, uint32_t dstGmUb, S2SlabPrep& out)
{
    using namespace s2_ub;
    bool lastEdge = (slabEnd + 1 >= pc.n2);
    int32_t cLo = cz - 1, cHi = slabEnd + 1;
    __ubuf__ uint64_t* pM = UbU64(dstGmUb);
    int32_t curW = -1, acc = 0;
    uint64_t curBits = 0ULL;
#pragma clang loop unroll(disable)
    for (int32_t q = 0; q < 9; ++q) {
        const __ubuf__ int32_t* ps = UbI32(P_START + static_cast<uint32_t>(q) * 1024u);
        int32_t lo = ps[cLo];
        int32_t hi = lastEdge ? pc.pEndGm[q] : ps[cHi];
        int32_t sc = hi - lo;
        if (q == pc.selfP) out.selfBase = acc + (qStart - lo);
        if (sc > 0) {
            EmitMonotonicBitRange(pM, curW, curBits, pc.pDelta[q] + lo, sc);
            acc += sc;
        }
    }
    if (curW >= 0) pM[curW] = curBits;
    out.mCand = acc;
    out.valid = true;
}

__attribute__((always_inline)) __aicore__ inline void PrepInteriorSlabInline(
    const S2PencilCtx& pc, int32_t cz, int32_t czHi, int32_t maxSlabQ,
    uint32_t dstGmUb, int32_t gmSlot, S2SlabPrep& out)
{
    using namespace s2_ub;
    const __ubuf__ int32_t* psSelf = UbI32(P_START + static_cast<uint32_t>(pc.selfP) * 1024u);
    const __ubuf__ int32_t* pcSelf = UbI32(P_CNT + static_cast<uint32_t>(pc.selfP) * 1024u);
    const __ubuf__ int32_t* zTot = UbI32(Z_TOT);
    out.cz = cz;
    out.gmSlot = gmSlot;
    int32_t slabEnd = cz + 1;
    int32_t qStart = psSelf[cz], qCnt = pcSelf[cz];
    int32_t slabCand = zTot[cz - 1] + zTot[cz] + zTot[cz + 1];
#pragma clang loop unroll(disable)
    while (slabEnd < czHi && slabEnd <= pc.n2 - 2 && (slabEnd - cz) < 6) {
        int32_t addQ = pcSelf[slabEnd], addCand = zTot[slabEnd + 1];
        if (qCnt + addQ <= maxSlabQ && slabCand + addCand <= 256) {
            qCnt += addQ; slabCand += addCand; ++slabEnd;
        } else {
            break;
        }
    }
    out.slabEnd = slabEnd; out.qStart = qStart; out.qCnt = qCnt;
    out.mCand = slabCand; out.selfBase = 0;
    if (qCnt <= 0 || slabCand > 256) { out.valid = true; return; }
    PrepInteriorSlabEmitMask(pc, cz, slabEnd, qStart, dstGmUb, out);
}

__attribute__((noinline)) __aicore__ inline void Stage2PrepSlabMissCold(
    const S2PencilCtx& pc, int32_t cz, int32_t czHi, int32_t maxSlabQ,
    uint32_t dstGmUb, int32_t gmSlot, S2SlabPrep& out)
{
    set_mask_norm();
    ResetMaskAll();
    vector_dup(UbU32(dstGmUb), 0u, 1, 1, 1, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID3);
    WaitFlag<HardEvent::V_S>(EVENT_ID3);
    PrepInteriorSlabInline(pc, cz, czHi, maxSlabQ, dstGmUb, gmSlot, out);
}

static __aicore__ __attribute__((always_inline)) inline void Stage2ShiftSlideColX(
    const FastBox& fb, const S2PencilCtx& pc, int32_t loadSlot)
{
    using namespace s2_ub;
    if (pc.cx != 0 && pc.cx != pc.n0 - 1) return;
    int32_t oxLim = (pc.cx == 0) ? 1 : 2;
    bool anySh = false;
    set_mask_count();
#pragma clang loop unroll(disable)
    for (int32_t ox = 0; ox < oxLim; ++ox) {
        int32_t pLen = pc.colAtomLen[loadSlot][ox];
        if (pLen <= 0) continue;
        uint32_t uOff = static_cast<uint32_t>(pc.colBaseUb[loadSlot][ox]) * 4u;
        set_vector_mask(0ULL, static_cast<uint64_t>(pLen));
        vadds(UbF32(P_X + uOff), UbF32(P_X + uOff), -fb.L[0], 1, 1, 1, 8, 8);
        anySh = true;
    }
    set_mask_norm();
    ResetMaskAll();
    if (anySh) { SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0); }
}

static __aicore__ __attribute__((always_inline)) inline void Stage2LoadSlideColAtoms(
    const FastBox& fb, const T2WsLayout& ws, S2PencilCtx& pc, int32_t loadSlot, uint8_t zReps)
{
    using namespace s2_ub;
#pragma clang loop unroll(disable)
    for (int32_t ox = 0; ox < 3; ++ox) {
        int32_t q = loadSlot * 3 + ox;
        int32_t pLen = pc.colAtomLen[loadSlot][ox];
        int32_t gStart = pc.colGmStart[loadSlot][ox];
        int32_t bUb = pc.colBaseUb[loadSlot][ox];
        pc.pGmStart[q] = gStart; pc.pAtomLen[q] = pLen; pc.pBaseUb[q] = bUb;
        pc.pDelta[q] = bUb - gStart; pc.pEndGm[q] = gStart + pLen;
        Stage2CopyPencilAtomsToUb(ws, gStart, bUb, pLen);
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    uint32_t czOff = COL_ZTOT + static_cast<uint32_t>(loadSlot) * 1024u;
    uint32_t pb = static_cast<uint32_t>(loadSlot * 3) * 1024u;
    set_mask_norm();
    ResetMaskAll();
    vadd(UbI32(czOff), UbI32(P_CNT + pb), UbI32(P_CNT + pb + 1024u), zReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbI32(czOff), UbI32(czOff), UbI32(P_CNT + pb + 2048u), zReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbI32(Z_TOT), UbI32(COL_ZTOT), UbI32(COL_ZTOT + 1024u), zReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbI32(Z_TOT), UbI32(Z_TOT), UbI32(COL_ZTOT + 2048u), zReps, 1, 1, 1, 8, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID1);
    Stage2ShiftSlideColX(fb, pc, loadSlot);
}

static __aicore__ __attribute__((always_inline)) inline int32_t Stage2MeasureSlideCol(
    S2PencilCtx& pc, int32_t loadSlot)
{
    using namespace s2_ub;
    int32_t cTot = 0;
#pragma clang loop unroll(disable)
    for (int32_t ox = 0; ox < 3; ++ox) {
        int32_t q = loadSlot * 3 + ox;
        const __ubuf__ int32_t* ps = UbI32(P_START + static_cast<uint32_t>(q) * 1024u);
        const __ubuf__ int32_t* pcnt = UbI32(P_CNT + static_cast<uint32_t>(q) * 1024u);
        int32_t firstStart = ps[0];
        int32_t pLen = (ps[pc.n2 - 1] + pcnt[pc.n2 - 1]) - firstStart;
        pc.colGmStart[loadSlot][ox] = firstStart;
        pc.colAtomLen[loadSlot][ox] = pLen;
        pc.colBaseUb[loadSlot][ox] = loadSlot * COL_CAP + cTot;
        cTot += (pLen + 7) & ~7;
    }
    return cTot;
}

__attribute__((always_inline)) __aicore__ inline void Stage2LoadSlideHitInline(
    const FastBox& fb, const T2WsLayout& ws, S2PencilCtx& pc)
{
    using namespace s2_ub;
    uint32_t metaB = static_cast<uint32_t>(pc.cellStride) * 4u;
    uint8_t zReps = static_cast<uint8_t>((pc.n2 + 63) >> 6);
    pc.pencilCached = 0;
    pc.usedSlide = 0;
    pc.qShiftX = (pc.cx == pc.n0 - 1) ? fb.L[0] : 0.0f;
    pc.qShiftY = 0.0f;
    int32_t loadSlot = pc.colSlotMap[0];
    pc.colSlotMap[0] = pc.colSlotMap[1];
    pc.colSlotMap[1] = pc.colSlotMap[2];
    pc.colSlotMap[2] = loadSlot;
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0); WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    int32_t ty = pc.cy + 1;
#pragma clang loop unroll(disable)
    for (int32_t ox = 0; ox < 3; ++ox) {
        int32_t tx = pc.cx - 1 + ox;
        if (tx < 0) tx += pc.n0; else if (tx >= pc.n0) tx -= pc.n0;
        Stage2LoadPencilMetaRow(ws, tx, ty, pc.n1, pc.cellStride, loadSlot * 3 + ox, metaB);
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0); SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    if (Stage2MeasureSlideCol(pc, loadSlot) <= COL_CAP) {
        Stage2LoadSlideColAtoms(fb, ws, pc, loadSlot, zReps);
        pc.selfP = pc.colSlotMap[1] * 3 + 1;
        pc.tot9 = pc.colBaseUb[2][2] + ((pc.colAtomLen[2][2] + 7) & ~7);
        pc.numNP = 9;
        pc.slideCy = pc.cy;
        pc.pencilCached = 1;
        pc.usedSlide = 1;
    } else {
        pc.slideValid = 0;
    }
}

__attribute__((always_inline)) __aicore__ inline void Stage2ZWrapPrepInline(
    const S2PencilCtx& pc, int32_t cz, S2ZWrapOut& zw)
{
    using namespace s2_ub;
    const __ubuf__ int32_t* psSelf = UbI32(P_START + static_cast<uint32_t>(pc.selfP) * 1024u);
    const __ubuf__ int32_t* pcSelf = UbI32(P_CNT + static_cast<uint32_t>(pc.selfP) * 1024u);
    zw.qStart = psSelf[cz];
    zw.qCnt = pcSelf[cz];
    zw.mMain = 0; zw.mWrap = 0; zw.wrapOff = 0; zw.mCand = 0; zw.selfBase = 0;
    if (zw.qCnt <= 0) return;
    set_mask_norm();
    ResetMaskAll();
    vector_dup(UbU32(GATHER_M), 0u, 2, 1, 1, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID3);
    WaitFlag<HardEvent::V_S>(EVENT_ID3);
    int32_t zLo = (cz == 0) ? 0 : (pc.n2 - 2);
    int32_t zW = (cz == 0) ? (pc.n2 - 1) : 0;
    __ubuf__ uint64_t* pM = UbU64(GATHER_M);
    __ubuf__ uint64_t* pMW = UbU64(GATHER_MW);
    int32_t curWM = -1, curWW = -1, accM = 0, accW = 0;
    uint64_t bitsM = 0ULL, bitsW = 0ULL;
#pragma clang loop unroll(disable)
    for (int32_t q = 0; q < 9; ++q) {
        const __ubuf__ int32_t* ps = UbI32(P_START + static_cast<uint32_t>(q) * 1024u);
        const __ubuf__ int32_t* pcnt = UbI32(P_CNT + static_cast<uint32_t>(q) * 1024u);
        int32_t scM = pcnt[zLo] + pcnt[zLo + 1];
        if (q == pc.selfP) zw.selfBase = accM + ((cz == 0) ? 0 : pcnt[zLo]);
        if (scM > 0) { EmitMonotonicBitRange(pM, curWM, bitsM, pc.pDelta[q] + ps[zLo], scM); accM += scM; }
        int32_t scW = pcnt[zW];
        if (scW > 0) { EmitMonotonicBitRange(pMW, curWW, bitsW, pc.pDelta[q] + ps[zW], scW); accW += scW; }
    }
    if (curWM >= 0) pM[curWM] = bitsM;
    if (curWW >= 0) pMW[curWW] = bitsW;
    zw.mMain = accM; zw.mWrap = accW;
    zw.wrapOff = (accM + 7) & ~7;
    zw.mCand = (accW > 0) ? (zw.wrapOff + accW) : accM;
}

__attribute__((always_inline)) __aicore__ inline void Stage2ZWrapApplyInline(
    const FastBox& fb, int32_t cz, int32_t tot9, const S2ZWrapOut& zw, float& qShiftZ)
{
    using namespace s2_ub;
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(tot9));
    uint32_t wByte = static_cast<uint32_t>(zw.wrapOff) * 4u;
    vreducev2(UbU32(CX + wByte), UbU32(P_X), UbU32(GATHER_MW), 1, 1, 0, 8, 0);
    vreducev2(UbU32(CY + wByte), UbU32(P_Y), UbU32(GATHER_MW), 1, 1, 0, 8, 0);
    vreducev2(UbU32(CZ + wByte), UbU32(P_Z), UbU32(GATHER_MW), 1, 1, 0, 8, 0);
    vreducev2(UbU32(CID + wByte), UbU32(P_ID), UbU32(GATHER_MW), 1, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);
    if (fb.isOrtho) {
        if (cz == 0) {
            set_vector_mask(0ULL, static_cast<uint64_t>(zw.mWrap));
            vadds(UbF32(CZ + wByte), UbF32(CZ + wByte), -fb.L[8], 1, 1, 1, 8, 8);
        } else {
            qShiftZ = fb.L[8];
            if (zw.mMain > 0) {
                set_vector_mask(0ULL, static_cast<uint64_t>(zw.mMain));
                vadds(UbF32(CZ), UbF32(CZ), -fb.L[8], 1, 1, 1, 8, 8);
            }
        }
        return;
    }
    float zSign = (cz == 0) ? -1.0f : 1.0f;
    set_vector_mask(0ULL, static_cast<uint64_t>(zw.mWrap));
    if (fb.L[6] != 0.0f) vadds(UbF32(CX + wByte), UbF32(CX + wByte), zSign * fb.L[6], 1, 1, 1, 8, 8);
    if (fb.L[7] != 0.0f) vadds(UbF32(CY + wByte), UbF32(CY + wByte), zSign * fb.L[7], 1, 1, 1, 8, 8);
    if (fb.L[8] != 0.0f) vadds(UbF32(CZ + wByte), UbF32(CZ + wByte), zSign * fb.L[8], 1, 1, 1, 8, 8);
}

__aicore__ inline bool ExactPairShiftedOrthoInline(
    float rc2, float qx, float qy, float qz,
    float cx, float cy, float cz, float seedDist, float& outDist, bool& outKeep)
{
    Wide dx = SubW(W(qx), W(cx));
    Wide dy = SubW(W(qy), W(cy));
    Wide dz = SubW(W(qz), W(cz));
    Wide sq = AddW(AddW(MulW(dx, dx), MulW(dy, dy)), MulW(dz, dz));
    if (AbsF(sq.h - rc2) <= rc2 * 1e-6f + 1e-10f || sq.h <= 0.0f) return false;
    if (sq.h >= rc2) { outDist = PosInfF(); outKeep = false; return true; }
    float q = seedDist;
    if (!(q > 0.0f) || AbsF(q * q - sq.h) > sq.h * 1e-3f) return false;
    Wide rem = SubW(sq, MulW(W(q), W(q)));
    Wide root = AddW(W(q), W((rem.h + rem.l) / (2.0f * q)));
    union { float f; uint32_t u; } eu;
    eu.f = root.h;
    bool lowerBinade = ((eu.u & 0x7fffffu) == 0u && root.l < 0.0f);
    eu.u &= 0x7f800000u;
    float ulpHalf = eu.f * (lowerBinade ? 2.980172e-8f : 5.960345e-8f);
    if (AbsF(root.l) <= ulpHalf) { outDist = root.h; outKeep = true; return true; }
    return false;
}

static __aicore__ __attribute__((always_inline)) inline bool Stage2CommitSingleTiePair(
    const S2FixupParams& fp, int32_t q, int32_t k0, int32_t vCnt,
    const __ubuf__ float* sd, const __ubuf__ int32_t* si,
    float d0, float d1, int32_t j0, int32_t j1)
{
    float loD = d0, hiD = d1;
    int32_t loJ = j0, hiJ = j1;
    if (d0 > d1 || (d0 == d1 && j0 > j1)) { loD = d1; hiD = d0; loJ = j1; hiJ = j0; }
    bool leftOk = (k0 == 0) || (sd[k0 - 1] < loD) || (sd[k0 - 1] == loD && si[k0 - 1] < loJ);
    bool rightOk = (k0 + 2 >= vCnt) || (hiD < sd[k0 + 2]) || (hiD == sd[k0 + 2] && hiJ < si[k0 + 2]);
    if (!leftOk || !rightOk) return false;
    __ubuf__ int32_t* oI = UbI32(fp.ringI) + q * fp.K;
    __ubuf__ float* oD = UbF32(fp.ringD) + q * fp.K;
    if (k0 < fp.K) { oI[k0] = loJ; oD[k0] = loD; }
    if (k0 + 1 < fp.K) { oI[k0 + 1] = hiJ; oD[k0 + 1] = hiD; }
    UbI32(fp.ringN)[q * 8] = vCnt < fp.K ? vCnt : fp.K;
    return true;
}

static __aicore__ __attribute__((always_inline)) inline bool Stage2TrySingleTiePairInline(
    const FastBox& fb, const S2FixupParams& fp, int32_t q, uint32_t tm, int32_t vCnt)
{
    using namespace s2_ub;
    int32_t k0 = FastCtz32(tm);
    if (k0 + 1 >= vCnt) return false;
    __ubuf__ float* sd = UbF32(T0) + q * 32;
    __ubuf__ int32_t* si = UbI32(T1) + q * 32;
    int32_t j0 = si[k0], j1 = si[k0 + 1];
    if (j0 < 0 || j1 < 0) return false;
    const __ubuf__ uint32_t* pLoc = UbU32(SORT_B);
    int32_t lArr[2] = {
        static_cast<int32_t>(pLoc[q * 32 + k0] >> 2),
        static_cast<int32_t>(pLoc[q * 32 + k0 + 1] >> 2)
    };
    float dArr[2] = {sd[k0], sd[k0 + 1]};
    float exArr[2] = {0.0f, 0.0f};
    float sqx = fp.pQX[q], sqy = fp.pQY[q], sqz = fp.pQZ[q] - fp.qShiftZ;
#pragma clang loop unroll(disable)
    for (int32_t s = 0; s < 2; ++s) {
        bool kp = false;
        int32_t li = lArr[s];
        if (!ExactPairShiftedOrthoInline(fb.rc2, sqx, sqy, sqz,
                                         UbF32(CX)[li], UbF32(CY)[li], UbF32(CZ)[li],
                                         dArr[s], exArr[s], kp) || !kp) {
            return false;
        }
    }
    return Stage2CommitSingleTiePair(fp, q, k0, vCnt, sd, si, exArr[0], exArr[1], j0, j1);
}

static __aicore__ __attribute__((always_inline)) inline void Stage2MaskTailUnpackedRow(
    const S2FixupParams& fp, int32_t q, uint32_t valMask, float pinf)
{
    using namespace s2_ub;
    int32_t vCnt = FastPop32(valMask);
    UbI32(fp.ringN)[q * 8] = vCnt < fp.K ? vCnt : fp.K;
    __ubuf__ float* sd = UbF32(T0) + q * 32;
    __ubuf__ int32_t* si = UbI32(T1) + q * 32;
    for (int32_t k = vCnt; k < 31 && si[k] >= 0; ++k) { sd[k] = pinf; si[k] = -1; }
}

__attribute__((always_inline)) __aicore__ inline void Stage2FastBatchFixup(
    FastBox& fb, GM_ADDR posGm, int64_t posBatchByte, S2FixupParams& fp)
{
    using namespace s2_ub;
    const __ubuf__ uint32_t* pValM = UbU32(CMP1);
    const __ubuf__ uint32_t* pCutM = UbU32(CMP0);
    const __ubuf__ uint32_t* pTieM = UbU32(CMP_TIE);
    bool vecPackK = (fp.vecPackK != 0);
    float pinf = PosInfF();
#pragma clang loop unroll(disable)
    for (int32_t q = 0; q < fp.qb; ++q) {
        uint32_t cm = pCutM[q], tm = pTieM[q], fm = cm | tm;
        if (fm == 0u) {
            if (!vecPackK) Stage2MaskTailUnpackedRow(fp, q, pValM[q], pinf);
            continue;
        }
        if (vecPackK && fp.ubPosExact == 2 && cm == 0u && (tm & (tm - 1u)) == 0u &&
            Stage2TrySingleTiePairInline(fb, fp, q, tm, FastPop32(pValM[q]))) {
            continue;
        }
        fp.curQ = q; fp.curFm = fm; fp.curTm = tm;
        fp.oxi = fp.pQX[q] + fp.qShiftX;
        fp.oyi = fp.pQY[q] + fp.qShiftY;
        fp.ozi = fp.pQZ[q];
        Stage2FastBatchFixupSlow(fb, posGm, posBatchByte, fp);
    }
    if (!vecPackK) { SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0); }
    set_mask_norm();
    ResetMaskAll();
}

}  // namespace neighbor_v5
