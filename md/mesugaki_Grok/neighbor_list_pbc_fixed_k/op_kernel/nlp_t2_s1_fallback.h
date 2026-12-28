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

namespace s1a_ub {
static constexpr int32_t MAX_A = 2560;
static constexpr uint32_t X = 0x0400u;
static constexpr uint32_t Y = 0x2C00u;
static constexpr uint32_t Z = 0x5400u;
static constexpr uint32_t CID = 0x7C00u;
static constexpr uint32_t LUT = 0xA400u;
static constexpr uint32_t PID = 0xE400u;
static constexpr uint32_t RAW = 0x10C00u;
static constexpr uint32_t T0 = 0x10C00u;
static constexpr uint32_t T1 = 0x13400u;
static constexpr uint32_t T2 = 0x15C00u;
static constexpr uint32_t T3 = 0x18400u;
static constexpr uint32_t SORT_A = 0x1AC00u;
static constexpr uint32_t SORT_B = 0x1FC00u;
static constexpr uint32_t OUT_X = 0x18400u;
static constexpr uint32_t OUT_Y = 0x1AC00u;
static constexpr uint32_t OUT_Z = 0x1D400u;
static constexpr uint32_t OUT_ID = 0x1FC00u;
static constexpr uint32_t OUT_CID = 0x22400u;
static constexpr uint32_t IOTA = 0x24C00u;
static constexpr uint32_t M0 = 0x27400u;
static constexpr uint32_t M1 = 0x27800u;
static constexpr uint32_t M2 = 0x27C00u;
static constexpr uint32_t M_EVEN = 0x28000u;
static constexpr uint32_t M_ODD = 0x28400u;
static constexpr uint32_t SHIFT1 = 0x28800u;
static constexpr uint32_t CMP0 = 0x28A00u;
static constexpr uint32_t CMP1 = 0x28C00u;
static constexpr uint32_t BCNT = 0x28E00u;
static constexpr uint32_t BOFF = 0x28F00u;
static constexpr uint32_t BCUR = 0x29000u;
static constexpr uint32_t FLAG = 0x29100u;
static constexpr uint32_t LCNT = 0x29200u;
static constexpr uint32_t LCUR = 0x29300u;
static constexpr uint32_t LOFF = 0x29400u;
static_assert(LUT + 16384u <= 65536u, "S1A vgather sources must be < 64 KiB");
static_assert(LOFF + 256u <= MAX_UB_BYTES, "S1A UB overflow");
}  // namespace s1a_ub

static __aicore__ __attribute__((always_inline)) inline void Stage1ABuildPencilLut(
    const BucketScheme& bs, const int32_t ns[3], int32_t cores)
{
    using namespace s1a_ub;
    int32_t numP = ns[0] * ns[1];
    int32_t n2 = ns[2];
    __ubuf__ uint32_t* pLut = UbU32(LUT);
    for (int32_t bk = 0; bk < cores; ++bk) {
        int32_t c0b = 0, c1b = 0;
        BucketCellRange(bs, bk, c0b, c1b);
        int32_t p0b = c0b / n2;
        int32_t p1b = c1b / n2;
        if (p1b > numP) p1b = numP;
        uint32_t ubk = static_cast<uint32_t>(bk);
        for (int32_t p = p0b; p < p1b; ++p) pLut[p] = ubk;
    }
}

static __aicore__ __attribute__((always_inline)) inline void Stage1ALoadChunkCellIds(
    const FastBox& fb, GM_ADDR posGm, int64_t posBatchByte,
    const int32_t ns[3], int32_t atomStart, int32_t cnt, bool& myInUnitBox)
{
    using namespace s1a_ub;
    CopyGmToUbBytes(posGm, posBatchByte + static_cast<int64_t>(atomStart) * 12LL,
                    RAW, static_cast<uint32_t>(cnt) * 12u);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Deinterleave3F32(RAW, X, Y, Z, M0, M1, M2, cnt);
    ComputeCellIdsFastPipeV(fb, ns, cnt, X, Y, Z, CID, PID, T0, T1, T2, T3, CMP0, CMP1, myInUnitBox);
}

static __aicore__ __attribute__((always_inline)) inline void Stage1AWriteTmpToGm(
    const T2WsLayout& ws, int32_t gIdx, uint32_t uOff, uint32_t bytes)
{
    using namespace s1a_ub;
    int64_t gOff = static_cast<int64_t>(gIdx) * 4LL;
    CopyUbToGmBytes(ws.buildBase, ws.offTmpX + gOff, OUT_X + uOff, bytes);
    CopyUbToGmBytes(ws.buildBase, ws.offTmpY + gOff, OUT_Y + uOff, bytes);
    CopyUbToGmBytes(ws.buildBase, ws.offTmpZ + gOff, OUT_Z + uOff, bytes);
    CopyUbToGmBytes(ws.buildBase, ws.offTmpId + gOff, OUT_ID + uOff, bytes);
    CopyUbToGmBytes(ws.buildBase, ws.offTmpCid + gOff, OUT_CID + uOff, bytes);
}

static __aicore__ __attribute__((always_inline)) inline void Stage1AScalarScatterAtoms(
    int32_t atomStart, int32_t cnt, __ubuf__ int32_t* curArr)
{
    using namespace s1a_ub;
    const __ubuf__ float* px = UbF32(X);
    const __ubuf__ float* py = UbF32(Y);
    const __ubuf__ float* pz = UbF32(Z);
    const __ubuf__ int32_t* pcid = UbI32(CID);
    const __ubuf__ int32_t* pbk = UbI32(PID);
    __ubuf__ float* ox = UbF32(OUT_X);
    __ubuf__ float* oy = UbF32(OUT_Y);
    __ubuf__ float* oz = UbF32(OUT_Z);
    __ubuf__ int32_t* oi = UbI32(OUT_ID);
    __ubuf__ int32_t* oc = UbI32(OUT_CID);
    for (int32_t k = 0; k < cnt; ++k) {
        int32_t d = curArr[pbk[k]]++;
        ox[d] = px[k]; oy[d] = py[k]; oz[d] = pz[k];
        oi[d] = atomStart + k; oc[d] = pcid[k];
    }
}

static __aicore__ __attribute__((always_inline)) inline void Stage1ASlowScatterChunk(
    const BucketScheme& bs, const T2WsLayout& ws, int32_t atomStart, int32_t cnt,
    int32_t cores, bool useLut)
{
    using namespace s1a_ub;
    __ubuf__ int32_t* bCurArr = UbI32(BCUR);
    const __ubuf__ uint32_t* pLut = UbU32(LUT);
    __ubuf__ int32_t* lCnt = UbI32(LCNT);
    __ubuf__ int32_t* lCur = UbI32(LCUR);
    __ubuf__ int32_t* lOff = UbI32(LOFF);
    for (int32_t k = 0; k < cores; ++k) lCnt[k] = 0;
    const __ubuf__ int32_t* pcid = UbI32(CID);
    __ubuf__ int32_t* pbk = UbI32(PID);
    for (int32_t k = 0; k < cnt; ++k) {
        int32_t bk = useLut ? static_cast<int32_t>(pLut[pbk[k]]) : CellToBucket(bs, pcid[k]);
        pbk[k] = bk;
        ++lCnt[bk];
    }
    int32_t lr = 0;
    for (int32_t k = 0; k < cores; ++k) {
        lOff[k] = lr; lCur[k] = lr;
        lr += (lCnt[k] + 7) & ~7;
    }
    Stage1AScalarScatterAtoms(atomStart, cnt, lCur);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
    for (int32_t k = 0; k < cores; ++k) {
        if (lCnt[k] > 0) {
            Stage1AWriteTmpToGm(ws, bCurArr[k], static_cast<uint32_t>(lOff[k]) * 4u,
                                static_cast<uint32_t>(lCnt[k]) * 4u);
            bCurArr[k] += lCnt[k];
        }
    }
    SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
}

__attribute__((noinline)) __aicore__ inline void Stage1ASlowFallback(
    const FastBox& fb, const BucketScheme& bs, const T2WsLayout& ws,
    GM_ADDR posGm, int64_t posBatchByte,
    const int32_t ns[3], int32_t a0, int32_t myAtoms, int32_t tmpMyBase,
    int32_t cores, bool useLut, bool& myInUnitBox)
{
    using namespace s1a_ub;
    __ubuf__ int32_t* bCntArr = UbI32(BCNT);
    __ubuf__ int32_t* bOffArr = UbI32(BOFF);
    __ubuf__ int32_t* bCurArr = UbI32(BCUR);
    const __ubuf__ uint32_t* pLut = UbU32(LUT);
    for (int32_t off = 0; off < myAtoms; off += 2048) {
        int32_t cnt = myAtoms - off;
        if (cnt > 2048) cnt = 2048;
        Stage1ALoadChunkCellIds(fb, posGm, posBatchByte, ns, a0 + off, cnt, myInUnitBox);
        const __ubuf__ int32_t* pcid = UbI32(CID);
        const __ubuf__ int32_t* ppid = UbI32(PID);
        for (int32_t k = 0; k < cnt; ++k) {
            int32_t bk = useLut ? static_cast<int32_t>(pLut[ppid[k]]) : CellToBucket(bs, pcid[k]);
            ++bCntArr[bk];
        }
    }
    int32_t run = 0;
    for (int32_t k = 0; k < cores; ++k) {
        bOffArr[k] = tmpMyBase + run;
        bCurArr[k] = tmpMyBase + run;
        run += (bCntArr[k] + 7) & ~7;
    }
    for (int32_t off = 0; off < myAtoms; off += 2048) {
        int32_t cnt = myAtoms - off;
        if (cnt > 2048) cnt = 2048;
        Stage1ALoadChunkCellIds(fb, posGm, posBatchByte, ns, a0 + off, cnt, myInUnitBox);
        Stage1ASlowScatterChunk(bs, ws, a0 + off, cnt, cores, useLut);
    }
    set_mask_norm();
    ResetMaskAll();
}

namespace s1b_ub {
static constexpr int32_t MAX_A = 3584;
static constexpr int32_t MAX_C = 2304;
static constexpr uint32_t IN_X = 0x0400u;
static constexpr uint32_t IN_Y = 0x3C00u;
static constexpr uint32_t IN_Z = 0x7400u;
static constexpr uint32_t IN_ID = 0xAC00u;
static constexpr uint32_t IN_CID = 0xE400u;
static constexpr uint32_t SORT_A = 0x11C00u;
static constexpr uint32_t SORT_B = 0x18C00u;
static constexpr uint32_t OUT_X = 0x11C00u;
static constexpr uint32_t OUT_Y = 0x15400u;
static constexpr uint32_t OUT_Z = 0x18C00u;
static constexpr uint32_t OUT_ID = 0x1C400u;
static constexpr uint32_t BYTE_OFF = 0x1FC00u;
static constexpr uint32_t T0 = 0x23400u;
static constexpr uint32_t ALL_CNT = 0x26C00u;
static constexpr uint32_t ALL_OFF = 0x29000u;
static constexpr uint32_t CCUR = 0x2B400u;
static constexpr uint32_t T1 = 0x2B400u;
static constexpr uint32_t FLAGS = 0x2D800u;
static constexpr uint32_t M_EVEN = 0x2DE00u;
static constexpr uint32_t M_ODD = 0x2E200u;
static constexpr uint32_t SHIFT1 = 0x2E600u;
static constexpr uint32_t CMP0 = 0x2E800u;
static constexpr uint32_t SRCCNT = 0x2EA00u;
static constexpr uint32_t SRCOFF = 0x2EB00u;
static constexpr uint32_t SRCBASE = 0x2EC00u;
static_assert(IN_ID + 14336u <= 65536u, "S1B vgather sources must be < 64 KiB");
static_assert(SRCBASE + 256u <= MAX_UB_BYTES, "S1B UB overflow");
}  // namespace s1b_ub

static __aicore__ __attribute__((always_inline)) inline void Stage1BSlowCountChunk(
    const T2WsLayout& ws, int32_t gStart, int32_t cnt, int32_t subLo, int32_t subHi)
{
    using namespace s1b_ub;
    __ubuf__ int32_t* cCnt = UbI32(ALL_CNT);
    CopyGmToUbBytes(ws.buildBase, ws.offTmpCid + static_cast<int64_t>(gStart) * 4LL,
                    IN_CID, static_cast<uint32_t>(cnt) * 4u);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const __ubuf__ int32_t* pcid = UbI32(IN_CID);
    for (int32_t k = 0; k < cnt; ++k) {
        int32_t cc = pcid[k];
        if (cc >= subLo && cc < subHi) ++cCnt[cc - subLo];
    }
}

static __aicore__ __attribute__((always_inline)) inline void Stage1BSlowCountRange(
    const T2WsLayout& ws, int32_t cores, int32_t subLo, int32_t subHi, int32_t subLen)
{
    using namespace s1b_ub;
    const __ubuf__ int32_t* srcCnt = UbI32(SRCCNT);
    const __ubuf__ int32_t* srcOff = UbI32(SRCOFF);
    __ubuf__ int32_t* cCnt = UbI32(ALL_CNT);
    for (int32_t m = 0; m < subLen; ++m) cCnt[m] = 0;
    for (int32_t src = 0; src < cores; ++src) {
        int32_t sc = srcCnt[src];
        for (int32_t off = 0; off < sc; off += MAX_A) {
            int32_t cnt = sc - off;
            if (cnt > MAX_A) cnt = MAX_A;
            Stage1BSlowCountChunk(ws, srcOff[src] + off, cnt, subLo, subHi);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void Stage1BSlowExpandStride(
    int32_t subP, int32_t nz, int32_t cellStride)
{
    using namespace s1b_ub;
    __ubuf__ int32_t* cCnt = UbI32(ALL_CNT);
    __ubuf__ int32_t* cStartArr = UbI32(ALL_OFF);
    for (int32_t lp = subP - 1; lp >= 0; --lp) {
        int32_t dstB = lp * cellStride, srcB = lp * nz;
        for (int32_t z = cellStride - 1; z >= nz; --z) { cStartArr[dstB + z] = 0; cCnt[dstB + z] = 0; }
        for (int32_t z = nz - 1; z >= 0; --z) {
            cStartArr[dstB + z] = cStartArr[srcB + z];
            cCnt[dstB + z] = cCnt[srcB + z];
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void Stage1BSlowWriteMeta(
    const T2WsLayout& ws, int32_t subLo, int32_t subLen, int32_t nz, int32_t cellStride, bool padCellArr)
{
    using namespace s1b_ub;
    __ubuf__ int32_t* cCnt = UbI32(ALL_CNT);
    __ubuf__ int32_t* cStartArr = UbI32(ALL_OFF);
    if (padCellArr) {
        int32_t subP = subLen / nz;
        int32_t pLo = subLo / nz;
        __ubuf__ int32_t* pLenUb = UbI32(T0);
        for (int32_t lp = 0; lp < subP; ++lp) {
            int32_t sb = lp * nz;
            pLenUb[lp] = (cStartArr[sb + nz - 1] + cCnt[sb + nz - 1]) - cStartArr[sb];
        }
        if (cellStride != nz) Stage1BSlowExpandStride(subP, nz, cellStride);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        int64_t metaOff = static_cast<int64_t>(pLo) * cellStride * 4LL;
        uint32_t metaBytes = static_cast<uint32_t>(subP * cellStride) * 4u;
        CopyUbToGmBytes(ws.compactBase, ws.offCellStart + metaOff, ALL_OFF, metaBytes);
        CopyUbToGmBytes(ws.compactBase, ws.offCellCnt + metaOff, ALL_CNT, metaBytes);
        CopyUbToGmBytes(ws.compactBase, ws.offPencilLen + static_cast<int64_t>(pLo) * 4LL,
                        T0, static_cast<uint32_t>(subP) * 4u);
    } else {
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        CopyUbToGmBytes(ws.compactBase, ws.offCellStart + static_cast<int64_t>(subLo) * 4LL,
                        ALL_OFF, static_cast<uint32_t>(subLen) * 4u);
        CopyUbToGmBytes(ws.compactBase, ws.offCellCnt + static_cast<int64_t>(subLo) * 4LL,
                        ALL_CNT, static_cast<uint32_t>(subLen) * 4u);
    }
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void Stage1BSlowScatterChunk(
    const T2WsLayout& ws, int32_t srcStart, int32_t cnt, int32_t subLo, int32_t subHi)
{
    using namespace s1b_ub;
    __ubuf__ int32_t* cCur = UbI32(CCUR);
    int64_t gOff = static_cast<int64_t>(srcStart) * 4LL;
    uint32_t bytes = static_cast<uint32_t>(cnt) * 4u;
    CopyGmToUbBytes(ws.buildBase, ws.offTmpX + gOff, IN_X, bytes);
    CopyGmToUbBytes(ws.buildBase, ws.offTmpY + gOff, IN_Y, bytes);
    CopyGmToUbBytes(ws.buildBase, ws.offTmpZ + gOff, IN_Z, bytes);
    CopyGmToUbBytes(ws.buildBase, ws.offTmpId + gOff, IN_ID, bytes);
    CopyGmToUbBytes(ws.buildBase, ws.offTmpCid + gOff, IN_CID, bytes);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const __ubuf__ int32_t* pcid = UbI32(IN_CID);
    const __ubuf__ float* ix = UbF32(IN_X);
    const __ubuf__ float* iy = UbF32(IN_Y);
    const __ubuf__ float* iz = UbF32(IN_Z);
    const __ubuf__ int32_t* ii = UbI32(IN_ID);
    for (int32_t k = 0; k < cnt; ++k) {
        int32_t cc = pcid[k];
        if (cc < subLo || cc >= subHi) continue;
        int32_t dstPos = cCur[cc - subLo]++;
        UbF32(OUT_X)[0] = ix[k]; UbF32(OUT_Y)[0] = iy[k];
        UbF32(OUT_Z)[0] = iz[k]; UbI32(OUT_ID)[0] = ii[k];
        SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
        int64_t dOff = static_cast<int64_t>(dstPos) * 4LL;
        CopyUbToGmBytes(ws.compactBase, ws.offSortedX + dOff, OUT_X, 4u);
        CopyUbToGmBytes(ws.compactBase, ws.offSortedY + dOff, OUT_Y, 4u);
        CopyUbToGmBytes(ws.compactBase, ws.offSortedZ + dOff, OUT_Z, 4u);
        CopyUbToGmBytes(ws.compactBase, ws.offSortedId + dOff, OUT_ID, 4u);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
    }
}

static __aicore__ __attribute__((always_inline)) inline void Stage1BSlowScatterAllSrcs(
    const T2WsLayout& ws, int32_t cores, int32_t subLo, int32_t subHi)
{
    using namespace s1b_ub;
    const __ubuf__ int32_t* srcCnt = UbI32(SRCCNT);
    const __ubuf__ int32_t* srcOff = UbI32(SRCOFF);
    for (int32_t src = 0; src < cores; ++src) {
        int32_t sc = srcCnt[src];
        for (int32_t off = 0; off < sc; off += MAX_A) {
            int32_t cnt = sc - off;
            if (cnt > MAX_A) cnt = MAX_A;
            Stage1BSlowScatterChunk(ws, srcOff[src] + off, cnt, subLo, subHi);
        }
    }
}

__attribute__((noinline)) __aicore__ inline void Stage1BSlowFallback(
    const T2WsLayout& ws, int32_t cores, int32_t cStart, int32_t myCells, int32_t globalBase,
    int32_t nz, int32_t cellStride, bool padCellArr)
{
    using namespace s1b_ub;
    int32_t runGlobal = globalBase;
    int32_t stepCells = padCellArr ? ((MAX_C / cellStride) * nz) : MAX_C;
    if (stepCells < nz) stepCells = nz;
    for (int32_t cSub = 0; cSub < myCells; cSub += stepCells) {
        int32_t subLen = myCells - cSub;
        if (subLen > stepCells) subLen = stepCells;
        int32_t subLo = cStart + cSub;
        int32_t subHi = subLo + subLen;
        Stage1BSlowCountRange(ws, cores, subLo, subHi, subLen);
        __ubuf__ int32_t* cCnt = UbI32(ALL_CNT);
        __ubuf__ int32_t* cStartArr = UbI32(ALL_OFF);
        __ubuf__ int32_t* cCur = UbI32(CCUR);
        for (int32_t m = 0; m < subLen; ++m) {
            cStartArr[m] = runGlobal;
            cCur[m] = runGlobal;
            runGlobal += cCnt[m];
        }
        Stage1BSlowWriteMeta(ws, subLo, subLen, nz, cellStride, padCellArr);
        Stage1BSlowScatterAllSrcs(ws, cores, subLo, subHi);
    }
}

}  // namespace neighbor_v5
