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

static __aicore__ __attribute__((always_inline)) inline void Stage1BReduceColTotals(
    int32_t cores, int32_t coresPad)
{
    using namespace s1b_ub;
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    set_mask_norm();
    uint64_t colM = (coresPad >= 64) ? ~0ULL : ((1ULL << static_cast<uint32_t>(coresPad)) - 1ULL);
    set_vector_mask(0ULL, colM);
    vector_dup(UbI32(T0), 0, 1, 1, 1, 8, 8);
    vector_dup(UbI32(T1), 0, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    int32_t src = 0;
    for (; src + 1 < cores; src += 2) {
        vadd(UbI32(T0), UbI32(T0), UbI32(ALL_CNT + static_cast<uint32_t>(src * coresPad) * 4u), 1, 1, 1, 1, 8, 8, 8);
        vadd(UbI32(T1), UbI32(T1), UbI32(ALL_CNT + static_cast<uint32_t>((src + 1) * coresPad) * 4u), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (src < cores) {
        vadd(UbI32(T0), UbI32(T0), UbI32(ALL_CNT + static_cast<uint32_t>(src * coresPad) * 4u), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vadd(UbI32(T0), UbI32(T0), UbI32(T1), 1, 1, 1, 1, 8, 8, 8);
    ResetMaskAll();
    SetFlag<HardEvent::V_S>(EVENT_ID1);
}

static __aicore__ __attribute__((always_inline)) inline void Stage1BLoadAndPrefixCols(
    const T2WsLayout& ws, int32_t cid, int32_t cores, int32_t coresPad,
    bool& allInUnitBox, int32_t& globalBase, int32_t& myBucketTotal, int32_t& myPaddedTotal)
{
    using namespace s1b_ub;
    uint32_t matBytes = static_cast<uint32_t>(cores * coresPad) * 4u;
    CopyGmToUbBytes(ws.buildBase, ws.offChunkCnt, ALL_CNT, matBytes);
    CopyGmToUbBytes(ws.buildBase, ws.offChunkOff, ALL_OFF, matBytes);
    CopyGmToUbBytes(ws.compactBase, ws.offFlags, FLAGS, static_cast<uint32_t>(cores) * 32u);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if (cid > 0) Stage1BReduceColTotals(cores, coresPad);
    else WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    for (int32_t p = 0; p < cores; ++p) {
        if (UbI32(FLAGS)[p * 8] == 0) allInUnitBox = false;
    }
    const __ubuf__ int32_t* pCnt = UbI32(ALL_CNT);
    const __ubuf__ int32_t* pOff = UbI32(ALL_OFF);
    myPaddedTotal = 0;
    for (int32_t src = 0; src < cores; ++src) {
        int32_t sc = pCnt[src * coresPad + cid];
        UbI32(SRCCNT)[src] = sc;
        UbI32(SRCOFF)[src] = pOff[src * coresPad + cid];
        UbI32(SRCBASE)[src] = myPaddedTotal;
        myBucketTotal += sc;
        myPaddedTotal += (sc + 7) & ~7;
    }
    if (cid > 0) {
        WaitFlag<HardEvent::V_S>(EVENT_ID1);
        for (int32_t bk = 0; bk < cid; ++bk) globalBase += (UbI32(T0)[bk] + 7) & ~7;
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
    }
}

static __aicore__ __attribute__((always_inline)) inline void Stage1BFastInitMasks(
    int32_t cores, int32_t myCells, int32_t padTot)
{
    using namespace s1b_ub;
    const __ubuf__ int32_t* srcCnt = UbI32(SRCCNT);
    const __ubuf__ int32_t* srcBase = UbI32(SRCBASE);
    set_mask_norm();
    ResetMaskAll();
    vector_dup(UbU32(CMP0), 0u, 2, 1, 1, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID1);
    WaitFlag<HardEvent::V_S>(EVENT_ID1);
    __ubuf__ uint64_t* pValidM = UbU64(CMP0);
    int32_t curW = -1;
    uint64_t curBits = 0ULL;
    for (int32_t src = 0; src < cores; ++src) {
        if (srcCnt[src] > 0) EmitMonotonicBitRange(pValidM, curW, curBits, srcBase[src], srcCnt[src]);
    }
    if (curW >= 0) pValidM[curW] = curBits;
    __ubuf__ uint64_t* pSh = UbU64(SHIFT1);
    pSh[0] = 0xFFFFFFFFFFFFFFFEULL;
    for (int32_t k = 1; k < 56; ++k) pSh[k] = 0xFFFFFFFFFFFFFFFFULL;
    set_mask_norm();
    ResetMaskAll();
    vector_dup(UbI32(M_EVEN), 0x55555555, 4, 1, 1, 8, 8);
    vector_dup(UbI32(M_ODD), static_cast<int32_t>(0xAAAAAAAAu), 4, 1, 1, 8, 8);
    vector_dup(UbI32(ALL_CNT), 0, static_cast<uint8_t>((myCells + 63) >> 6), 1, 1, 8, 8);
    vector_dup(UbU32(FLAGS), CMP0, 1, 1, 1, 8, 0);
    vector_dup(UbF32(T1), -static_cast<float>(myCells), 1, 1, 1, 8, 8);
    BuildIotaI32AndF32(BYTE_OFF, 0xFFFFFFFFu, padTot);
    set_cmpmask(UbU32(FLAGS));
}

static __aicore__ __attribute__((always_inline)) inline uint32_t Stage1BFastLoadAndSort(
    const T2WsLayout& ws, int32_t cores, int32_t cStart, int32_t myCells, int32_t myPaddedTotal)
{
    using namespace s1b_ub;
    const __ubuf__ int32_t* srcCnt = UbI32(SRCCNT);
    const __ubuf__ int32_t* srcOff = UbI32(SRCOFF);
    const __ubuf__ int32_t* srcBase = UbI32(SRCBASE);
    for (int32_t src = 0; src < cores; ++src) {
        int32_t sc = srcCnt[src];
        if (sc <= 0) continue;
        uint32_t uOff = static_cast<uint32_t>(srcBase[src]) * 4u;
        int64_t gOff = static_cast<int64_t>(srcOff[src]) * 4LL;
        uint32_t bytes = static_cast<uint32_t>(sc) * 4u;
        CopyGmToUbBytes(ws.buildBase, ws.offTmpX + gOff, IN_X + uOff, bytes);
        CopyGmToUbBytes(ws.buildBase, ws.offTmpY + gOff, IN_Y + uOff, bytes);
        CopyGmToUbBytes(ws.buildBase, ws.offTmpZ + gOff, IN_Z + uOff, bytes);
        CopyGmToUbBytes(ws.buildBase, ws.offTmpId + gOff, IN_ID + uOff, bytes);
        CopyGmToUbBytes(ws.buildBase, ws.offTmpCid + gOff, IN_CID + uOff, bytes);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    int32_t padTot = (myPaddedTotal + 63) & ~63;
    uint8_t pReps = static_cast<uint8_t>(padTot >> 6);
    Stage1BFastInitMasks(cores, myCells, padTot);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    vadds(UbI32(T0), UbI32(IN_CID), -cStart, pReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_s322f32(UbF32(T0), UbI32(T0), pReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32(T0), UbF32(T0), -1.0f, pReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32(T0), UbF32(T0), UbF32(T1), pReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
    pipe_barrier(PIPE_V);
    return HardwareSortPairs(T0, BYTE_OFF, SORT_A, SORT_B, myPaddedTotal);
}

static __aicore__ __attribute__((always_inline)) inline void Stage1BFastDetectTrans(
    int32_t myBucketTotal, uint8_t bReps)
{
    using namespace s1b_ub;
    if (myBucketTotal <= 1) return;
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(myBucketTotal));
    vreducev2(UbU32(IN_CID), UbU32(T0), UbU32(SHIFT1), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vsub(UbF32(IN_CID), UbF32(IN_CID), UbF32(T0), bReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(UbU8(CMP0), UbF32(IN_CID), -0.5f, bReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(myBucketTotal - 1));
    vreducev2(UbU32(T1), UbU32(T0), UbU32(CMP0), 1, 1, 0, 8, 0);
    vreducev2(UbU32(IN_CID), UbU32(BYTE_OFF), UbU32(CMP0), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
}

static __aicore__ __attribute__((always_inline)) inline void Stage1BFastUnpackAndWrite(
    const T2WsLayout& ws, uint32_t sortedOff, int32_t myBucketTotal, int32_t globalBase)
{
    using namespace s1b_ub;
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(myBucketTotal * 2));
    vreducev2(UbU32(T0), UbU32(sortedOff), UbU32(M_EVEN), 1, 1, 0, 8, 0);
    vreducev2(UbU32(IN_CID), UbU32(sortedOff), UbU32(M_ODD), 1, 1, 0, 8, 0);
    set_mask_norm();
    int32_t bPad64 = (myBucketTotal + 63) & ~63;
    uint8_t bReps = static_cast<uint8_t>(bPad64 >> 6);
    if (bPad64 > myBucketTotal) {
        pipe_barrier(PIPE_V);
        int32_t lastBlk = bPad64 - 64;
        set_vector_mask(0ULL, (~0ULL) << static_cast<uint32_t>(myBucketTotal - lastBlk));
        vector_dup(UbI32(IN_CID + static_cast<uint32_t>(lastBlk) * 4u), 0, 1, 1, 1, 8, 8);
    }
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vadd(UbI32(IN_CID), UbI32(IN_CID), UbI32(IN_CID), bReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbI32(IN_CID), UbI32(IN_CID), UbI32(IN_CID), bReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vgather(UbU32(OUT_X), UbU32(IN_CID), IN_X, 8, bReps);
    vgather(UbU32(OUT_Y), UbU32(IN_CID), IN_Y, 8, bReps);
    vgather(UbU32(OUT_Z), UbU32(IN_CID), IN_Z, 8, bReps);
    vgather(UbU32(OUT_ID), UbU32(IN_CID), IN_ID, 8, bReps);
    pipe_barrier(PIPE_V);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    Stage1BFastDetectTrans(myBucketTotal, bReps);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    int64_t gOff = static_cast<int64_t>(globalBase) * 4LL;
    uint32_t bytes = static_cast<uint32_t>((myBucketTotal + 7) & ~7) * 4u;
    CopyUbToGmBytes(ws.compactBase, ws.offSortedX + gOff, OUT_X, bytes);
    CopyUbToGmBytes(ws.compactBase, ws.offSortedY + gOff, OUT_Y, bytes);
    CopyUbToGmBytes(ws.compactBase, ws.offSortedZ + gOff, OUT_Z, bytes);
    CopyUbToGmBytes(ws.compactBase, ws.offSortedId + gOff, OUT_ID, bytes);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline int32_t ClampCellIdx(float negKey, int32_t myCells)
{
    int32_t lc = static_cast<int32_t>(-negKey + 0.5f);
    if (lc < 0) return 0;
    if (lc >= myCells) return myCells - 1;
    return lc;
}

static __aicore__ __attribute__((always_inline)) inline void Stage1BFastCountCells(
    int32_t myBucketTotal, int32_t myCells)
{
    using namespace s1b_ub;
    __ubuf__ int32_t* cCnt = UbI32(ALL_CNT);
    int32_t nTrans = (myBucketTotal > 1) ? static_cast<int32_t>(get_rsvd_cnt()) : 0;
    const __ubuf__ int32_t* pPos = UbI32(IN_CID);
    const __ubuf__ float* pKey = UbF32(T1);
    int32_t prevStart = 0;
    int32_t t = 0;
    for (; t + 3 < nTrans; t += 4) {
        int32_t e0 = pPos[t] + 1, e1 = pPos[t + 1] + 1, e2 = pPos[t + 2] + 1, e3 = pPos[t + 3] + 1;
        cCnt[ClampCellIdx(pKey[t], myCells)] = e0 - prevStart; prevStart = e0;
        cCnt[ClampCellIdx(pKey[t + 1], myCells)] = e1 - prevStart; prevStart = e1;
        cCnt[ClampCellIdx(pKey[t + 2], myCells)] = e2 - prevStart; prevStart = e2;
        cCnt[ClampCellIdx(pKey[t + 3], myCells)] = e3 - prevStart; prevStart = e3;
    }
    for (; t < nTrans; ++t) {
        int32_t endPos = pPos[t] + 1;
        cCnt[ClampCellIdx(pKey[t], myCells)] = endPos - prevStart;
        prevStart = endPos;
    }
    cCnt[ClampCellIdx(UbF32(T0)[myBucketTotal - 1], myCells)] = myBucketTotal - prevStart;
}

static __aicore__ __attribute__((always_inline)) inline void Stage1BFastBuildMetaPad(
    int32_t myPencils, int32_t nz, int32_t cellStride, int32_t globalBase,
    uint32_t& startSrcUb, uint32_t& cntSrcUb)
{
    using namespace s1b_ub;
    __ubuf__ int32_t* cCnt = UbI32(ALL_CNT);
    __ubuf__ int32_t* cStartArr = UbI32(ALL_OFF);
    __ubuf__ int32_t* pLenUb = UbI32(T0);
    int32_t run = 0;
    if (cellStride != nz) {
        startSrcUb = IN_X;
        cntSrcUb = IN_Y;
        __ubuf__ int32_t* dstS = UbI32(IN_X);
        __ubuf__ int32_t* dstC = UbI32(IN_Y);
        for (int32_t lp = 0; lp < myPencils; ++lp) {
            int32_t srcB = lp * nz, dstB = lp * cellStride, startRun = run;
            int32_t z = 0;
            for (; z + 3 < nz; z += 4) {
                int32_t v0 = cCnt[srcB + z], v1 = cCnt[srcB + z + 1], v2 = cCnt[srcB + z + 2], v3 = cCnt[srcB + z + 3];
                dstS[dstB + z] = globalBase + run; dstC[dstB + z] = v0; run += v0;
                dstS[dstB + z + 1] = globalBase + run; dstC[dstB + z + 1] = v1; run += v1;
                dstS[dstB + z + 2] = globalBase + run; dstC[dstB + z + 2] = v2; run += v2;
                dstS[dstB + z + 3] = globalBase + run; dstC[dstB + z + 3] = v3; run += v3;
            }
            for (; z < nz; ++z) {
                int32_t v = cCnt[srcB + z];
                dstS[dstB + z] = globalBase + run; dstC[dstB + z] = v; run += v;
            }
            for (int32_t zp = nz; zp < cellStride; ++zp) { dstS[dstB + zp] = 0; dstC[dstB + zp] = 0; }
            pLenUb[lp] = run - startRun;
        }
        return;
    }
    for (int32_t lp = 0; lp < myPencils; ++lp) {
        int32_t sb = lp * nz, startRun = run, z = 0;
        for (; z + 3 < nz; z += 4) {
            int32_t v0 = cCnt[sb + z], v1 = cCnt[sb + z + 1], v2 = cCnt[sb + z + 2], v3 = cCnt[sb + z + 3];
            cStartArr[sb + z] = globalBase + run; run += v0;
            cStartArr[sb + z + 1] = globalBase + run; run += v1;
            cStartArr[sb + z + 2] = globalBase + run; run += v2;
            cStartArr[sb + z + 3] = globalBase + run; run += v3;
        }
        for (; z < nz; ++z) { cStartArr[sb + z] = globalBase + run; run += cCnt[sb + z]; }
        pLenUb[lp] = run - startRun;
    }
}

static __aicore__ __attribute__((always_inline)) inline void Stage1BFastWriteMeta(
    const T2WsLayout& ws, int32_t cStart, int32_t myCells, int32_t nz, int32_t cellStride,
    int32_t metaElems, int32_t globalBase, bool padCellArr)
{
    using namespace s1b_ub;
    uint32_t startSrcUb = ALL_OFF, cntSrcUb = ALL_CNT;
    if (padCellArr) {
        Stage1BFastBuildMetaPad(myCells / nz, nz, cellStride, globalBase, startSrcUb, cntSrcUb);
    } else {
        __ubuf__ int32_t* cCnt = UbI32(ALL_CNT);
        __ubuf__ int32_t* cStartArr = UbI32(ALL_OFF);
        int32_t run = 0, m = 0;
        for (; m + 3 < myCells; m += 4) {
            int32_t v0 = cCnt[m], v1 = cCnt[m + 1], v2 = cCnt[m + 2], v3 = cCnt[m + 3];
            cStartArr[m] = globalBase + run; run += v0;
            cStartArr[m + 1] = globalBase + run; run += v1;
            cStartArr[m + 2] = globalBase + run; run += v2;
            cStartArr[m + 3] = globalBase + run; run += v3;
        }
        for (; m < myCells; ++m) { cStartArr[m] = globalBase + run; run += cCnt[m]; }
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    if (padCellArr) {
        int32_t p0 = cStart / nz, myPencils = myCells / nz;
        int64_t metaOff = static_cast<int64_t>(p0) * cellStride * 4LL;
        uint32_t metaBytes = static_cast<uint32_t>(metaElems) * 4u;
        CopyUbToGmBytes(ws.compactBase, ws.offCellStart + metaOff, startSrcUb, metaBytes);
        CopyUbToGmBytes(ws.compactBase, ws.offCellCnt + metaOff, cntSrcUb, metaBytes);
        CopyUbToGmBytes(ws.compactBase, ws.offPencilLen + static_cast<int64_t>(p0) * 4LL,
                        T0, static_cast<uint32_t>(myPencils) * 4u);
    } else {
        CopyUbToGmBytes(ws.compactBase, ws.offCellStart + static_cast<int64_t>(cStart) * 4LL,
                        startSrcUb, static_cast<uint32_t>(myCells) * 4u);
        CopyUbToGmBytes(ws.compactBase, ws.offCellCnt + static_cast<int64_t>(cStart) * 4LL,
                        cntSrcUb, static_cast<uint32_t>(myCells) * 4u);
    }
}

__attribute__((noinline)) __aicore__ inline void Stage1BExecute(
    const T2WsLayout& ws, T2StageParams& sp)
{
    using namespace s1b_ub;
    bool padCellArr = (sp.padCellArr != 0);
    bool allInUnitBox = true;
    int32_t globalBase = 0, myBucketTotal = 0, myPaddedTotal = 0;
    Stage1BLoadAndPrefixCols(ws, sp.cid, sp.cores, sp.coresPad,
                             allInUnitBox, globalBase, myBucketTotal, myPaddedTotal);
    int32_t metaElems = padCellArr ? ((sp.myCells / sp.ns[2]) * sp.cellStride) : sp.myCells;
    if (sp.myCells > 0 && myPaddedTotal <= MAX_A && metaElems <= MAX_C) {
        if (myBucketTotal == 0) {
            for (int32_t m = 0; m < sp.myCells; ++m) {
                UbI32(ALL_CNT)[m] = 0;
                UbI32(ALL_OFF)[m] = globalBase;
            }
        } else {
            uint32_t sortedOff = Stage1BFastLoadAndSort(ws, sp.cores, sp.cStart, sp.myCells, myPaddedTotal);
            Stage1BFastUnpackAndWrite(ws, sortedOff, myBucketTotal, globalBase);
            Stage1BFastCountCells(myBucketTotal, sp.myCells);
        }
        Stage1BFastWriteMeta(ws, sp.cStart, sp.myCells, sp.ns[2], sp.cellStride,
                             metaElems, globalBase, padCellArr);
    } else if (sp.myCells > 0) {
        Stage1BSlowFallback(ws, sp.cores, sp.cStart, sp.myCells, globalBase,
                            sp.ns[2], sp.cellStride, padCellArr);
    }
    sp.allInUnitBox = allInUnitBox ? 1 : 0;
    sp.globalBase = globalBase;
    sp.myBucketTotal = myBucketTotal;
}

}  // namespace neighbor_v5
