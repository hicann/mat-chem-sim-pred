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

static __aicore__ __attribute__((always_inline)) inline void HardwareSortInitBitsort(
    uint32_t scoresOff, uint32_t idxOff, uint32_t sortAOff, uint32_t sortBOff,
    int32_t cnt, int32_t pad32, int32_t n32)
{
    if (pad32 > cnt) {
        uint32_t padBytes = static_cast<uint32_t>(pad32) * 4u;
        uint8_t pReps = static_cast<uint8_t>((pad32 + 63) >> 6);
        vector_dup(UbF32(sortBOff), NegInfF(), pReps, 1, 1, 8, 8);
        vector_dup(UbI32(sortBOff + padBytes), 0x7fffffff, pReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(cnt));
        vadds(UbF32(sortBOff), UbF32(scoresOff), 0.0f, 1, 1, 1, 8, 8);
        vadds(UbI32(sortBOff + padBytes), UbI32(idxOff), 0, 1, 1, 1, 8, 8);
        set_mask_norm();
        ResetMaskAll();
        pipe_barrier(PIPE_V);
        vbitsort(UbF32(sortAOff), UbF32(sortBOff), UbU32(sortBOff + padBytes), n32);
    } else {
        vbitsort(UbF32(sortAOff), UbF32(scoresOff), UbU32(idxOff), n32);
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void HardwareSortMrg4(
    uint32_t dstOff, uint32_t srcOff, uint32_t runBytes,
    int32_t runLen, int32_t lastLen, int32_t quads)
{
    __ubuf__ float* addr[4] = {
        UbF32(srcOff),
        UbF32(srcOff + runBytes),
        UbF32(srcOff + 2u * runBytes),
        UbF32(srcOff + 3u * runBytes)
    };
    uint64_t l = static_cast<uint64_t>(static_cast<uint16_t>(runLen));
    uint64_t lt = static_cast<uint64_t>(static_cast<uint16_t>(lastLen));
    uint64_t src1 = l | (l << 16) | (l << 32) | (lt << 48);
    uint64_t cfg = static_cast<uint64_t>(quads & 0xFF) | (0xFULL << 8);
    vmrgsort4(UbF32(dstOff), addr, src1, cfg);
}

static __aicore__ __attribute__((always_inline)) inline void HardwareSortFullQuads(
    uint32_t curSrc, uint32_t curDst, uint32_t runBytes,
    int32_t runLen, int32_t lastRunLen, int32_t fullQuads, int32_t remRuns,
    int32_t& nextLastRunLen)
{
    if (remRuns == 0 && lastRunLen != runLen) {
        int32_t eqQuads = fullQuads - 1;
        if (eqQuads > 0) {
            HardwareSortMrg4(curDst, curSrc, runBytes, runLen, runLen, eqQuads);
            pipe_barrier(PIPE_V);
        }
        uint32_t baseOff = static_cast<uint32_t>(eqQuads) * 4u * runBytes;
        HardwareSortMrg4(curDst + baseOff, curSrc + baseOff, runBytes, runLen, lastRunLen, 1);
        nextLastRunLen = 3 * runLen + lastRunLen;
    } else {
        HardwareSortMrg4(curDst, curSrc, runBytes, runLen, runLen, fullQuads);
    }
}

static __aicore__ __attribute__((always_inline)) inline void HardwareSortRemRuns(
    uint32_t curSrc, uint32_t curDst, uint32_t runBytes,
    int32_t runLen, int32_t lastRunLen, int32_t fullQuads, int32_t remRuns,
    int32_t& nextLastRunLen)
{
    if (fullQuads > 0) pipe_barrier(PIPE_V);
    uint32_t baseOff = static_cast<uint32_t>(fullQuads) * 4u * runBytes;
    if (remRuns > 1) {
        __ubuf__ float* addr[4] = {
            UbF32(curSrc + baseOff),
            UbF32(curSrc + baseOff + runBytes),
            (remRuns >= 3) ? UbF32(curSrc + baseOff + 2u * runBytes) : UbF32(curSrc),
            UbF32(curSrc)
        };
        uint64_t l = static_cast<uint64_t>(static_cast<uint16_t>(runLen));
        uint64_t lt = static_cast<uint64_t>(static_cast<uint16_t>(lastRunLen));
        uint64_t src1 = (remRuns == 2) ? (l | (lt << 16)) : (l | (l << 16) | (lt << 32));
        uint64_t vb = (remRuns == 2) ? 0x3ULL : 0x7ULL;
        vmrgsort4(UbF32(curDst + baseOff), addr, src1, 1ULL | (vb << 8));
        nextLastRunLen = (remRuns - 1) * runLen + lastRunLen;
    } else {
        int32_t totalFloats = lastRunLen * 2;
        uint8_t cReps = static_cast<uint8_t>((totalFloats + 63) >> 6);
        ResetMaskAll();
        vadds(UbI32(curDst + baseOff), UbI32(curSrc + baseOff), 0, cReps, 1, 1, 8, 8);
        nextLastRunLen = lastRunLen;
    }
}

__attribute__((noinline)) __aicore__ inline uint32_t HardwareSortPairs(
    uint32_t scoresOff, uint32_t idxOff,
    uint32_t sortAOff, uint32_t sortBOff,
    int32_t cnt)
{
    set_mask_norm();
    ResetMaskAll();
    int32_t pad32 = (cnt + 31) & ~31;
    int32_t n32 = pad32 >> 5;
    HardwareSortInitBitsort(scoresOff, idxOff, sortAOff, sortBOff, cnt, pad32, n32);
    if (n32 == 1) return sortAOff;
    uint32_t curSrc = sortAOff;
    uint32_t curDst = sortBOff;
    int32_t runLen = 32;
    int32_t numRuns = n32;
    int32_t lastRunLen = 32;
    while (numRuns > 1) {
        int32_t fullQuads = numRuns >> 2;
        int32_t remRuns = numRuns & 3;
        uint32_t runBytes = static_cast<uint32_t>(runLen) * 8u;
        int32_t nextLastRunLen = runLen * 4;
        if (fullQuads > 0) {
            HardwareSortFullQuads(curSrc, curDst, runBytes, runLen, lastRunLen, fullQuads, remRuns, nextLastRunLen);
        }
        if (remRuns > 0) {
            HardwareSortRemRuns(curSrc, curDst, runBytes, runLen, lastRunLen, fullQuads, remRuns, nextLastRunLen);
        }
        pipe_barrier(PIPE_V);
        uint32_t tmp = curSrc; curSrc = curDst; curDst = tmp;
        runLen <<= 2;
        lastRunLen = nextLastRunLen;
        numRuns = (numRuns + 3) >> 2;
    }
    return curSrc;
}

static __aicore__ __attribute__((always_inline)) inline void WriteRowAlignedVec(
    __ubuf__ float* dstDist, __ubuf__ int32_t* dstIdx,
    uint32_t srcDistOff, uint32_t srcIdxOff,
    int32_t take, int32_t K, bool padTail)
{
    if (padTail && take < K) {
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(K));
        vector_dup(dstIdx, -1, 1, 1, 1, 8, 8);
        vector_dup(dstDist, PosInfF(), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (take > 0) {
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(take));
        vadds(dstDist, UbF32(srcDistOff), 0.0f, 1, 1, 1, 8, 8);
        vadds(dstIdx, UbI32(srcIdxOff), 0, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    set_mask_norm();
    ResetMaskAll();
}

static __aicore__ __attribute__((always_inline)) inline void WriteRowUnalignedScalar(
    __ubuf__ float* dstDist, __ubuf__ int32_t* dstIdx,
    uint32_t srcDistOff, uint32_t srcIdxOff,
    int32_t take, int32_t K, bool padTail)
{
    const __ubuf__ float* sd = UbF32(srcDistOff);
    const __ubuf__ int32_t* si = UbI32(srcIdxOff);
    for (int32_t k = 0; k < take; ++k) {
        dstIdx[k] = si[k];
        dstDist[k] = sd[k];
    }
    if (padTail) {
        float pinf = PosInfF();
        for (int32_t k = take; k < K; ++k) {
            dstIdx[k] = -1;
            dstDist[k] = pinf;
        }
    }
}

__aicore__ __attribute__((always_inline)) inline void WriteRowFast(
    __ubuf__ float* dstDist, __ubuf__ int32_t* dstIdx,
    uint32_t srcDistOff, uint32_t srcIdxOff,
    int32_t take, int32_t K, bool padTail)
{
    bool aligned32 = ((reinterpret_cast<uint64_t>(dstDist) | reinterpret_cast<uint64_t>(dstIdx)) & 31ULL) == 0ULL;
    if (aligned32) {
        WriteRowAlignedVec(dstDist, dstIdx, srcDistOff, srcIdxOff, take, K, padTail);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    } else {
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        WriteRowUnalignedScalar(dstDist, dstIdx, srcDistOff, srcIdxOff, take, K, padTail);
    }
}

__aicore__ __attribute__((always_inline)) inline void FillEmptyRowFast(
    __ubuf__ float* dstDist, __ubuf__ int32_t* dstIdx, int32_t K)
{
    bool aligned32 = ((reinterpret_cast<uint64_t>(dstDist) | reinterpret_cast<uint64_t>(dstIdx)) & 31ULL) == 0ULL;
    if (aligned32) {
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(K));
        vector_dup(dstIdx, -1, 1, 1, 1, 8, 8);
        vector_dup(dstDist, PosInfF(), 1, 1, 1, 8, 8);
        set_mask_norm();
        ResetMaskAll();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    } else {
        float pinf = PosInfF();
        for (int32_t k = 0; k < K; ++k) {
            dstIdx[k] = -1;
            dstDist[k] = pinf;
        }
    }
}

struct RefineLayout {
    uint32_t sD2;
    uint32_t sIdx;
    uint32_t sX;
    uint32_t sY;
    uint32_t sZ;
    uint32_t sK0;
    uint32_t sK1;
    uint32_t sK2;
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11;
    uint32_t sortA, sortB;
    uint32_t mEven, mOdd;
    uint32_t cmp0, cmp1;
};

struct RefineArgs {
    float xi, yi, zi;
    int32_t mSurv, K;
    bool hasPreK, padTail;
};

static __aicore__ __attribute__((always_inline)) inline bool DetectExactTieInPrefix(
    const RefineLayout& rl, int32_t checkLim)
{
    if (checkLim <= 1) return false;
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(checkLim));
    vreducev2(UbU32(rl.t2), UbU32(rl.t0), UbU32(UB_M_SHIFT1), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    uint8_t gReps = static_cast<uint8_t>((checkLim + 63) >> 6);
    vsub(UbF32(rl.t2), UbF32(rl.t2), UbF32(rl.t0), gReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_le(UbU8(rl.cmp0), UbF32(rl.t2), 0.0f, gReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(checkLim - 1));
    vreducev2(UbU32(rl.t3), UbU32(rl.t2), UbU32(rl.cmp0), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    return (get_rsvd_cnt() > 0u);
}

static __aicore__ __attribute__((always_inline)) inline void InsertSortRangeI32(
    __ubuf__ int32_t* si, int32_t pos, int32_t nxt)
{
    for (int32_t a = pos + 1; a < nxt; ++a) {
        int32_t ki = si[a];
        int32_t b = a - 1;
        while (b >= pos && si[b] > ki) {
            si[b + 1] = si[b];
            --b;
        }
        si[b + 1] = ki;
    }
}

static __aicore__ __attribute__((always_inline)) inline void SortUnpackTieClusters(
    const RefineLayout& rl, int32_t validCnt, int32_t take, int32_t K)
{
    const __ubuf__ float* sd = UbF32(rl.t0);
    __ubuf__ int32_t* si = UbI32(rl.t1);
    int32_t lim = take;
    if (validCnt > K) {
        float cutD = sd[K - 1];
        while (lim < validCnt && sd[lim] == cutD) ++lim;
    }
    int32_t pos = 0;
    while (pos < lim) {
        int32_t nxt = pos + 1;
        float dv = sd[pos];
        while (nxt < lim && sd[nxt] == dv) ++nxt;
        if (nxt - pos > 1) InsertSortRangeI32(si, pos, nxt);
        pos = nxt;
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

__aicore__ __attribute__((always_inline)) inline int32_t UnpackExactD32TopK(
    const RefineLayout& rl, uint32_t sortedOff, int32_t validCnt, int32_t K,
    __ubuf__ float* dstDist, __ubuf__ int32_t* dstIdx, bool padTail)
{
    if (validCnt <= 0) {
        if (padTail) FillEmptyRowFast(dstDist, dstIdx, K);
        return 0;
    }
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(validCnt * 2));
    vreducev2(UbU32(rl.t0), UbU32(sortedOff), UbU32(rl.mEven), 1, 1, 0, 8, 0);
    vreducev2(UbU32(rl.t1), UbU32(sortedOff), UbU32(rl.mOdd), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    uint8_t cReps = static_cast<uint8_t>((validCnt + 63) >> 6);
    vmuls(UbF32(rl.t0), UbF32(rl.t0), -1.0f, cReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmaxs(UbF32(rl.t0), UbF32(rl.t0), 0.0f, cReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    int32_t take = validCnt < K ? validCnt : K;
    int32_t checkLim = (validCnt <= K) ? validCnt : (K + 1);
    if (DetectExactTieInPrefix(rl, checkLim)) {
        SortUnpackTieClusters(rl, validCnt, take, K);
    }
    WriteRowFast(dstDist, dstIdx, rl.t0, rl.t1, take, K, padTail);
    return take;
}

__aicore__ __attribute__((always_inline)) inline void FlushTier1Out(
    GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    uint32_t ubIdx, uint32_t ubDist, uint32_t ubNum,
    int32_t K, int64_t& bufBaseG, int32_t& bufCnt, int64_t nextBaseG)
{
    if (bufCnt <= 0) {
        bufBaseG = nextBaseG;
        return;
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    CopyUbToGmBytes(idxGm, bufBaseG * K * 4LL, ubIdx, static_cast<uint32_t>(bufCnt * K) * 4u);
    CopyUbToGmBytes(distGm, bufBaseG * K * 4LL, ubDist, static_cast<uint32_t>(bufCnt * K) * 4u);
    CopyUbToGmBytes(numGm, bufBaseG * 4LL, ubNum, static_cast<uint32_t>(bufCnt) * 4u);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    bufBaseG = nextBaseG;
    bufCnt = 0;
}

static __aicore__ __attribute__((always_inline)) inline bool ComputeTier1WorkRange(
    int32_t B, int32_t N, int32_t atomUnit, int32_t coresPerBatch,
    int64_t& g0, int64_t& g1, int32_t& bStart, int32_t& bEnd)
{
    int32_t cid = GetBlockIdx();
    int32_t cores = GetBlockNum();
    if (coresPerBatch > 0) {
        int32_t b = cid / coresPerBatch;
        int32_t subCid = cid - b * coresPerBatch;
        if (b >= B) return false;
        int32_t batchUnits = (N + atomUnit - 1) / atomUnit;
        int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(subCid) * batchUnits) / coresPerBatch) * atomUnit;
        int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(subCid + 1) * batchUnits) / coresPerBatch) * atomUnit;
        if (i1 > N) i1 = N;
        if (i0 >= i1) return false;
        g0 = static_cast<int64_t>(b) * N + i0;
        g1 = static_cast<int64_t>(b) * N + i1;
        bStart = b;
        bEnd = b;
        return true;
    }
    int64_t totalAtoms = static_cast<int64_t>(B) * N;
    int64_t totalUnits = (totalAtoms + atomUnit - 1) / atomUnit;
    g0 = ((static_cast<int64_t>(cid) * totalUnits) / cores) * atomUnit;
    g1 = ((static_cast<int64_t>(cid + 1) * totalUnits) / cores) * atomUnit;
    if (g1 > totalAtoms) g1 = totalAtoms;
    if (g0 >= g1) return false;
    bStart = static_cast<int32_t>(g0 / N);
    bEnd = static_cast<int32_t>((g1 - 1) / N);
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void UnpackSortedPairsAbs(
    uint32_t sortedOff, uint32_t dstD, uint32_t dstI,
    uint32_t mEven, uint32_t mOdd, int32_t cnt, uint8_t reps)
{
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(cnt * 2));
    vreducev2(UbU32(dstD), UbU32(sortedOff), UbU32(mEven), 1, 1, 0, 8, 0);
    vreducev2(UbU32(dstI), UbU32(sortedOff), UbU32(mOdd), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vabs(UbF32(dstD), UbF32(dstD), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void UnpackSortedD2AndSqrt(
    uint32_t sortedOff, uint32_t dstD, uint32_t dstI,
    uint32_t mEven, uint32_t mOdd, int32_t cnt, uint8_t reps)
{
    UnpackSortedPairsAbs(sortedOff, dstD, dstI, mEven, mOdd, cnt, reps);
    vsqrt(UbF32(dstD), UbF32(dstD), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

}  // namespace neighbor_v5
