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

struct T2WsLayout {
    GM_ADDR compactBase;
    GM_ADDR buildBase;
    int64_t offSortedX;
    int64_t offSortedY;
    int64_t offSortedZ;
    int64_t offSortedId;
    int64_t offCellStart;
    int64_t offCellCnt;
    int64_t offFlags;
    int64_t offPencilLen;
    int64_t offTmpX;
    int64_t offTmpY;
    int64_t offTmpZ;
    int64_t offTmpId;
    int64_t offTmpCid;
    int64_t offChunkCnt;
    int64_t offChunkOff;
};

struct BucketScheme {
    bool byPencil;
    int32_t nz;
    int32_t pStep;
    int32_t unitCells;
    int32_t numUnits;
    int32_t M;
    int32_t cores;
};

struct T2StageParams {
    int32_t ns[3];
    int32_t cid;
    int32_t cores;
    int32_t coresPad;
    int32_t N;
    int32_t K;
    int32_t a0;
    int32_t myAtoms;
    int32_t cStart;
    int32_t myCells;
    int32_t cellStride;
    int32_t padCellArr;
    int32_t allInUnitBox;
    int32_t globalBase;
    int32_t myBucketTotal;
    int32_t numPairBase;
    int32_t myNumInUb;
    int32_t numRecorded;
};

__aicore__ inline void InitBucketScheme(
    BucketScheme& bs, int32_t nx, int32_t ny, int32_t nz, int32_t cores, bool padCellArr)
{
    bs.nz = nz;
    bs.M = nx * ny * nz;
    bs.cores = cores;
    int32_t numPencils = nx * ny;
    if (padCellArr && numPencils >= cores && nz <= 256) {
        bs.byPencil = true;
        bs.pStep = 1;
        bs.unitCells = nz;
        bs.numUnits = numPencils;
        return;
    }
    int32_t g = 1;
    if ((nz & 7) == 0) g = 8;
    else if ((nz & 3) == 0) g = 4;
    else if ((nz & 1) == 0) g = 2;
    int32_t pStep = 8 / g;
    int32_t numPUnits = (numPencils + pStep - 1) / pStep;
    if (numPUnits >= cores && nz <= 256) {
        bs.byPencil = true;
        bs.pStep = pStep;
        bs.unitCells = pStep * nz;
        bs.numUnits = numPUnits;
    } else {
        bs.byPencil = false;
        bs.pStep = 1;
        bs.unitCells = 8;
        bs.numUnits = (bs.M + 7) >> 3;
        if (bs.numUnits < 1) bs.numUnits = 1;
    }
}

__aicore__ inline int32_t CellToBucket(const BucketScheme& bs, int32_t c)
{
    int32_t u = bs.byPencil ? (c / bs.unitCells) : (c >> 3);
    int32_t bk = static_cast<int32_t>((static_cast<int64_t>(u) * bs.cores) / bs.numUnits);
    if (bk >= bs.cores) bk = bs.cores - 1;
    return bk;
}

__aicore__ inline void BucketCellRange(const BucketScheme& bs, int32_t bk, int32_t& cStart, int32_t& cEnd)
{
    int32_t u0 = static_cast<int32_t>((static_cast<int64_t>(bk) * bs.numUnits + bs.cores - 1) / bs.cores);
    int32_t u1 = static_cast<int32_t>((static_cast<int64_t>(bk + 1) * bs.numUnits + bs.cores - 1) / bs.cores);
    cStart = u0 * bs.unitCells;
    cEnd = u1 * bs.unitCells;
    if (bk == bs.cores - 1 || cEnd > bs.M) cEnd = bs.M;
    if (cStart > bs.M) cStart = bs.M;
}

static __aicore__ __attribute__((always_inline)) inline float ComputeInvNormApprox(float norm2)
{
    if (norm2 <= 0.0f) return 1.0f;
    union { float f; uint32_t u; } cvt;
    cvt.f = norm2;
    cvt.u = 0x5f3759dfu - (cvt.u >> 1);
    float invNorm = cvt.f;
    for (int32_t it = 0; it < 4; ++it) {
        invNorm = invNorm * (1.5f - 0.5f * norm2 * invNorm * invNorm);
    }
    return invNorm;
}

__aicore__ inline void ComputeGridDims(const FastBox& fb, int32_t N, int32_t ns[3])
{
    for (int32_t t = 0; t < 3; ++t) {
        float c0 = fb.inv[t], c1 = fb.inv[t + 3], c2 = fb.inv[t + 6];
        float invNorm = ComputeInvNormApprox(c0 * c0 + c1 * c1 + c2 * c2);
        int32_t g = static_cast<int32_t>(invNorm / (fb.rc * 1.0002f));
        ns[t] = (g < 1) ? 1 : g;
    }
    int32_t mMax = N / 2;
    if (mMax > MAX_CELLS) mMax = MAX_CELLS;
    if (mMax < 64) mMax = 64;
    while (static_cast<int64_t>(ns[0]) * ns[1] * ns[2] > mMax) {
        int32_t best = 0;
        if (ns[1] > ns[best]) best = 1;
        if (ns[2] > ns[best]) best = 2;
        if (ns[best] <= 1) break;
        int32_t nextV = (ns[best] * 3) / 4;
        if (nextV >= ns[best]) nextV = ns[best] - 1;
        ns[best] = (nextV < 1) ? 1 : nextV;
    }
}

__aicore__ inline void EmitMonotonicBitRange(
    __ubuf__ uint64_t* dst, int32_t& curW, uint64_t& curBits, int32_t startBit, int32_t len)
{
    if (len <= 0) return;
    int32_t endBit = startBit + len;
    int32_t w0 = startBit >> 6;
    int32_t w1 = (endBit - 1) >> 6;
    int32_t b0 = startBit & 63;
    int32_t b1 = ((endBit - 1) & 63) + 1;
    uint64_t loMask = (~0ULL) << b0;
    uint64_t hiMask = (b1 == 64) ? (~0ULL) : ((1ULL << b1) - 1ULL);
    if (w0 != curW) {
        if (curW >= 0) dst[curW] = curBits;
        curW = w0;
        curBits = 0ULL;
    }
    if (w0 == w1) {
        curBits |= (loMask & hiMask);
    } else {
        dst[curW] = curBits | loMask;
        for (int32_t w = w0 + 1; w < w1; ++w) dst[w] = ~0ULL;
        curW = w1;
        curBits = hiMask;
    }
}

static __aicore__ __attribute__((always_inline)) inline void ComputeCellIdsEvalAxes(
    const FastBox& fb, const int32_t ns[3], uint8_t reps, uint8_t maskU16Reps,
    uint32_t xOff, uint32_t yOff, uint32_t zOff,
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, uint32_t cmp0, uint32_t cmp1)
{
    uint32_t cArr[3] = {t0, t1, t2};
    for (int32_t ax = 0; ax < 3; ++ax) {
        if (fb.isOrtho) {
            uint32_t pOff = (ax == 0) ? xOff : ((ax == 1) ? yOff : zOff);
            vmuls(UbF32(t3), UbF32(pOff), fb.inv[ax * 4] * static_cast<float>(ns[ax]), reps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        } else {
            float fns = static_cast<float>(ns[ax]);
            vmuls(UbF32(t3), UbF32(xOff), fb.inv[ax] * fns, reps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vaxpy(UbF32(t3), UbF32(yOff), fb.inv[ax + 3] * fns, reps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vaxpy(UbF32(t3), UbF32(zOff), fb.inv[ax + 6] * fns, reps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        vconv_f322s32f(UbI32(cArr[ax]), UbF32(t3), reps, 1, 1, 8, 8);
        vcmpvs_lt(UbU8(cmp0), UbF32(t3), 0.0f, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vor(UbU16(cmp1), UbU16(cmp1), UbU16(cmp0), maskU16Reps, 1, 1, 1, 8, 8, 8);
        vcmpvs_ge(UbU8(cmp0), UbF32(t3), static_cast<float>(ns[ax]), reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vor(UbU16(cmp1), UbU16(cmp1), UbU16(cmp0), maskU16Reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

static __aicore__ __attribute__((always_inline)) inline void ComputeCellIdsCombineOob(
    const int32_t ns[3], int32_t count, uint32_t t0, uint32_t t1, uint32_t t2,
    uint32_t cidOutOff, uint32_t pIdOutOff)
{
    const __ubuf__ int32_t* pc0 = UbI32(t0);
    const __ubuf__ int32_t* pc1 = UbI32(t1);
    const __ubuf__ int32_t* pc2 = UbI32(t2);
    __ubuf__ int32_t* pcid = UbI32(cidOutOff);
    __ubuf__ int32_t* ppid = UbI32(pIdOutOff);
    int32_t n0 = ns[0], n1 = ns[1], n2 = ns[2];
    for (int32_t k = 0; k < count; ++k) {
        int32_t a0 = pc0[k], a1 = pc1[k], a2 = pc2[k];
        if (a0 < 0 || a0 >= n0) { a0 %= n0; if (a0 < 0) a0 += n0; }
        if (a1 < 0 || a1 >= n1) { a1 %= n1; if (a1 < 0) a1 += n1; }
        if (a2 < 0 || a2 >= n2) { a2 %= n2; if (a2 < 0) a2 += n2; }
        int32_t pid = a0 * n1 + a1;
        ppid[k] = pid;
        pcid[k] = pid * n2 + a2;
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

__aicore__ inline void ComputeCellIdsFastPipeV(
    const FastBox& fb, const int32_t ns[3], int32_t count,
    uint32_t xOff, uint32_t yOff, uint32_t zOff,
    uint32_t cidOutOff, uint32_t pIdOutOff,
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    uint32_t cmp0, uint32_t cmp1, bool& allInUnitBox)
{
    uint8_t reps = static_cast<uint8_t>((count + 63) >> 6);
    int32_t pad64 = (count + 63) & ~63;
    uint8_t maskU16Reps = static_cast<uint8_t>(((pad64 >> 6) * 4 + 127) >> 7);
    if (maskU16Reps == 0) maskU16Reps = 1;
    set_mask_norm();
    ResetMaskAll();
    vector_dup(UbU32(cmp1), 0u, maskU16Reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    ComputeCellIdsEvalAxes(fb, ns, reps, maskU16Reps, xOff, yOff, zOff, t0, t1, t2, t3, cmp0, cmp1);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(count));
    vreducev2(UbU32(t3), UbU32(t0), UbU32(cmp1), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    if (get_rsvd_cnt() == 0u) {
        vconv_s322f32(UbF32(t0), UbI32(t0), reps, 1, 1, 8, 8);
        vconv_s322f32(UbF32(t1), UbI32(t1), reps, 1, 1, 8, 8);
        vconv_s322f32(UbF32(t2), UbI32(t2), reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(UbF32(t3), UbF32(t0), static_cast<float>(ns[1]), reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(UbF32(t3), UbF32(t3), UbF32(t1), reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322s32r(UbI32(pIdOutOff), UbF32(t3), reps, 1, 1, 8, 8);
        vmuls(UbF32(t3), UbF32(t3), static_cast<float>(ns[2]), reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(UbF32(t3), UbF32(t3), UbF32(t2), reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322s32r(UbI32(cidOutOff), UbF32(t3), reps, 1, 1, 8, 8);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    } else {
        allInUnitBox = false;
        ComputeCellIdsCombineOob(ns, count, t0, t1, t2, cidOutOff, pIdOutOff);
    }
}

}  // namespace neighbor_v5
