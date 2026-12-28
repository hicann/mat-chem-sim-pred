/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_BS_BLOCK_H
#define KUNIT_BS_BLOCK_H

#include "kunit_bs_scalar.h"

namespace kunit_bs {

#if defined(__CCE_AICORE__) && !defined(__DAV_C220_CUBE__) && !defined(__DAV_C310_CUBE__)
#if !defined(__DAV_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

struct BsStridedGeo {
    uint32_t stripRows;
    uint32_t spp;
    uint32_t spb;
    uint32_t s3Bytes;
    uint32_t d3Bytes;
    uint32_t s3Blk;
    uint32_t d3Blk;
    int64_t elemBytes;
    int64_t d3B;
    int64_t d23B;
    int64_t d123B;
    int64_t s3U32;
    int64_t s23U32;
    int64_t s123U32;
};

static __aicore__ inline void BsFullPlaneIssueLoad(
    AscendC::GlobalTensor<uint32_t>& xGm, AscendC::LocalTensor<uint32_t>& slot0,
    AscendC::LocalTensor<uint32_t>& slot1, int64_t xBlk, uint32_t seg, uint32_t prodIdx)
{
    int32_t sl = static_cast<int32_t>(prodIdx & 1U);
    if (prodIdx >= 2U) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(sl);
    }
    uint32_t off = prodIdx * kChunkBlks;
    uint32_t cb = (seg - off > kChunkBlks) ? kChunkBlks : (seg - off);
    AscendC::DataCopyParams cp{1U, static_cast<uint16_t>(cb), 0U, 0U};
    AscendC::DataCopy((sl == 0) ? slot0 : slot1, xGm[(xBlk + off) * 8LL], cp);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(sl);
}

static __aicore__ inline void BsFullPlaneCopySeg(
    AscendC::GlobalTensor<uint32_t>& xGm, AscendC::GlobalTensor<uint32_t>& yGm,
    AscendC::LocalTensor<uint32_t>& slot0, AscendC::LocalTensor<uint32_t>& slot1,
    int64_t xBlk, int64_t yBlk, uint32_t seg, bool hasMore)
{
    uint32_t numIter = (seg + kChunkBlks - 1U) / kChunkBlks;
    uint32_t prodIdx = 0U;
#pragma unroll(1)
    for (uint32_t i = 0U; i < numIter; ++i) {
        while (prodIdx < numIter && prodIdx <= i + 1U) {
            BsFullPlaneIssueLoad(xGm, slot0, slot1, xBlk, seg, prodIdx);
            ++prodIdx;
        }
        int32_t sl = static_cast<int32_t>(i & 1U);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(sl);
        uint32_t off = i * kChunkBlks;
        uint32_t cb = (seg - off > kChunkBlks) ? kChunkBlks : (seg - off);
        AscendC::DataCopyParams cp{1U, static_cast<uint16_t>(cb), 0U, 0U};
        AscendC::DataCopy(yGm[(yBlk + off) * 8LL], (sl == 0) ? slot0 : slot1, cp);
        if (i + 2U < numIter) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(sl);
        }
    }
    if (hasMore) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
    }
}

static __aicore__ inline void BsDispatchFullPlaneSeg(
    __gm__ uint32_t* xPtr, const __gm__ int32_t* startsGm, const __gm__ int32_t* stepsGm,
    __gm__ uint32_t* yPtr, AscendC::GlobalTensor<uint32_t>& xGm, AscendC::GlobalTensor<uint32_t>& yGm,
    AscendC::LocalTensor<uint32_t>& slot0, AscendC::LocalTensor<uint32_t>& slot1,
    const BsSliceDesc& desc, uint32_t d3Blk, uint32_t planeBlk,
    uint32_t b, uint32_t loc, uint32_t cur, uint32_t seg, bool hasMore)
{
    BsDcciSpan(startsGm + b * 3U, 12U);
    BsDcciSpan(stepsGm + b * 3U, 12U);
    bool fastUnit = (stepsGm[b * 3U + 0U] == 1 && stepsGm[b * 3U + 1U] == 1 && stepsGm[b * 3U + 2U] == 1);
    bool zeroTail = (startsGm[b * 3U + 1U] == 0 && startsGm[b * 3U + 2U] == 0);
    if (fastUnit && zeroTail) {
        int32_t rs0 = startsGm[b * 3U + 0U];
        int64_t s0 = (rs0 < 0) ? (static_cast<int64_t>(rs0) + desc.inD0) : static_cast<int64_t>(rs0);
        if (s0 < 0LL) {
            s0 = 0LL;
        }
        int64_t batInBlk = desc.inD0 * static_cast<int64_t>(planeBlk);
        int64_t xBlk = static_cast<int64_t>(b) * batInBlk + s0 * static_cast<int64_t>(planeBlk) +
                       static_cast<int64_t>(loc);
        BsFullPlaneCopySeg(xGm, yGm, slot0, slot1, xBlk, static_cast<int64_t>(cur), seg, hasMore);
        return;
    }
    int64_t d3Blk64 = static_cast<int64_t>(d3Blk);
    if (d3Blk64 == 0LL) {
        return;
    }
    int64_t rowLo = static_cast<int64_t>(cur) / d3Blk64;
    int64_t rowHi = (static_cast<int64_t>(cur + seg) + d3Blk64 - 1LL) / d3Blk64;
    __ubuf__ uint8_t* ub0 = reinterpret_cast<__ubuf__ uint8_t*>(slot0.GetPhyAddr());
    __ubuf__ uint8_t* ub1 = reinterpret_cast<__ubuf__ uint8_t*>(slot1.GetPhyAddr());
    BsProcessScalarRange(
        reinterpret_cast<const __gm__ uint8_t*>(xPtr), startsGm, stepsGm,
        reinterpret_cast<__gm__ uint8_t*>(yPtr), ub0, ub1, desc, rowLo, rowHi);
}

static __aicore__ inline void BsRunFullPlaneBlock(
    __gm__ uint32_t* xPtr, const __gm__ int32_t* startsGm, const __gm__ int32_t* stepsGm,
    __gm__ uint32_t* yPtr, AscendC::GlobalTensor<uint32_t>& xGm, AscendC::GlobalTensor<uint32_t>& yGm,
    AscendC::LocalTensor<uint32_t>& slot0, AscendC::LocalTensor<uint32_t>& slot1,
    const BsSliceDesc& desc, uint32_t d3Blk)
{
    const uint32_t tid = static_cast<uint32_t>(AscendC::GetBlockIdx());
    const uint32_t ntid = static_cast<uint32_t>(AscendC::GetBlockNum());
    const uint32_t planeBlk = static_cast<uint32_t>(desc.inD1) * d3Blk;
    const uint32_t batOutBlk = static_cast<uint32_t>(desc.outS0) * planeBlk;
    if (ntid == 0U || d3Blk == 0U || batOutBlk == 0U) {
        return;
    }
    const uint32_t totRows = static_cast<uint32_t>(desc.batch * desc.outS0 * desc.inD1);
    uint32_t rq = totRows / ntid;
    uint32_t rr = totRows % ntid;
    uint32_t r0 = tid * rq + ((tid < rr) ? tid : rr);
    uint32_t rn = rq + ((tid < rr) ? 1U : 0U);
    if (rn == 0U) {
        return;
    }
    uint32_t cur = r0 * d3Blk;
    uint32_t end = cur + rn * d3Blk;
#pragma unroll(1)
    while (cur < end) {
        uint32_t b = cur / batOutBlk;
        uint32_t loc = cur - b * batOutBlk;
        uint32_t seg = (batOutBlk - loc > end - cur) ? (end - cur) : (batOutBlk - loc);
        BsDispatchFullPlaneSeg(
            xPtr, startsGm, stepsGm, yPtr, xGm, yGm, slot0, slot1,
            desc, d3Blk, planeBlk, b, loc, cur, seg, (cur + seg < end));
        cur += seg;
    }
}

static __aicore__ inline void BsLoadStridedStrip(
    __gm__ uint32_t* xPtr, const __gm__ uint8_t* spk,
    AscendC::GlobalTensor<uint32_t>& xGm, AscendC::LocalTensor<uint32_t>& dstSlot,
    uint32_t ncnt, const BsStridedGeo& geo, bool al32, bool al4)
{
    uint32_t gapB = geo.d3Bytes - geo.s3Bytes;
    uint16_t gapBlk = static_cast<uint16_t>(geo.d3Blk - geo.s3Blk);
    if (al32) {
        AscendC::DataCopyParams cp{
            static_cast<uint16_t>(ncnt), static_cast<uint16_t>(geo.s3Blk), gapBlk, 0U};
        int64_t xOffU32 = static_cast<int64_t>(spk - reinterpret_cast<const __gm__ uint8_t*>(xPtr)) >> 2U;
        AscendC::DataCopy(dstSlot, xGm[xOffU32], cp);
        return;
    }
    if (al4) {
        __ubuf__ uint32_t* up = reinterpret_cast<__ubuf__ uint32_t*>(dstSlot.GetPhyAddr());
        copy_gm_to_ubuf_align_b32(
            up, reinterpret_cast<__gm__ uint32_t*>(const_cast<__gm__ uint8_t*>(spk)),
            0, static_cast<uint16_t>(ncnt), geo.s3Bytes, 0, 0, gapB, 0);
        return;
    }
    __ubuf__ uint16_t* up = reinterpret_cast<__ubuf__ uint16_t*>(dstSlot.GetPhyAddr());
    copy_gm_to_ubuf_align_b16(
        up, reinterpret_cast<__gm__ uint16_t*>(const_cast<__gm__ uint8_t*>(spk)),
        0, static_cast<uint16_t>(ncnt), geo.s3Bytes, 0, 0, gapB, 0);
}

static __aicore__ inline void BsStridedEnqueueStrip(
    __gm__ uint32_t* xPtr, const __gm__ uint8_t* xBat,
    AscendC::GlobalTensor<uint32_t>& xGm, AscendC::LocalTensor<uint32_t>& slot0,
    AscendC::LocalTensor<uint32_t>& slot1, const BsSliceDesc& desc, const BsStridedGeo& geo,
    uint32_t prodIdx, uint32_t& plP, uint32_t& siP, bool al32, bool al4)
{
    int32_t sl = static_cast<int32_t>(prodIdx & 1U);
    if (prodIdx >= 2U) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(sl);
    }
    uint32_t nj0 = siP * geo.stripRows;
    uint32_t ncnt = static_cast<uint32_t>(desc.outS1) - nj0;
    if (ncnt > geo.stripRows) {
        ncnt = geo.stripRows;
    }
    const __gm__ uint8_t* spk = xBat + static_cast<int64_t>(plP) * geo.d23B +
                                static_cast<int64_t>(nj0) * geo.d3B;
    BsLoadStridedStrip(xPtr, spk, xGm, (sl == 0) ? slot0 : slot1, ncnt, geo, al32, al4);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(sl);
    if (++siP == geo.spp) {
        siP = 0U;
        ++plP;
    }
}

static __aicore__ inline void BsStridedStoreStrip(
    AscendC::GlobalTensor<uint32_t>& yGm, AscendC::LocalTensor<uint32_t>& slot0,
    AscendC::LocalTensor<uint32_t>& slot1, const BsSliceDesc& desc, const BsStridedGeo& geo,
    uint32_t b, uint32_t idx, uint32_t seg, uint32_t& plC, uint32_t& siC)
{
    int32_t sl = static_cast<int32_t>(idx & 1U);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(sl);
    uint32_t j0 = siC * geo.stripRows;
    uint32_t remRows = static_cast<uint32_t>(desc.outS1) - j0;
    uint32_t cnt = (remRows > geo.stripRows) ? geo.stripRows : remRows;
    AscendC::DataCopyParams cp{1U, static_cast<uint16_t>(cnt * geo.s3Blk), 0U, 0U};
    int64_t yOffU32 = static_cast<int64_t>(b) * geo.s123U32 +
                      static_cast<int64_t>(plC) * geo.s23U32 + static_cast<int64_t>(j0) * geo.s3U32;
    AscendC::DataCopy(yGm[yOffU32], (sl == 0) ? slot0 : slot1, cp);
    if (idx + 2U < seg) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(sl);
    }
    if (++siC == geo.spp) {
        siC = 0U;
        ++plC;
    }
}

static __aicore__ inline void BsStridedCopySeg(
    __gm__ uint32_t* xPtr, const __gm__ uint8_t* xBat,
    AscendC::GlobalTensor<uint32_t>& xGm, AscendC::GlobalTensor<uint32_t>& yGm,
    AscendC::LocalTensor<uint32_t>& slot0, AscendC::LocalTensor<uint32_t>& slot1,
    const BsSliceDesc& desc, const BsStridedGeo& geo,
    uint32_t b, uint32_t loc, uint32_t seg, bool hasMore)
{
    if (geo.spp == 0U) {
        return;
    }
    bool al32 = ((reinterpret_cast<uint64_t>(xBat) & 31ULL) == 0ULL);
    bool al4 = ((reinterpret_cast<uint64_t>(xBat) & 3ULL) == 0ULL);
    uint32_t plP = loc / geo.spp;
    uint32_t siP = loc - plP * geo.spp;
    uint32_t plC = plP;
    uint32_t siC = siP;
    uint32_t prodIdx = 0U;
#pragma unroll(1)
    for (uint32_t i = 0U; i < seg; ++i) {
        while (prodIdx < seg && prodIdx <= i + 1U) {
            BsStridedEnqueueStrip(xPtr, xBat, xGm, slot0, slot1, desc, geo, prodIdx, plP, siP, al32, al4);
            ++prodIdx;
        }
        BsStridedStoreStrip(yGm, slot0, slot1, desc, geo, b, i, seg, plC, siC);
    }
    if (hasMore) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
    }
}

static __aicore__ inline bool BsInitStridedGeo(
    const BsSliceDesc& desc, uint32_t s3Bytes, uint32_t d3Bytes, BsStridedGeo& geo)
{
    if (s3Bytes == 0U) {
        return false;
    }
    uint32_t stripRows = kSlotBytes / s3Bytes;
    if (stripRows == 0U) {
        stripRows = 1U;
    }
    if (stripRows > static_cast<uint32_t>(desc.outS1)) {
        stripRows = static_cast<uint32_t>(desc.outS1);
    }
    if (stripRows > 255U) {
        stripRows = 255U;
    }
    if (stripRows == 0U) {
        return false;
    }
    geo.stripRows = stripRows;
    geo.spp = (static_cast<uint32_t>(desc.outS1) + stripRows - 1U) / stripRows;
    geo.spb = static_cast<uint32_t>(desc.outS0) * geo.spp;
    geo.s3Bytes = s3Bytes;
    geo.d3Bytes = d3Bytes;
    geo.s3Blk = s3Bytes >> 5U;
    geo.d3Blk = d3Bytes >> 5U;
    geo.elemBytes = desc.isFp16 ? 2LL : 4LL;
    geo.d3B = static_cast<int64_t>(d3Bytes);
    geo.d23B = desc.inD1 * geo.d3B;
    geo.d123B = desc.inD0 * geo.d23B;
    geo.s3U32 = static_cast<int64_t>(s3Bytes >> 2U);
    geo.s23U32 = desc.outS1 * geo.s3U32;
    geo.s123U32 = desc.outS0 * geo.s23U32;
    return geo.spp > 0U && geo.spb > 0U;
}

static __aicore__ inline void BsStridedFallbackRows(
    __gm__ uint32_t* xPtr, const __gm__ int32_t* startsGm, const __gm__ int32_t* stepsGm,
    __gm__ uint32_t* yPtr, __ubuf__ uint8_t* ub0, __ubuf__ uint8_t* ub1,
    const BsSliceDesc& desc, const BsStridedGeo& geo, uint32_t b, uint32_t loc, uint32_t seg)
{
    if (geo.spp == 0U) {
        return;
    }
    uint32_t pl0 = loc / geo.spp;
    uint32_t si0 = loc - pl0 * geo.spp;
    int64_t bBase = static_cast<int64_t>(b) * desc.outS0 * desc.outS1;
    int64_t rlo = bBase + static_cast<int64_t>(pl0) * desc.outS1 + static_cast<int64_t>(si0 * geo.stripRows);
    uint32_t locEnd = loc + seg;
    int64_t rhi = bBase + desc.outS0 * desc.outS1;
    if (locEnd < geo.spb) {
        rhi = bBase + static_cast<int64_t>(locEnd / geo.spp) * desc.outS1 +
              static_cast<int64_t>((locEnd % geo.spp) * geo.stripRows);
    }
    BsProcessScalarRange(
        reinterpret_cast<const __gm__ uint8_t*>(xPtr), startsGm, stepsGm,
        reinterpret_cast<__gm__ uint8_t*>(yPtr), ub0, ub1, desc, rlo, rhi);
}

static __aicore__ inline int64_t BsClampNonNegStart(int32_t raw, int64_t dimN)
{
    int64_t val = (raw < 0) ? (static_cast<int64_t>(raw) + dimN) : static_cast<int64_t>(raw);
    return (val < 0LL) ? 0LL : val;
}

static __aicore__ inline void BsDispatchStridedSeg(
    __gm__ uint32_t* xPtr, const __gm__ int32_t* startsGm, const __gm__ int32_t* stepsGm,
    __gm__ uint32_t* yPtr, AscendC::GlobalTensor<uint32_t>& xGm, AscendC::GlobalTensor<uint32_t>& yGm,
    AscendC::LocalTensor<uint32_t>& slot0, AscendC::LocalTensor<uint32_t>& slot1,
    const BsSliceDesc& desc, const BsStridedGeo& geo,
    uint32_t b, uint32_t loc, uint32_t seg, bool hasMore)
{
    BsDcciSpan(startsGm + b * 3U, 12U);
    BsDcciSpan(stepsGm + b * 3U, 12U);
    bool unitSteps = (stepsGm[b * 3U + 0U] == 1 && stepsGm[b * 3U + 1U] == 1 && stepsGm[b * 3U + 2U] == 1);
    bool gapFits = (geo.d3Blk >= geo.s3Blk && (geo.d3Blk - geo.s3Blk) <= 65535U);
    if (unitSteps && gapFits) {
        int64_t s0 = BsClampNonNegStart(startsGm[b * 3U + 0U], desc.inD0);
        int64_t s1 = BsClampNonNegStart(startsGm[b * 3U + 1U], desc.inD1);
        int64_t s2 = BsClampNonNegStart(startsGm[b * 3U + 2U], desc.inD2);
        const __gm__ uint8_t* xBat = reinterpret_cast<const __gm__ uint8_t*>(xPtr) +
            static_cast<int64_t>(b) * geo.d123B + s0 * geo.d23B + s1 * geo.d3B + s2 * geo.elemBytes;
        BsStridedCopySeg(xPtr, xBat, xGm, yGm, slot0, slot1, desc, geo, b, loc, seg, hasMore);
        return;
    }
    __ubuf__ uint8_t* ub0 = reinterpret_cast<__ubuf__ uint8_t*>(slot0.GetPhyAddr());
    __ubuf__ uint8_t* ub1 = reinterpret_cast<__ubuf__ uint8_t*>(slot1.GetPhyAddr());
    BsStridedFallbackRows(xPtr, startsGm, stepsGm, yPtr, ub0, ub1, desc, geo, b, loc, seg);
}

static __aicore__ inline void BsRunStridedBlock(
    __gm__ uint32_t* xPtr, const __gm__ int32_t* startsGm, const __gm__ int32_t* stepsGm,
    __gm__ uint32_t* yPtr, AscendC::GlobalTensor<uint32_t>& xGm, AscendC::GlobalTensor<uint32_t>& yGm,
    AscendC::LocalTensor<uint32_t>& slot0, AscendC::LocalTensor<uint32_t>& slot1,
    const BsSliceDesc& desc, uint32_t s3Bytes, uint32_t d3Bytes)
{
    BsStridedGeo geo{};
    const uint32_t tid = static_cast<uint32_t>(AscendC::GetBlockIdx());
    const uint32_t ntid = static_cast<uint32_t>(AscendC::GetBlockNum());
    if (ntid == 0U || !BsInitStridedGeo(desc, s3Bytes, d3Bytes, geo)) {
        return;
    }
    const uint32_t totS = static_cast<uint32_t>(desc.batch) * geo.spb;
    uint32_t q = totS / ntid;
    uint32_t r = totS % ntid;
    uint32_t cur = tid * q + ((tid < r) ? tid : r);
    uint32_t tn = q + ((tid < r) ? 1U : 0U);
    if (tn == 0U || geo.spb == 0U) {
        return;
    }
    uint32_t end = cur + tn;
#pragma unroll(1)
    while (cur < end) {
        uint32_t b = cur / geo.spb;
        uint32_t loc = cur - b * geo.spb;
        uint32_t seg = (geo.spb - loc > end - cur) ? (end - cur) : (geo.spb - loc);
        BsDispatchStridedSeg(
            xPtr, startsGm, stepsGm, yPtr, xGm, yGm, slot0, slot1,
            desc, geo, b, loc, seg, (cur + seg < end));
        cur += seg;
    }
}

static __aicore__ inline void BsRunBlockCopy(
    __gm__ uint32_t* xPtr, const __gm__ int32_t* startsGm, const __gm__ int32_t* stepsGm,
    __gm__ uint32_t* yPtr, AscendC::LocalTensor<uint32_t>& slot0, AscendC::LocalTensor<uint32_t>& slot1,
    const BsSliceDesc& desc)
{
    AscendC::GlobalTensor<uint32_t> xGm;
    AscendC::GlobalTensor<uint32_t> yGm;
    xGm.SetGlobalBuffer(xPtr);
    yGm.SetGlobalBuffer(yPtr);
    const int64_t elemBytes = desc.isFp16 ? 2LL : 4LL;
    const uint32_t s3Bytes = static_cast<uint32_t>(desc.outS2 * elemBytes);
    const uint32_t d3Bytes = static_cast<uint32_t>(desc.inD2 * elemBytes);
    if (desc.outS1 == desc.inD1 && desc.outS2 == desc.inD2) {
        BsRunFullPlaneBlock(xPtr, startsGm, stepsGm, yPtr, xGm, yGm, slot0, slot1, desc, d3Bytes >> 5U);
        return;
    }
    BsRunStridedBlock(xPtr, startsGm, stepsGm, yPtr, xGm, yGm, slot0, slot1, desc, s3Bytes, d3Bytes);
}

#endif
#endif

}

#endif
