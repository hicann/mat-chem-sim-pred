/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PEO_DISPATCH_H
#define PEO_DISPATCH_H

#ifndef PEO_OPP_BUILD

namespace NsPeoHost {

struct PeoCtx {
    uint32_t M;
    uint32_t L;
    uint32_t P;
    uint32_t D;
    uint32_t S;
    uint32_t padLast;
    uint32_t maskVal;
    uint32_t maxCores;
    uint32_t effMaxCores;
    uint64_t totalIn;
    uint64_t pd64;
    uint64_t totalOut;
    uint64_t totalMask;
    uint64_t workBytes;
    uint64_t maskBlocks64;
};

struct BlockPart {
    uint32_t blockNum;
    uint32_t baseB;
    uint32_t remB;
    uint32_t maskBaseB;
    uint32_t maskRemB;
};

static inline uint32_t HostStepFor64B(uint32_t elems)
{
    if ((elems & 15U) == 0U) {
        return 1U;
    }
    if ((elems & 7U) == 0U) {
        return 2U;
    }
    if ((elems & 3U) == 0U) {
        return 4U;
    }
    if ((elems & 1U) == 0U) {
        return 8U;
    }
    return 16U;
}

static inline uint32_t AlignMod1536(uint32_t off, uint32_t tgt)
{
    const uint32_t m = off % 1536U;
    return off + ((tgt >= m) ? (tgt - m) : (1536U + tgt - m));
}

static inline BlockPart ComputeBlockPart(uint32_t items, uint32_t want, uint64_t maskBlocks64)
{
    const uint32_t safeWant = (want > 0U) ? want : 1U;
    const uint32_t bPerCore = (items + safeWant - 1U) / safeWant;
    const uint32_t safeBpc = (bPerCore > 0U) ? bPerCore : 1U;
    const uint32_t blkNum = (items + safeBpc - 1U) / safeBpc;
    const uint32_t safeBlk = (blkNum > 0U) ? blkNum : 1U;
    BlockPart bp{};
    bp.blockNum = safeBlk;
    bp.baseB = items / safeBlk;
    bp.remB = items % safeBlk;
    bp.maskBaseB = static_cast<uint32_t>(maskBlocks64 / safeBlk);
    bp.maskRemB = static_cast<uint32_t>(maskBlocks64 % safeBlk);
    return bp;
}

static inline bool IsPadLast(const char* pad)
{
    return pad != nullptr && pad[0] == 'l' && pad[1] == 'a' &&
           pad[2] == 's' && pad[3] == 't' && pad[4] == '\0';
}

static inline bool HasValidPeoInput(const TensorGroupInfo& infoX, int64_t patchLen, int64_t stride)
{
    if (infoX.numTensors <= 0 || infoX.tensors == nullptr || infoX.tensors[0].numDims < 3) {
        return false;
    }
    const int64_t* sh = infoX.tensors[0].shape;
    return sh[0] > 0 && sh[1] > 0 && sh[2] > 0 && patchLen > 0 && stride > 0;
}

static inline bool BuildPeoCtx(
    const TensorGroupInfo& infoX, int64_t availableCoreNum,
    int64_t patchLen, int64_t stride, const char* pad, PeoCtx& c)
{
    if (!HasValidPeoInput(infoX, patchLen, stride)) {
        return false;
    }
    const int64_t b = infoX.tensors[0].shape[0];
    const int64_t ch = infoX.tensors[0].shape[1];
    const int64_t len = infoX.tensors[0].shape[2];
    const int64_t safeStride = (stride > 0) ? stride : 1;
    c.M = static_cast<uint32_t>(b * ch);
    c.L = static_cast<uint32_t>(len);
    c.D = static_cast<uint32_t>(patchLen);
    c.S = static_cast<uint32_t>(safeStride);
    c.P = (len < patchLen) ? 1U : static_cast<uint32_t>((len - patchLen) / safeStride + 1LL);
    c.maskVal = (len < patchLen) ? 0U : 1U;
    c.padLast = IsPadLast(pad) ? 1U : 0U;
    c.maxCores = (availableCoreNum > 0) ? static_cast<uint32_t>(availableCoreNum) : 1U;
#ifdef LOCAL_CAP_AIV
    c.maxCores = (c.maxCores > static_cast<uint32_t>(LOCAL_CAP_AIV))
                     ? static_cast<uint32_t>(LOCAL_CAP_AIV)
                     : c.maxCores;
#endif
    c.totalIn = static_cast<uint64_t>(c.M) * c.L;
    c.pd64 = static_cast<uint64_t>(c.P) * c.D;
    c.totalOut = static_cast<uint64_t>(c.M) * c.pd64;
    c.totalMask = static_cast<uint64_t>(c.M) * c.P;
    c.workBytes = c.totalIn * 4ULL + c.totalOut * 4ULL + c.totalMask;
    c.effMaxCores = (c.workBytes < (48ULL << 20U) && c.maxCores > 24U) ? 24U : c.maxCores;
    c.maskBlocks64 = (c.totalMask + 63ULL) >> 6U;
    return true;
}

static inline uint32_t ClampWant(uint32_t want, uint32_t maxC, uint32_t limitItems)
{
    uint32_t w = (want < 1U) ? 1U : want;
    if (w > maxC) {
        w = maxC;
    }
    if (w > limitItems) {
        w = limitItems;
    }
    return (w < 1U) ? 1U : w;
}

static inline void LaunchShortPad(GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, aclrtStream stream, const PeoCtx& c)
{
    if (c.M == 1U && c.padLast == 0U && ((c.D & 7U) == 0U) && c.D <= 512U) {
        const uint64_t packed = 1ULL | (1ULL << 2U) | (static_cast<uint64_t>(c.L) << 7U) |
                                (static_cast<uint64_t>(c.D >> 3U) << 25U);
        peo_t1_perm_aic_kernel<<<1U, nullptr, stream>>>(x, z, pad_mask, packed);
        return;
    }
    if (c.M == 1U && c.padLast != 0U && c.D <= 16U) {
        const uint64_t packed = static_cast<uint64_t>(c.L) | (static_cast<uint64_t>(c.D) << 16U);
        peo_t1_padlast_rfo_kernel<<<1U, nullptr, stream>>>(x, z, pad_mask, packed);
        return;
    }
    const uint32_t stepM = HostStepFor64B(c.D);
    const uint32_t safeStep = (stepM > 0U) ? stepM : 1U;
    const uint32_t mBlocks = (c.M + safeStep - 1U) / safeStep;
    const uint32_t want = ClampWant(static_cast<uint32_t>((c.workBytes + 16383ULL) >> 14U), c.effMaxCores, mBlocks);
    const BlockPart bp = ComputeBlockPart(mBlocks, want, c.maskBlocks64);
    peo_general_fallback_kernel<<<bp.blockNum, nullptr, stream>>>(
        x, z, pad_mask, c.M, c.L, c.P, c.D, c.S, c.padLast, c.maskVal,
        safeStep, bp.baseB, bp.remB, bp.maskBaseB, bp.maskRemB);
}

static inline void LaunchBulkCopy(GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, aclrtStream stream, const PeoCtx& c)
{
    if (c.totalIn <= 2048ULL && (c.totalIn & 7ULL) == 0ULL && c.totalMask <= 64ULL &&
        ((c.totalMask & 31ULL) == 0ULL || c.totalMask <= 16ULL)) {
        peo_t1_copy_aic_kernel<<<1U, nullptr, stream>>>(x, z, pad_mask, (c.totalIn >> 3ULL) | (c.totalMask << 16U));
        return;
    }
    uint32_t want = static_cast<uint32_t>((c.totalIn * 8ULL + 32767ULL) >> 15U);
    if (want < 1U) {
        want = 1U;
    }
    if (want > c.effMaxCores) {
        want = c.effMaxCores;
    }
    if (want <= 4U && c.totalMask <= 64ULL && ((c.totalMask & 31ULL) == 0ULL) &&
        (c.totalIn & 255ULL) == 0ULL && c.totalIn >= 256ULL && c.totalIn <= 65536ULL) {
        const uint32_t chunkElems = static_cast<uint32_t>(c.totalIn / 4ULL);
        const uint64_t packed = static_cast<uint64_t>(chunkElems) |
                                (static_cast<uint64_t>(c.totalMask >> 5ULL) << 32U) | (2ULL << 48U);
        peo_bulk_copy_coop2_kernel<<<2U, nullptr, stream>>>(x, z, pad_mask, packed);
        return;
    }
    const uint32_t safeWant = (want > 0U) ? want : 1U;
    const uint64_t totalBlocks16 = (c.totalIn + 15ULL) >> 4U;
    peo_bulk_copy_kernel<<<safeWant, nullptr, stream>>>(
        x, z, pad_mask, c.totalIn, c.totalMask,
        static_cast<uint32_t>(totalBlocks16 / safeWant), static_cast<uint32_t>(totalBlocks16 % safeWant),
        static_cast<uint32_t>(c.maskBlocks64 / safeWant), static_cast<uint32_t>(c.maskBlocks64 % safeWant));
}

static inline bool TryTinyOverlap(GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, aclrtStream stream,
                                  const PeoCtx& c, uint32_t lUse)
{
    if (c.M <= 16U && c.D >= 2U && c.D <= 8U && c.S < c.D && lUse <= 16U &&
        c.pd64 <= 16ULL && c.totalMask <= 16ULL && c.L <= 1023U) {
        const uint32_t kFracs = (lUse > 8U) ? 2U : 1U;
        const uint32_t slot = (((c.D - 2U) * (c.D - 1U)) >> 1U) + (c.S - 1U);
        const uint64_t packed = (static_cast<uint64_t>(c.M) << 2U) | (static_cast<uint64_t>(c.L) << 7U) |
                                (static_cast<uint64_t>(lUse) << 17U) | (c.pd64 << 25U) |
                                (static_cast<uint64_t>(kFracs) << 33U) | (static_cast<uint64_t>(slot) << 35U) |
                                (c.totalMask << 41U);
        peo_t1_perm_aic_kernel<<<1U, nullptr, stream>>>(x, z, pad_mask, packed);
        return true;
    }
    if (c.D == 8U && c.S == 1U && c.L >= 16U && ((c.L & 7U) == 0U) && c.totalIn <= 256ULL &&
        c.totalMask <= 255ULL && c.P <= 255U &&
        static_cast<uint64_t>(c.M) * static_cast<uint64_t>((c.L >> 3U) - 1U) <= 16ULL) {
        const uint64_t packed = static_cast<uint64_t>(c.M) | (static_cast<uint64_t>(c.L >> 3U) << 8U) |
                                (static_cast<uint64_t>(c.P) << 16U) | (c.totalMask << 24U) |
                                ((c.totalIn >> 3ULL) << 32U) | ((c.totalOut >> 3ULL) << 48U);
        peo_t1_d8s1_kernel<<<1U, nullptr, stream>>>(x, z, pad_mask, packed);
        return true;
    }
    return false;
}

static inline bool TryHalfOvlp1Row(GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, aclrtStream stream,
                                   const PeoCtx& c, uint32_t sBlk)
{
    const uint32_t dBlk = sBlk << 1U;
    if (dBlk > 30U || c.M > 65535U || c.L > 65535U || c.P < 8U || c.P > 2040U || c.totalMask > 65535ULL) {
        return false;
    }
    const uint32_t fCap = (c.workBytes < (4ULL << 20U) && c.effMaxCores > 20U) ? 20U : c.effMaxCores;
    const uint32_t fBlk = ClampWant(fCap, fCap, c.M);
    const uint32_t safeFBlk = (fBlk > 0U) ? fBlk : 1U;
    const uint32_t bM = c.M / safeFBlk;
    const uint32_t rM = c.M % safeFBlk;
    const uint32_t inS = (c.L * 4U + 7U * c.S * 4U + 511U) & ~511U;
    const uint32_t outS = ((((c.P + 7U) & ~7U) * c.D * 4U) + 511U) & ~511U;
    if ((bM + ((rM > 0U) ? 1U : 0U)) > 4U || inS > 65535U || outS > 65535U ||
        (8192U + 4U * inS + 256U + 4U * outS) > 195840U) {
        return false;
    }
    const uint32_t mStart = (rM > 0U && (fBlk - rM) >= 4U) ? rM : 0U;
    const uint32_t mCores = ((fBlk - mStart) > 0U) ? (fBlk - mStart) : 1U;
    const uint32_t sliceB = ((static_cast<uint32_t>(c.totalMask) + mCores - 1U) / mCores + 31U) & ~31U;
    if (sliceB > 8192U) {
        return false;
    }
    NsPeo::HalfOvlp1RowParams p{};
    p.x = reinterpret_cast<uint64_t>(x);
    p.z = reinterpret_cast<uint64_t>(z);
    p.pad_mask = reinterpret_cast<uint64_t>(pad_mask);
    p.pack0 = static_cast<uint64_t>(c.L) | (static_cast<uint64_t>(c.P) << 16U) |
              (static_cast<uint64_t>(bM) << 32U) | (static_cast<uint64_t>(rM) << 40U) |
              (static_cast<uint64_t>(mStart) << 48U) | (static_cast<uint64_t>(sBlk) << 56U);
    p.pack1 = c.totalMask | (static_cast<uint64_t>(sliceB) << 16U) |
              (static_cast<uint64_t>(inS) << 32U) | (static_cast<uint64_t>(outS) << 48U);
    NsPeo::HalfOvlp1RowPacket3 pkt{};
    pkt.s0.p = p;
    pkt.s1.p = p;
    pkt.s2 = p;
    peo_half_ovlp_1row_kernel<<<fBlk, nullptr, stream>>>(pkt);
    return true;
}

static inline void EvalBatchOffsets(uint32_t batchR, uint32_t L, uint32_t PD,
                                    uint32_t& out0Off, uint32_t& in1Off, uint32_t& out1Off)
{
    const uint32_t inB = batchR * L * 4U;
    const uint32_t outB = batchR * PD * 4U;
    out0Off = AlignMod1536(inB, 256U);
    in1Off = AlignMod1536(out0Off + outB, 1024U);
    out1Off = AlignMod1536(in1Off + inB, 768U);
}

static inline void ChooseBatchRows(uint32_t dMaxCoreM, uint32_t maxBatchR, uint32_t& batchR, uint32_t& firstR)
{
    const uint32_t safeMaxR = (maxBatchR > 0U) ? maxBatchR : 1U;
    if (dMaxCoreM > safeMaxR * 2U && safeMaxR >= 16U) {
        const uint32_t nSteady = (dMaxCoreM - 8U + safeMaxR - 1U) / safeMaxR;
        const uint32_t safeSt = (nSteady > 0U) ? nSteady : 1U;
        batchR = (dMaxCoreM - 8U) / safeSt;
        if (batchR < 8U) {
            batchR = safeMaxR;
        }
        firstR = dMaxCoreM - safeSt * batchR;
        if (firstR > batchR) {
            batchR = (batchR + 1U > safeMaxR) ? safeMaxR : (batchR + 1U);
            firstR = (dMaxCoreM > safeSt * batchR) ? (dMaxCoreM - safeSt * batchR) : 8U;
        }
        return;
    }
    const uint32_t numChunks = (dMaxCoreM + safeMaxR - 1U) / safeMaxR;
    const uint32_t safeNc = (numChunks > 0U) ? numChunks : 1U;
    batchR = (dMaxCoreM + safeNc - 1U) / safeNc;
    firstR = (dMaxCoreM < batchR) ? dMaxCoreM : batchR;
}

static inline bool FitHalfOvlpBatch(uint32_t dMaxCoreM, uint32_t L, uint32_t PD,
                                    uint32_t& batchR, uint32_t& firstR,
                                    uint32_t& out0Off, uint32_t& in1Off, uint32_t& out1Off)
{
    const uint32_t safeDen = ((L + PD) * 8U > 0U) ? ((L + PD) * 8U) : 1U;
    uint32_t maxBatchR = 195840U / safeDen;
    maxBatchR = (maxBatchR > 255U) ? 255U : maxBatchR;
    maxBatchR = (maxBatchR > dMaxCoreM) ? dMaxCoreM : maxBatchR;
    while (maxBatchR >= 1U) {
        EvalBatchOffsets(maxBatchR, L, PD, out0Off, in1Off, out1Off);
        if ((out1Off + maxBatchR * PD * 4U) <= 195840U && ((maxBatchR * PD) >> 3U) <= 65535U) {
            break;
        }
        --maxBatchR;
    }
    if (maxBatchR < 1U) {
        return false;
    }
    ChooseBatchRows(dMaxCoreM, maxBatchR, batchR, firstR);
    EvalBatchOffsets(batchR, L, PD, out0Off, in1Off, out1Off);
    if ((out1Off + batchR * PD * 4U) > 195840U) {
        batchR = maxBatchR;
        EvalBatchOffsets(batchR, L, PD, out0Off, in1Off, out1Off);
    }
    return (out0Off >= NsPeo::kMaskBufBytes && (out1Off + batchR * PD * 4U) <= 195840U);
}

static inline bool CanUseHalfOvlpBatched(const PeoCtx& c, uint32_t sBlk)
{
    return sBlk <= 32U && c.L <= 65535U && c.P <= 65535U && (c.L >> 3U) <= 65535U &&
           (c.pd64 >> 3U) <= 65535ULL && c.maxCores <= 255U;
}

static inline bool TryHalfOvlpBatched(GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, aclrtStream stream,
                                      const PeoCtx& c, uint32_t sBlk)
{
    if (!CanUseHalfOvlpBatched(c, sBlk)) {
        return false;
    }
    uint32_t blkNum = ClampWant(static_cast<uint32_t>((c.workBytes + 65535ULL) >> 16U), c.effMaxCores, c.M);
    blkNum = (blkNum > 8U && blkNum < c.effMaxCores) ? (blkNum & ~7U) : blkNum;
    const uint32_t PD = static_cast<uint32_t>(c.pd64);
    const uint32_t stepM = (((c.M & 7U) == 0U) && ((c.M >> 3U) >= blkNum * 4U)) ? 8U : 1U;
    const uint32_t mBlocks = c.M / stepM;
    const uint32_t dBaseB = mBlocks / blkNum;
    const uint32_t dRemB = mBlocks % blkNum;
    const uint32_t dMaxCoreM = (dBaseB + ((dRemB > 0U) ? 1U : 0U)) * stepM;
    uint32_t batchR = 0U, firstR = 0U, out0Off = 0U, in1Off = 0U, out1Off = 0U;
    if (dBaseB > 65535U || dRemB > 65535U ||
        !FitHalfOvlpBatch(dMaxCoreM, c.L, PD, batchR, firstR, out0Off, in1Off, out1Off)) {
        return false;
    }
    const bool pairPort = (dRemB > 0U && dRemB <= (blkNum >> 1U));
    const uint32_t halfB = pairPort ? ((blkNum + 1U) >> 1U) : 0U;
    const uint32_t lightStart = pairPort ? (dRemB << 1U) : dRemB;
    const bool offloadMask = (dRemB > 0U && blkNum > lightStart && (blkNum - lightStart) >= 4U);
    const uint32_t mStartC = offloadMask ? lightStart : 0U;
    const uint32_t mCores = (offloadMask && blkNum > lightStart) ? (blkNum - lightStart) : blkNum;
    const uint64_t pack0 = static_cast<uint64_t>(c.M) | (static_cast<uint64_t>(c.L) << 32U) |
                           (static_cast<uint64_t>(c.P) << 48U);
    const uint64_t pack1 = static_cast<uint64_t>(dBaseB) | (static_cast<uint64_t>(dRemB) << 16U) |
                           (static_cast<uint64_t>(firstR) << 32U) | (static_cast<uint64_t>(batchR) << 40U) |
                           (static_cast<uint64_t>(stepM) << 48U) | (static_cast<uint64_t>(mStartC) << 56U);
    const uint64_t pack2 = static_cast<uint64_t>(out0Off) | (static_cast<uint64_t>(in1Off) << 20U) |
                           (static_cast<uint64_t>(out1Off) << 40U);
    const uint64_t pack3 = (c.maskBlocks64 / mCores) | ((c.maskBlocks64 % mCores) << 32U) |
                           (static_cast<uint64_t>(halfB) << 40U) | (static_cast<uint64_t>(sBlk) << 48U);
    peo_half_ovlp_batched_kernel<<<blkNum, nullptr, stream>>>(x, z, pad_mask, pack0, pack1, pack2, pack3);
    return true;
}

static inline bool CanUseVnchw16(const PeoCtx& c, uint32_t lUse, uint32_t lKeep)
{
    return ((c.pd64 & 7ULL) == 0ULL) && c.pd64 >= 16ULL && c.P >= 2U && c.P <= 255U &&
           c.D >= 4U && c.D <= 8U && lUse <= 255U && lKeep >= 64U && lKeep <= 256U &&
           c.L >= lKeep && c.L <= 4095U && c.M >= 10U && c.M <= 16383U;
}

static inline bool Vnchw16FitLayout(const PeoCtx& c, uint32_t want, uint32_t safeSt, uint32_t lUse,
                                    uint32_t lKeep, NsPeo::Vnchw16Params& p)
{
    const uint32_t PD = static_cast<uint32_t>(c.pd64);
    const uint32_t lAlnBlk = lKeep >> 3U;
    const uint32_t alnOff = AlignMod1536(512U + (((16U * c.L + 15U) & ~7U) << 2U), 1024U);
    const uint32_t tOff = AlignMod1536(alnOff + ((16U * (lAlnBlk << 3U)) << 2U), 0U);
    const uint32_t toutOff = AlignMod1536(tOff + ((((lUse + 7U) >> 3U) << 3U) << 6U), 256U);
    const uint32_t outOff = AlignMod1536(toutOff + (PD << 6U), 1024U);
    const uint32_t padMaskOff = (outOff + ((16U * PD) << 2U) + 255U) & ~255U;
    const bool singleTail = (want >= 4U && (c.M - (want - 1U) * safeSt + 4U) <= safeSt && c.totalMask <= 16384ULL);
    const uint32_t mStartC = singleTail ? (want - 1U) : 0U;
    const uint32_t mCores = singleTail ? 1U : want;
    const uint64_t mBaseB = c.maskBlocks64 / mCores;
    const uint64_t mRemB = c.maskBlocks64 % mCores;
    const uint64_t maxCoreMask = (mBaseB + ((mRemB > 0ULL) ? 1ULL : 0ULL)) << 6U;
    if (lAlnBlk > 63U || (outOff >> 5U) >= 8192U || (padMaskOff >> 5U) >= 8192U ||
        maxCoreMask > 16384ULL || (padMaskOff + maxCoreMask) > 131072U ||
        mBaseB > 0xFFFFFULL || mRemB > 0xFFULL) {
        return false;
    }
    p.pack0 = static_cast<uint64_t>(c.L) | (static_cast<uint64_t>(c.P) << 12U) |
              (static_cast<uint64_t>(c.D) << 20U) | (static_cast<uint64_t>(c.S) << 28U) |
              (static_cast<uint64_t>(lUse) << 36U) | (static_cast<uint64_t>(lAlnBlk) << 44U) |
              (static_cast<uint64_t>(c.M) << 50U);
    p.pack1 = static_cast<uint64_t>(safeSt) | (static_cast<uint64_t>(mStartC) << 13U) |
              (mBaseB << 21U) | (mRemB << 41U) | (static_cast<uint64_t>(padMaskOff >> 5U) << 49U);
    p.pack2 = static_cast<uint64_t>(alnOff >> 5U) | (static_cast<uint64_t>(tOff >> 5U) << 13U) |
              (static_cast<uint64_t>(toutOff >> 5U) << 26U) | (static_cast<uint64_t>(outOff >> 5U) << 39U);
    return true;
}

static inline bool TryVnchw16(GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, aclrtStream stream,
                              const PeoCtx& c, uint32_t lUse)
{
    const uint32_t lKeep = (lUse + 7U) & ~7U;
    if (!CanUseVnchw16(c, lUse, lKeep)) {
        return false;
    }
    const uint32_t safeMax = (c.effMaxCores > 0U) ? c.effMaxCores : 1U;
    const uint32_t strideM = ((c.M + 15U) / 16U <= safeMax) ? 16U : ((c.M + safeMax - 1U) / safeMax);
    const uint32_t safeSt = (strideM > 0U) ? strideM : 1U;
    const uint32_t want = (c.M + safeSt - 1U) / safeSt;
    NsPeo::Vnchw16Params p{};
    if (want < 1U || want > c.effMaxCores || want > 255U || safeSt < 2U || safeSt > 16U ||
        (safeSt * c.L) > 2048U || !Vnchw16FitLayout(c, want, safeSt, lUse, lKeep, p)) {
        return false;
    }
    p.x = reinterpret_cast<uint64_t>(x);
    p.z = reinterpret_cast<uint64_t>(z);
    p.pad_mask = reinterpret_cast<uint64_t>(pad_mask);
    NsPeo::Vnchw16Packet3 pkt{};
    pkt.s0.p = p;
    pkt.s1.p = p;
    pkt.s2 = p;
    peo_vnchw16_kernel<<<want, nullptr, stream>>>(pkt);
    return true;
}

static inline bool CanUsePd64(const PeoCtx& c)
{
    return c.M <= 16U && c.L <= 64U && c.P >= 2U && c.P <= 255U && c.D >= 2U && c.D <= 32U &&
           ((c.D & 1U) == 0U) && ((c.pd64 & 7ULL) == 0ULL) && c.pd64 <= 64ULL &&
           c.totalMask <= 255ULL && c.totalOut <= 1024ULL;
}

static inline void LaunchGeneralGather(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, aclrtStream stream, const PeoCtx& c, uint32_t lUse)
{
    if (c.L <= NsPeo::kGatherMaxElems && c.pd64 <= static_cast<uint64_t>(NsPeo::kGatherMaxElems)) {
        if (CanUsePd64(c)) {
            const uint64_t packed = static_cast<uint64_t>(c.M) | (static_cast<uint64_t>(c.L) << 8U) |
                                    (static_cast<uint64_t>(c.P) << 16U) | (static_cast<uint64_t>(c.D) << 24U) |
                                    (static_cast<uint64_t>(c.S) << 32U);
            peo_t1_ovlp_pd64_kernel<<<1U, nullptr, stream>>>(x, z, pad_mask, packed);
            return;
        }
        if (TryVnchw16(x, z, pad_mask, stream, c, lUse)) {
            return;
        }
        const uint32_t stepM = HostStepFor64B(static_cast<uint32_t>(c.pd64));
        const uint32_t safeStep = (stepM > 0U) ? stepM : 1U;
        const uint32_t mBlocks = (c.M + safeStep - 1U) / safeStep;
        const uint32_t want = ClampWant(static_cast<uint32_t>((c.workBytes + 22527ULL) / 22528ULL),
                                        c.effMaxCores, mBlocks);
        const BlockPart bp = ComputeBlockPart(mBlocks, want, c.maskBlocks64);
        peo_general_batch_kernel<<<bp.blockNum, nullptr, stream>>>(
            x, z, pad_mask, c.M, c.L, c.P, c.D, c.S,
            safeStep, bp.baseB, bp.remB, bp.maskBaseB, bp.maskRemB);
        return;
    }
    const uint32_t stepMP = HostStepFor64B(c.D);
    const uint64_t safeStep = (stepMP > 0U) ? static_cast<uint64_t>(stepMP) : 1ULL;
    const uint64_t mpBlocks = (c.totalMask + safeStep - 1ULL) / safeStep;
    const uint32_t wantLim = (mpBlocks > 0xFFFFFFFFULL) ? 0xFFFFFFFFU : static_cast<uint32_t>(mpBlocks);
    const uint32_t safeWant = ClampWant(static_cast<uint32_t>((c.workBytes + 24575ULL) / 24576ULL),
                                        c.effMaxCores, wantLim);
    peo_general_fallback_kernel<<<safeWant, nullptr, stream>>>(
        x, z, pad_mask, c.M, c.L, c.P, c.D, c.S, c.padLast, c.maskVal, stepMP,
        static_cast<uint32_t>(mpBlocks / safeWant), static_cast<uint32_t>(mpBlocks % safeWant),
        static_cast<uint32_t>(c.maskBlocks64 / safeWant), static_cast<uint32_t>(c.maskBlocks64 % safeWant));
}

}  // namespace NsPeoHost

#endif  // PEO_OPP_BUILD

#endif  // PEO_DISPATCH_H
