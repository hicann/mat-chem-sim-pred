/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_EC_CHUNKED20_H
#define KUNIT_EC_CHUNKED20_H

#include "kunit_ec_prefix.h"
#include "kunit_ec_ties.h"

namespace ec_coal_dev {

#ifndef __DAV_C220_CUBE__

template <int32_t N, int32_t B_SIZE>
__aicore__ inline bool EcAllPairsSpecTryFast(
    const EcBaseLayout& l, const EcMaskRegs& m, const EcKernelArgs& args,
    __ubuf__ float* negIdxF, __ubuf__ uint32_t* grpPre,
    __ubuf__ uint32_t* subGrp, __ubuf__ float* subSc, __ubuf__ uint32_t* invLoc, int32_t lo, int32_t hi)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t kp = static_cast<int32_t>(args.numUnique);
    __ubuf__ float* props = EcSort<N>(l.bufA, l.bufB, l.scores, reinterpret_cast<__ubuf__ uint32_t*>(negIdxF));
    __ubuf__ float* negOrdF = reinterpret_cast<__ubuf__ float*>(l.ord);
    EcExtractIdx<N>(l.ord, props);
    EcExtractVal<N>(l.scores, props);
    pipe_barrier(PIPE_V);
    uint32_t spAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.scoresPad)) + 28u;
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(l.bufA), l.idx4, spAddr, 8, kRep);
    pipe_barrier(PIPE_V);
    vcmpv_ne(m.maskFirst, l.scores, l.bufA, kRep, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    __ubuf__ uint32_t* mb32 = EcSelectBucketMaskNeg<N>(negOrdF, m.maskS, m.maskD, m.maskNew, k, lo, hi, true);
    EcCompactU32(reinterpret_cast<__ubuf__ uint32_t*>(subSc), l.ord, mb32, k);
    EcCompactU32(subGrp, grpPre, mb32, k);
    pipe_barrier(PIPE_V);
    __ubuf__ float* p2 = EcSort<B_SIZE>(l.bufA, l.bufB, subSc, subGrp);
    EcExtractIdx<B_SIZE>(invLoc, p2);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    if (EcCheckAllPairs(m.maskFirst, k, kp)) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        EcStoreInvSlice(args.inverse, lo, invLoc, hi - lo);
        return true;
    }
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    float negOne = -1.0f;
    vmuls(negOrdF, negOrdF, negOne, kRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(l.ord), negOrdF, kRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    return false;
}

template <int32_t N, int32_t B_SIZE, bool LARGE_NODES>
__aicore__ inline void EcAllPairsSpecInvCore(
    const EcBaseLayout& l, const EcMaskRegs& m, const EcKernelArgs& args,
    __ubuf__ float* negIdxF, __ubuf__ uint32_t* grpPre, __ubuf__ float* subOrdF,
    __ubuf__ uint32_t* subGrp, __ubuf__ float* subSc, __ubuf__ uint32_t* invLoc,
    __ubuf__ float* scratch, int32_t lo, int32_t hi, bool checkM12ForMaskNew)
{
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t kp = static_cast<int32_t>(args.numUnique);
    if constexpr (!LARGE_NODES) {
        if (EcAllPairsSpecTryFast<N, B_SIZE>(l, m, args, negIdxF, grpPre, subGrp, subSc, invLoc, lo, hi)) {
            return;
        }
    } else {
        __ubuf__ float* props = EcSort<N>(l.bufA, l.bufB, l.scores, l.idx0);
        EcExtractIdx<N>(l.ord, props);
        pipe_barrier(PIPE_V);
        EcBuildMaskFirst<N, true>(l, m.maskFirst, m.maskS, m.maskD, m.maskNew, k);
    }
    if (!checkM12ForMaskNew || k - kp > 12) {
        EcBuildMaskNewFromBit0(m.bit0, m.maskFirst, m.maskS, m.maskNew, true);
    }
    __ubuf__ uint32_t* grpU32 = reinterpret_cast<__ubuf__ uint32_t*>(l.bufB + N);
    EcPrefixSumSmart<N>(grpU32, m.maskFirst, m.maskNew, l.idx0, l.idx4, scratch, scratch + 2 * N,
                        l.bufB, m.maskS, k, kp, false);
    EcBucketInvEmit<N, B_SIZE>(args.inverse, l.ord, grpU32, l.scores, m.maskS, m.maskD, m.maskNew,
                               subOrdF, subGrp, subSc, scratch, scratch + 2 * B_SIZE, invLoc, k, lo, hi);
}

__aicore__ inline void EcMultiBatchSingleLargeGroup(
    __gm__ const float* attr, __gm__ float* outAttr, __ubuf__ uint32_t* ord,
    __ubuf__ float* aa, __ubuf__ float* oo, int32_t curG, int32_t st0, int32_t ed0,
    int32_t d, uint16_t dBlk, bool smallD, uint8_t drep, int32_t maxRows)
{
    if (smallD) {
        EcMaskCount(d);
    }
    float zeroVal = 0.0f;
    vector_dup(oo, zeroVal, drep, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    for (int32_t q0 = st0; q0 < ed0; q0 += maxRows) {
        int32_t cnt = (ed0 - q0 < maxRows) ? (ed0 - q0) : maxRows;
        for (int32_t k = 0; k < cnt; ++k) {
            copy_gm_to_ubuf(aa + k * d, const_cast<__gm__ float*>(attr + ord[q0 + k] * d), 0, 1, dBlk, 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        for (int32_t k = 0; k < cnt; ++k) {
            vadd(oo, oo, aa + k * d, drep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    }
    if (smallD) {
        EcMaskNormAll();
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(outAttr + curG * d, oo, 0, 1, dBlk, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
}

__aicore__ inline void EcMultiBatchSmallGroupRange(
    __gm__ const float* attr, __gm__ float* outAttr,
    __ubuf__ uint32_t* ord, __ubuf__ const int32_t* stP, __ubuf__ float* aa, __ubuf__ float* oo,
    int32_t k, int32_t kp, int32_t d, uint16_t dBlk, bool smallD, uint8_t drep,
    int32_t curG, int32_t endG, int32_t st0)
{
    int32_t batchRows = ((endG == kp) ? k : stP[endG]) - st0;
    int32_t batchNg = endG - curG;
    for (int32_t idx = 0; idx < batchRows; ++idx) {
        copy_gm_to_ubuf(aa + idx * d, const_cast<__gm__ float*>(attr + ord[st0 + idx] * d), 0, 1, dBlk, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    if (smallD) {
        EcMaskCount(d);
    }
    float zeroVal = 0.0f;
    int32_t st = 0;
    for (int32_t g = curG; g < endG; ++g) {
        int32_t ed = ((g + 1 == kp) ? k : stP[g + 1]) - st0;
        int32_t outOff = (g - curG) * d;
        if (ed - st == 1) {
            vadds(oo + outOff, aa + st * d, zeroVal, drep, 1, 1, 8, 8);
        } else {
            vadd(oo + outOff, aa + st * d, aa + (st + 1) * d, drep, 1, 1, 1, 8, 8, 8);
            for (int32_t q = st + 2; q < ed; ++q) {
                pipe_barrier(PIPE_V);
                vadd(oo + outOff, oo + outOff, aa + q * d, drep, 1, 1, 1, 8, 8, 8);
            }
        }
        st = ed;
    }
    if (smallD) {
        EcMaskNormAll();
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(outAttr + curG * d, oo, 0, 1, static_cast<uint16_t>((batchNg * d) >> 3), 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
}

__aicore__ inline void EcMultiBatchAttrFallback(
    __gm__ const float* attr, __gm__ float* outAttr,
    __ubuf__ uint32_t* ord, __ubuf__ int32_t* stP, __ubuf__ float* aa, __ubuf__ float* oo,
    int32_t k, int32_t kp, int32_t d, int32_t g0, int32_t g1, int32_t maxRows)
{
    uint16_t dBlk = static_cast<uint16_t>(d >> 3);
    bool smallD = (d < 64);
    uint8_t drep = smallD ? 1 : static_cast<uint8_t>(d >> 6);
    int32_t curG = g0;
    while (curG < g1) {
        int32_t st0 = stP[curG];
        int32_t ed0 = (curG + 1 == kp) ? k : stP[curG + 1];
        if (ed0 - st0 > maxRows) {
            EcMultiBatchSingleLargeGroup(attr, outAttr, ord, aa, oo, curG, st0, ed0, d, dBlk, smallD, drep, maxRows);
            ++curG;
            continue;
        }
        int32_t endG = curG + 1;
        while (endG < g1 && (endG - curG) < maxRows) {
            int32_t nxtEd = (endG + 1 == kp) ? k : stP[endG + 1];
            if (nxtEd - st0 > maxRows) {
                break;
            }
            ++endG;
        }
        EcMultiBatchSmallGroupRange(attr, outAttr, ord, stP, aa, oo, k, kp, d, dBlk, smallD, drep, curG, endG, st0);
        curG = endG;
    }
}

__aicore__ inline void EcLoadGroupSliceWithDups(
    __gm__ const float* attr, __ubuf__ uint32_t* ord, __ubuf__ const int32_t* stP,
    __ubuf__ float* aa, __ubuf__ float* oo, uint8_t* dupLg, int32_t& dupCnt, int32_t& st,
    int32_t g0, int32_t gLo, int32_t gHi, int32_t k, int32_t kp, int32_t d, uint16_t dBlk)
{
    for (int32_t g = gLo; g < gHi; ++g) {
        int32_t ed = (g + 1 == kp) ? k : stP[g + 1];
        int32_t lg = g - g0;
        copy_gm_to_ubuf(oo + lg * d, const_cast<__gm__ float*>(attr + ord[st] * d), 0, 1, dBlk, 0, 0);
        for (int32_t q = st + 1; q < ed; ++q) {
            copy_gm_to_ubuf(aa + dupCnt * d, const_cast<__gm__ float*>(attr + ord[q] * d), 0, 1, dBlk, 0, 0);
            dupLg[dupCnt++] = static_cast<uint8_t>(lg);
        }
        st = ed;
    }
}

__aicore__ inline void EcAccumDupSlice(
    __ubuf__ float* oo, __ubuf__ float* aa, const uint8_t* dupLg,
    int32_t jLo, int32_t jHi, int32_t d, uint8_t drep)
{
    int32_t prevLg = -1;
    for (int32_t j = jLo; j < jHi; ++j) {
        int32_t lg = static_cast<int32_t>(dupLg[j]);
        if (lg == prevLg) {
            pipe_barrier(PIPE_V);
        }
        vadd(oo + lg * d, oo + lg * d, aa + j * d, drep, 1, 1, 1, 8, 8, 8);
        prevLg = lg;
    }
}

template <int32_t N, int32_t INV_B, bool LARGE_NODES>
__aicore__ inline void EcGen20InvCore(
    const EcBaseLayout& l, const EcMaskRegs& m, const EcKernelArgs& args, int32_t bid)
{
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t kp = static_cast<int32_t>(args.numUnique);
    if (bid == 0) {
        EcEmitOutSrcDstHelper<N>(args.outSrc, args.outDst, l,
                                 reinterpret_cast<__ubuf__ uint32_t*>(m.maskFirst), k, kp, LARGE_NODES, false);
    }
    int32_t lo = bid * INV_B;
    if (lo >= k) {
        return;
    }
    int32_t hi = (lo + INV_B < k) ? (lo + INV_B) : k;
    if (k - kp > 12) {
        EcBuildMaskNewFromBit0(m.bit0, m.maskFirst, m.maskS, m.maskNew, true);
    }
    __ubuf__ float* pbuf = EcUbPtr<float>(l.auxOff + 10240);
    __ubuf__ uint32_t* grpU32 = reinterpret_cast<__ubuf__ uint32_t*>(l.bufB + N);
    EcPrefixSumSmart<N>(grpU32, m.maskFirst, m.maskNew, l.idx0, l.idx4, pbuf, pbuf + 2 * N,
                        l.bufB, m.maskS, k, kp, false);
    EcBucketInvEmit<N, INV_B>(
        args.inverse, l.ord, grpU32, l.scores, m.maskS, m.maskD, m.maskNew,
        EcUbPtr<float>(l.auxOff + 2048), EcUbPtr<uint32_t>(l.auxOff + 2048 + INV_B * 4),
        EcUbPtr<float>(l.auxOff + 2048 + 2 * INV_B * 4), pbuf, pbuf + 2 * INV_B,
        EcUbPtr<uint32_t>(l.auxOff + 2048 + 3 * INV_B * 4), k, lo, hi);
}

__aicore__ inline void EcGen20AttrSmallDupBatch(
    const EcKernelArgs& args, __ubuf__ uint32_t* ord, __ubuf__ const int32_t* stP,
    __ubuf__ float* aa, __ubuf__ float* oo, int32_t g0, int32_t g1, int32_t rStart,
    int32_t k, int32_t kp, int32_t d, uint16_t dBlk)
{
    uint8_t dupLg[64];
    int32_t dupCnt = 0;
    int32_t st = rStart;
    EcLoadGroupSliceWithDups(args.attr, ord, stP, aa, oo, dupLg, dupCnt, st, g0, g0, g1, k, kp, d, dBlk);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    if (dupCnt > 0) {
        bool smallD = (d < 64);
        uint8_t drep = smallD ? 1 : static_cast<uint8_t>(d >> 6);
        if (smallD) { EcMaskCount(d); }
        EcAccumDupSlice(oo, aa, dupLg, 0, dupCnt, d, drep);
        if (smallD) { EcMaskNormAll(); }
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(args.outAttr + g0 * d, oo, 0, 1, static_cast<uint16_t>(((g1 - g0) * d) >> 3), 0, 0);
}

template <int32_t N>
__aicore__ inline void EcGen20AttrCore(
    const EcBaseLayout& l, const EcMaskRegs& m, const EcKernelArgs& args, int32_t bid, int32_t invCores)
{
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t kp = static_cast<int32_t>(args.numUnique);
    int32_t d = static_cast<int32_t>(args.attrDim);
    uint16_t dBlk = static_cast<uint16_t>(d >> 3);
    static constexpr uint64_t kAbufBase = (N <= 512) ? 61440ULL : 147456ULL;
    static constexpr int32_t kHalfBytes = (N <= 512) ? 65536 : 24064;
    __ubuf__ float* aa = EcUbPtr<float>(kAbufBase);
    __ubuf__ float* oo = EcUbPtr<float>(kAbufBase + kHalfBytes);
    __ubuf__ int32_t* stP = EcUbPtr<int32_t>(l.auxOff + 2048);
    EcCompactU32(reinterpret_cast<__ubuf__ uint32_t*>(stP), l.idx0,
                 reinterpret_cast<__ubuf__ uint32_t*>(m.maskFirst), k);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    int32_t attrId = bid - invCores;
    int32_t attrBlks = args.blocks - invCores;
    int32_t g0 = EcSafeDivI32(kp * attrId, attrBlks);
    int32_t g1 = (attrId + 1 == attrBlks) ? kp : EcSafeDivI32(kp * (attrId + 1), attrBlks);
    int32_t ng = g1 - g0;
    if (ng <= 0) {
        return;
    }
    int32_t maxRows = EcSafeDivI32(kHalfBytes, d * 4);
    int32_t rStart = stP[g0];
    int32_t rEnd = (g1 == kp) ? k : stP[g1];
    int32_t nDups = (rEnd - rStart) - ng;
    if (ng <= maxRows && nDups <= maxRows && nDups <= 64) {
        EcGen20AttrSmallDupBatch(args, l.ord, stP, aa, oo, g0, g1, rStart, k, kp, d, dBlk);
        return;
    }
    EcMultiBatchAttrFallback(args.attr, args.outAttr, l.ord, stP, aa, oo, k, kp, d, g0, g1, maxRows);
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcGen20CoreExec(const EcKernelArgs& args)
{
    static constexpr int32_t kInvCores = (N <= 512) ? 2 : 4;
    static constexpr int32_t kInvB = N / kInvCores;
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t bid = static_cast<int32_t>(get_block_idx());
    EcMaskNormAll();
    EcBaseLayout l = EcMakeBaseLayout<N>();
    EcMaskRegs m = EcMakeMaskRegs(l.auxOff);
    EcLoadSrcDstPair<N>(l, args.src, args.dst, k, false);
    EcPrepScorePadsAndIdx<N>(l, true, true);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    EcComputeScores<N, LARGE_NODES>(l, k, static_cast<int32_t>(args.numNodes), false);
    __ubuf__ float* props = EcSort<N>(l.bufA, l.bufB, l.scores, l.idx0);
    EcExtractIdx<N>(l.ord, props);
    if constexpr (!LARGE_NODES) {
        EcExtractVal<N>(l.scores, props);
    }
    pipe_barrier(PIPE_V);
    EcBuildMaskFirst<N, LARGE_NODES>(l, m.maskFirst, m.maskS, m.maskD, m.maskNew, k);
    if (bid < kInvCores) {
        EcGen20InvCore<N, kInvB, LARGE_NODES>(l, m, args, bid);
        return;
    }
    EcGen20AttrCore<N>(l, m, args, bid, kInvCores);
}

#endif

}

#endif
