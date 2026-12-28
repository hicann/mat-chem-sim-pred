/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_EC_UNIQUE_H
#define KUNIT_EC_UNIQUE_H

#include "kunit_ec_prefix.h"
#include "kunit_ec_ties.h"

namespace ec_coal_dev {

#ifndef __DAV_C220_CUBE__

template <int32_t N, int32_t B_SIZE>
__aicore__ inline void EcUniqPrepNegIdx(
    __ubuf__ uint32_t* idx0, __ubuf__ float* subSc, __ubuf__ float* negIdxF)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    static constexpr uint8_t kBrep = static_cast<uint8_t>((B_SIZE + 63) >> 6);
    float negBig = -3.4e38f;
    float negOne = -1.0f;
    vector_dup(subSc, negBig, kBrep, 1, 1, 8, 0);
    vconv_s322f32(negIdxF, reinterpret_cast<__ubuf__ int32_t*>(idx0), kRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(negIdxF, negIdxF, negOne, kRep, 1, 1, 8, 8);
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcUniqInvFallbackPath(
    const EcBaseLayout& l, const EcKernelArgs& args,
    __ubuf__ uint8_t* maskEq, __ubuf__ uint8_t* m0, __ubuf__ uint8_t* m1,
    __ubuf__ float* subOrdF, __ubuf__ uint32_t* subGrp, __ubuf__ float* subSc,
    __ubuf__ uint32_t* invLoc, int32_t lo, int32_t hi, bool fromNegOrd)
{
    static constexpr int32_t kBSize = 256;
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t nodes = static_cast<int32_t>(args.numNodes);
    if (fromNegOrd) {
        __ubuf__ float* negOrdF = reinterpret_cast<__ubuf__ float*>(l.ord);
        float negOne = -1.0f;
        vmuls(negOrdF, negOrdF, negOne, kRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(l.ord), negOrdF, kRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        __ubuf__ float* props = EcSort<N>(l.bufA, l.bufB, l.scores, l.idx0);
        EcExtractIdx<N>(l.ord, props);
        EcExtractVal<N>(l.scores, props);
        pipe_barrier(PIPE_V);
    }
    EcUniqueScoresTieFix<N>(l, maskEq, k, nodes);
    EcBucketInvEmit<N, kBSize>(args.inverse, l.ord, l.idx0, l.scores, maskEq, m0, m1,
                               subOrdF, subGrp, subSc, l.bufA, l.bufB, invLoc, k, lo, hi);
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcUniqInvCoreRun(
    const EcBaseLayout& l, const EcKernelArgs& args,
    __ubuf__ uint8_t* maskEq, __ubuf__ uint8_t* m0, __ubuf__ uint8_t* m1, __ubuf__ uint8_t* m2,
    __ubuf__ float* negIdxF, __ubuf__ float* subSc, __ubuf__ uint32_t* subGrp,
    __ubuf__ uint32_t* invLoc, __ubuf__ float* subOrdF, int32_t lo, int32_t hi, bool specLarge)
{
    static constexpr int32_t kBSize = 256;
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t nodes = static_cast<int32_t>(args.numNodes);
    if constexpr (LARGE_NODES) {
        if (!specLarge) {
            EcUniqInvFallbackPath<N, LARGE_NODES>(l, args, maskEq, m0, m1, subOrdF, subGrp, subSc, invLoc,
                                                  lo, hi, false);
            return;
        }
    }
    __ubuf__ float* props = EcSort<N>(l.bufA, l.bufB, l.scores, reinterpret_cast<__ubuf__ uint32_t*>(negIdxF));
    EcExtractScoreEqIfLarge<N, LARGE_NODES>(l, props, maskEq);
    __ubuf__ float* negOrdF = reinterpret_cast<__ubuf__ float*>(l.ord);
    __ubuf__ uint32_t* mb32 = EcSelectBucketMaskNeg<N>(negOrdF, m0, m1, m2, k, lo, hi, true);
    EcCompactU32(reinterpret_cast<__ubuf__ uint32_t*>(subSc), l.ord, mb32, k);
    EcCompactU32(subGrp, l.idx0, mb32, k);
    pipe_barrier(PIPE_V);
    __ubuf__ float* p2 = EcSort<kBSize>(l.bufA, l.bufB, subSc, subGrp);
    EcExtractIdx<kBSize>(invLoc, p2);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    if constexpr (LARGE_NODES) {
        wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        uint64_t anyEq = EcAnyMaskBits(reinterpret_cast<__ubuf__ const uint64_t*>(maskEq), k);
        if (anyEq != 0ULL || nodes > 4194304) {
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            EcUniqInvFallbackPath<N, LARGE_NODES>(l, args, maskEq, m0, m1, subOrdF, subGrp, subSc, invLoc,
                                                  lo, hi, true);
            return;
        }
    }
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    EcStoreInvSlice(args.inverse, lo, invLoc, hi - lo);
}

__aicore__ inline void EcUniqD8CommitOut(
    const EcKernelArgs& args, __ubuf__ int32_t* os, __ubuf__ int32_t* od, __ubuf__ float* oo, int32_t k)
{
    uint32_t kbytes = static_cast<uint32_t>(k * 4);
    copy_ubuf_to_gm_align_b32(args.outSrc, os, 0, 1, kbytes, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(args.outDst, od, 0, 1, kbytes, 0, 0, 0, 0);
    copy_ubuf_to_gm(args.outAttr, oo, 0, 1, static_cast<uint16_t>(k), 0, 0);
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcUniqD8AttrCoreRun(
    const EcBaseLayout& l, const EcKernelArgs& args,
    __ubuf__ uint8_t* maskEq, __ubuf__ float* aa, __ubuf__ float* oo)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t nodes = static_cast<int32_t>(args.numNodes);
    __ubuf__ float* props = EcSort<N>(l.bufA, l.bufB, l.scores, l.idx0);
    EcExtractScoreEqIfLarge<N, LARGE_NODES>(l, props, maskEq);
    __ubuf__ int32_t* os = reinterpret_cast<__ubuf__ int32_t*>(l.sf);
    __ubuf__ int32_t* od = reinterpret_cast<__ubuf__ int32_t*>(l.tf);
    __ubuf__ uint32_t* ordByte = reinterpret_cast<__ubuf__ uint32_t*>(l.bufA);
    __ubuf__ int32_t* rowOff = reinterpret_cast<__ubuf__ int32_t*>(l.bufB);
    vmuls(reinterpret_cast<__ubuf__ int32_t*>(ordByte),
          reinterpret_cast<__ubuf__ int32_t*>(l.ord), 4, kRep, 1, 1, 8, 8);
    vmuls(rowOff, reinterpret_cast<__ubuf__ int32_t*>(l.ord), 32, kRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(os), ordByte,
            static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.s)), 8, kRep);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(od), ordByte,
            static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.t)), 8, kRep);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    int32_t rows8 = (k + 7) & ~7;
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(oo), reinterpret_cast<__ubuf__ uint32_t*>(rowOff),
             static_cast<uint32_t>(reinterpret_cast<uint64_t>(aa)), 8, 1, static_cast<uint8_t>(rows8 >> 3));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if constexpr (LARGE_NODES) {
        wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        __ubuf__ const uint64_t* e64 = reinterpret_cast<__ubuf__ const uint64_t*>(maskEq);
        if (EcAnyMaskBits(e64, k) != 0ULL || nodes > 4194304) {
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            EcD8TieFixFallback(e64, os, od, l.ord, aa, oo, k, nodes);
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            EcUniqD8CommitOut(args, os, od, oo, k);
            return;
        }
    }
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    EcUniqD8CommitOut(args, os, od, oo, k);
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcUniqD8Exec(const EcKernelArgs& args)
{
    static constexpr int32_t kBSize = 256;
    int32_t bid = static_cast<int32_t>(get_block_idx());
    int32_t k = static_cast<int32_t>(args.numEdges);
    bool isAttr = (bid == 0);
    int32_t lo = (bid - 1) * kBSize;
    if (!isAttr && lo >= k) {
        return;
    }
    int32_t hi = (lo + kBSize < k) ? (lo + kBSize) : k;
    EcMaskNormAll();
    EcBaseLayout l = EcMakeBaseLayout<N>();
    __ubuf__ float* negIdxF = EcUbPtr<float>(l.auxOff + 1024);
    __ubuf__ float* subSc = EcUbPtr<float>(l.auxOff + 3072);
    __ubuf__ float* aa = EcUbPtr<float>(l.auxOff + 8192);
    __ubuf__ float* oo = EcUbPtr<float>(l.auxOff + 8192 + 32768);
    EcLoadSrcDstPair<N>(l, args.src, args.dst, k, false);
    if (isAttr) {
        copy_gm_to_ubuf(aa, const_cast<__gm__ float*>(args.attr), 0, 1, static_cast<uint16_t>(k), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    EcPrepScorePadsAndIdx<N>(l, LARGE_NODES, LARGE_NODES);
    if (!isAttr) {
        EcUniqPrepNegIdx<N, kBSize>(l.idx0, subSc, negIdxF);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    EcComputeScores<N, LARGE_NODES>(l, k, static_cast<int32_t>(args.numNodes), true);
    if (!isAttr) {
        EcUniqInvCoreRun<N, LARGE_NODES>(
            l, args, EcUbPtr<uint8_t>(l.auxOff), EcUbPtr<uint8_t>(l.auxOff + 256),
            EcUbPtr<uint8_t>(l.auxOff + 512), EcUbPtr<uint8_t>(l.auxOff + 768),
            negIdxF, subSc, EcUbPtr<uint32_t>(l.auxOff + 4096),
            EcUbPtr<uint32_t>(l.auxOff + 5120), EcUbPtr<float>(l.auxOff + 6144), lo, hi, true);
        return;
    }
    EcUniqD8AttrCoreRun<N, LARGE_NODES>(l, args, EcUbPtr<uint8_t>(l.auxOff), aa, oo);
}

template <int32_t N>
__aicore__ inline void EcUniqD4GatherAndStoreAttr(
    const EcBaseLayout& l, const EcKernelArgs& args,
    __ubuf__ int32_t* os, __ubuf__ int32_t* od,
    __ubuf__ int32_t* colbuf, __ubuf__ uint32_t* pat, __ubuf__ float* aa, __ubuf__ float* oo)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    int32_t k = static_cast<int32_t>(args.numEdges);
    uint32_t kbytes = static_cast<uint32_t>(k * 4);
    int32_t rows8 = (k + 7) & ~7;
    int32_t rows16 = (k + 15) & ~15;
    __ubuf__ int32_t* rowOff = reinterpret_cast<__ubuf__ int32_t*>(l.bufA);
    __ubuf__ uint32_t* brcbTmp = reinterpret_cast<__ubuf__ uint32_t*>(oo + 4096);
    __ubuf__ uint32_t* byte4 = reinterpret_cast<__ubuf__ uint32_t*>(oo + 8192);
    vmuls(rowOff, reinterpret_cast<__ubuf__ int32_t*>(l.ord), 16, kRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vbrcb(brcbTmp, reinterpret_cast<__ubuf__ uint32_t*>(rowOff), 1, 8, static_cast<uint8_t>(rows8 >> 3));
    pipe_barrier(PIPE_V);
    EcCompactU32(byte4, brcbTmp, pat, rows8 * 8);
    pipe_barrier(PIPE_V);
    vadd(reinterpret_cast<__ubuf__ int32_t*>(byte4), reinterpret_cast<__ubuf__ int32_t*>(byte4),
         colbuf, static_cast<uint8_t>(rows16 >> 4), 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    uint32_t aaAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(aa));
    if ((k & 15) == 0) {
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(oo), byte4, aaAddr, 8, static_cast<uint8_t>(k >> 4));
    } else {
        EcMaskCount(k * 4);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(oo), byte4, aaAddr, 8, 1);
        EcMaskNormAll();
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(args.outSrc, os, 0, 1, kbytes, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(args.outDst, od, 0, 1, kbytes, 0, 0, 0, 0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    if (((k * 4) & 7) == 0) {
        copy_ubuf_to_gm(args.outAttr, oo, 0, 1, static_cast<uint16_t>((k * 4) >> 3), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(args.outAttr, oo, 0, 1, static_cast<uint32_t>(k * 16), 0, 0, 0, 0);
    }
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcUniqD4AttrCoreRun(
    const EcBaseLayout& l, const EcKernelArgs& args,
    __ubuf__ uint8_t* maskEq, __ubuf__ int32_t* colbuf, __ubuf__ uint32_t* pat,
    __ubuf__ float* aa, __ubuf__ float* oo)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    int32_t k = static_cast<int32_t>(args.numEdges);
    __ubuf__ float* props = EcSort<N>(l.bufA, l.bufB, l.scores, l.idx0);
    EcExtractIdx<N>(l.ord, props);
    if constexpr (LARGE_NODES) {
        EcExtractVal<N>(l.scores, props);
    }
    pipe_barrier(PIPE_V);
    __ubuf__ int32_t* os = reinterpret_cast<__ubuf__ int32_t*>(l.sf);
    __ubuf__ int32_t* od = reinterpret_cast<__ubuf__ int32_t*>(l.tf);
    bool osReady = false;
    if constexpr (LARGE_NODES) {
        osReady = EcUniqueScoresTieFix<N>(l, maskEq, k, static_cast<int32_t>(args.numNodes));
    }
    if (!osReady) {
        __ubuf__ uint32_t* ordByte = reinterpret_cast<__ubuf__ uint32_t*>(l.bufA);
        vmuls(reinterpret_cast<__ubuf__ int32_t*>(ordByte),
              reinterpret_cast<__ubuf__ int32_t*>(l.ord), 4, kRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(os), ordByte,
                static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.s)), 8, kRep);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(od), ordByte,
                static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.t)), 8, kRep);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    EcUniqD4GatherAndStoreAttr<N>(l, args, os, od, colbuf, pat, aa, oo);
}

__aicore__ inline void EcUniqD4PrepAttrLoad(
    __gm__ const float* attr, __ubuf__ float* aa, __ubuf__ int32_t* colbuf, __ubuf__ uint32_t* pat, int32_t k)
{
    if (((k * 4) & 7) == 0) {
        copy_gm_to_ubuf(aa, const_cast<__gm__ float*>(attr), 0, 1, static_cast<uint16_t>((k * 4) >> 3), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(aa, const_cast<__gm__ float*>(attr),
                                  0, 1, static_cast<uint32_t>(k * 16), 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    for (int32_t c = 0; c < 4; ++c) {
        colbuf[c] = c * 4;
        colbuf[c + 4] = c * 4;
    }
    vector_dup(pat, 0x0f0f0f0fu, 2, 1, 1, 8, 0);
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcUniqD4Exec(const EcKernelArgs& args)
{
    static constexpr int32_t kBSize = 256;
    int32_t bid = static_cast<int32_t>(get_block_idx());
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t lo = (bid - 1) * kBSize;
    if (bid != 0 && lo >= k) {
        return;
    }
    int32_t hi = (lo + kBSize < k) ? (lo + kBSize) : k;
    EcMaskNormAll();
    EcBaseLayout l = EcMakeBaseLayout<N>();
    __ubuf__ int32_t* colbuf = EcUbPtr<int32_t>(l.auxOff + 768);
    __ubuf__ uint32_t* pat = EcUbPtr<uint32_t>(l.auxOff + 1024);
    __ubuf__ float* negIdxF = EcUbPtr<float>(l.auxOff + 1536);
    __ubuf__ float* subSc = EcUbPtr<float>(l.auxOff + 3584);
    __ubuf__ float* aa = EcUbPtr<float>(l.auxOff + 8192);
    __ubuf__ float* oo = EcUbPtr<float>(l.auxOff + 8192 + 16384);
    EcLoadSrcDstPair<N>(l, args.src, args.dst, k, false);
    if (bid == 0) {
        EcUniqD4PrepAttrLoad(args.attr, aa, colbuf, pat, k);
    }
    EcPrepScorePadsAndIdx<N>(l, LARGE_NODES, LARGE_NODES);
    if (bid != 0 && !LARGE_NODES) {
        EcUniqPrepNegIdx<N, kBSize>(l.idx0, subSc, negIdxF);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    EcComputeScores<N, LARGE_NODES>(l, k, static_cast<int32_t>(args.numNodes), false);
    if (bid != 0) {
        EcUniqInvCoreRun<N, LARGE_NODES>(
            l, args, EcUbPtr<uint8_t>(l.auxOff), EcUbPtr<uint8_t>(l.auxOff + 256),
            EcUbPtr<uint8_t>(l.auxOff + 512), EcUbPtr<uint8_t>(l.auxOff + 512),
            negIdxF, subSc, EcUbPtr<uint32_t>(l.auxOff + 4608),
            EcUbPtr<uint32_t>(l.auxOff + 5632), EcUbPtr<float>(l.auxOff + 6656), lo, hi, false);
        return;
    }
    EcUniqD4AttrCoreRun<N, LARGE_NODES>(l, args, EcUbPtr<uint8_t>(l.auxOff), colbuf, pat, aa, oo);
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline bool EcNoAttrSortAndMask(
    const EcBaseLayout& l, const EcMaskRegs& m, int32_t k, int32_t kp)
{
    __ubuf__ float* props = EcSort<N>(l.bufA, l.bufB, l.scores, l.idx0);
    EcExtractIdx<N>(l.ord, props);
    if constexpr (!LARGE_NODES) {
        EcExtractVal<N>(l.scores, props);
    }
    pipe_barrier(PIPE_V);
    EcBuildMaskFirst<N, LARGE_NODES>(l, m.maskFirst, m.maskS, m.maskD, m.maskNew, k);
    if (k == 2 * kp) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
        return EcCheckAllPairs(m.maskFirst, k, kp);
    }
    return false;
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcNoAttrEmitInv(
    const EcBaseLayout& l, const EcMaskRegs& m, const EcKernelArgs& args,
    __ubuf__ float* scratch, __ubuf__ float* onesF,
    int32_t bid, bool isOsCore, int32_t lo, int32_t hi)
{
    static constexpr int32_t kBSize = 128;
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t kp = static_cast<int32_t>(args.numUnique);
    int32_t mCnt = k - kp;
    bool allPairs = EcNoAttrSortAndMask<N, LARGE_NODES>(l, m, k, kp);
    if (bid == 0) {
        EcEmitOutSrcDstHelper<N>(args.outSrc, args.outDst, l,
                                 reinterpret_cast<__ubuf__ uint32_t*>(m.maskFirst), k, kp, LARGE_NODES, allPairs);
        if (isOsCore) {
            return;
        }
    }
    __ubuf__ float* subOrdF = EcUbPtr<float>(l.auxOff + 2048);
    __ubuf__ uint32_t* subGrp = EcUbPtr<uint32_t>(l.auxOff + 2560);
    __ubuf__ float* subSc = EcUbPtr<float>(l.auxOff + 3072);
    __ubuf__ uint32_t* invLoc = EcUbPtr<uint32_t>(l.auxOff + 3584);
    if (!allPairs && mCnt > 0 && mCnt <= 12) {
        EcBucketInvM12Compute<N, kBSize>(
            l.ord, l.idx0, m.maskFirst, l.scores, m.maskS, m.maskD, m.maskNew,
            subOrdF, subGrp, subSc, scratch, invLoc, k, mCnt, lo, hi);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        EcStoreInvSlice(args.inverse, lo, invLoc, hi - lo);
        return;
    }
    if (!allPairs && mCnt > 12) {
        EcBuildMaskNewFromBit0(m.bit0, m.maskFirst, m.maskS, m.maskNew, true);
    }
    __ubuf__ uint32_t* grpU32 = reinterpret_cast<__ubuf__ uint32_t*>(l.bufB + N);
    EcPrefixSumSmart<N>(grpU32, m.maskFirst, m.maskNew, l.idx0, l.idx4, scratch, scratch + 2 * N,
                        onesF, m.maskS, k, kp, allPairs);
    EcBucketInvEmit<N, kBSize>(args.inverse, l.ord, grpU32, l.scores, m.maskS, m.maskD, m.maskNew,
                               subOrdF, subGrp, subSc, scratch, scratch + 2 * kBSize, invLoc, k, lo, hi);
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcNoAttr4CoreExec(const EcKernelArgs& args)
{
    static constexpr int32_t kBSize = 128;
    int32_t bid = static_cast<int32_t>(get_block_idx());
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t kp = static_cast<int32_t>(args.numUnique);
    bool isOsCore = (N == 512) && (bid == 0);
    int32_t invId = (N == 512) ? (bid - 1) : bid;
    int32_t lo = invId * kBSize;
    if (!isOsCore && lo >= k) {
        return;
    }
    int32_t hi = (lo + kBSize < k) ? (lo + kBSize) : k;
    EcMaskNormAll();
    EcBaseLayout l = EcMakeBaseLayout<N>();
    EcMaskRegs m = EcMakeMaskRegs(l.auxOff);
    __ubuf__ float* subSc = EcUbPtr<float>(l.auxOff + 3072);
    __ubuf__ float* scratch = EcUbPtr<float>(l.auxOff + 4096);
    __ubuf__ float* onesF = EcUbPtr<float>(l.auxOff + 4096 + static_cast<uint64_t>(4 * N) * 4u);
    EcLoadSrcDstPair<N>(l, args.src, args.dst, k, false);
    int32_t mCnt = k - kp;
    bool fastM12 = (N == 512) && !LARGE_NODES && !isOsCore && (mCnt > 0) && (mCnt <= 12) && (k != 2 * kp);
    EcPrepScorePadsAndIdx<N>(l, true, true);
    if (fastM12) {
        EcPrepFastM12NegBufs<N, kBSize>(l.idx0, subSc, scratch + 2 * N + 2 * kBSize, m.maskS, scratch, scratch + N);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    EcComputeScores<N, LARGE_NODES>(l, k, static_cast<int32_t>(args.numNodes), false);
    if (fastM12) {
        EcFastM12NegInvPath<N, kBSize>(
            l, args.inverse, scratch, scratch + N, scratch + 2 * N, m.maskS, m.maskD, m.maskNew,
            subSc, EcUbPtr<uint32_t>(l.auxOff + 2560), EcUbPtr<uint32_t>(l.auxOff + 3584),
            reinterpret_cast<__ubuf__ uint32_t*>(m.maskS + 832), k, mCnt, lo, hi);
        return;
    }
    EcNoAttrEmitInv<N, LARGE_NODES>(l, m, args, scratch, onesF, bid, isOsCore, lo, hi);
}

#endif

}

#endif
