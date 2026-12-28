/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_EC_LOCAL5_H
#define KUNIT_EC_LOCAL5_H

#include "kunit_ec_chunked20.h"

namespace ec_coal_dev {

#ifndef __DAV_C220_CUBE__

struct EcLocalAuxBufs {
    __ubuf__ uint32_t* uniqOrd;
    __ubuf__ uint32_t* dupPos;
    __ubuf__ uint32_t* dupOrd;
    __ubuf__ float* subSc;
    __ubuf__ float* scratch;
    __ubuf__ float* aa;
    __ubuf__ float* oo;
};

__aicore__ __attribute__((always_inline)) inline EcLocalAuxBufs EcMakeLocalAuxBufs(uint64_t auxOff)
{
    EcLocalAuxBufs b{};
    b.uniqOrd = EcUbPtr<uint32_t>(auxOff + 2048);
    b.dupPos = EcUbPtr<uint32_t>(auxOff + 4096);
    b.dupOrd = EcUbPtr<uint32_t>(auxOff + 6144);
    b.subSc = EcUbPtr<float>(auxOff + 10240);
    b.scratch = EcUbPtr<float>(auxOff + 12288);
    b.aa = EcUbPtr<float>(auxOff + 30720);
    b.oo = EcUbPtr<float>(auxOff + 30720 + 65536);
    return b;
}

template <int32_t N>
__aicore__ inline void EcLocalAttrGeneralFallback(
    const EcBaseLayout& l, const EcKernelArgs& args,
    __ubuf__ uint32_t* maskFirstU32, __ubuf__ int32_t* stP,
    __ubuf__ float* aa, __ubuf__ float* oo, bool sortedSdReady)
{
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t kp = static_cast<int32_t>(args.numUnique);
    int32_t d = static_cast<int32_t>(args.attrDim);
    EcEmitOutSrcDstHelper<N>(args.outSrc, args.outDst, l, maskFirstU32, k, kp, sortedSdReady, false);
    EcCompactU32(reinterpret_cast<__ubuf__ uint32_t*>(stP), l.idx0, maskFirstU32, k);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    bool smallD = (d < 64);
    uint8_t drep = smallD ? 1 : static_cast<uint8_t>(d >> 6);
    if (smallD) { EcMaskCount(d); }
    float zeroVal = 0.0f;
    int32_t st = stP[0];
    for (int32_t g = 0; g < kp; ++g) {
        int32_t ed = (g + 1 == kp) ? k : stP[g + 1];
        int32_t outOff = g * d;
        int32_t p0 = static_cast<int32_t>(l.ord[st]);
        if (ed - st == 1) {
            vadds(oo + outOff, aa + p0 * d, zeroVal, drep, 1, 1, 8, 8);
        } else {
            vadd(oo + outOff, aa + p0 * d, aa + l.ord[st + 1] * d, drep, 1, 1, 1, 8, 8, 8);
            for (int32_t q = st + 2; q < ed; ++q) {
                pipe_barrier(PIPE_V);
                vadd(oo + outOff, oo + outOff, aa + l.ord[q] * d, drep, 1, 1, 1, 8, 8, 8);
            }
        }
        st = ed;
    }
    if (smallD) { EcMaskNormAll(); }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(args.outAttr, oo, 0, 1, static_cast<uint16_t>((kp * d) >> 3), 0, 0);
}

__aicore__ inline void EcGatherPairAttrD8Or16(
    __ubuf__ float* aa, __ubuf__ float* oo, __ubuf__ float* oo2,
    __ubuf__ int32_t* off0, __ubuf__ int32_t* off1, int32_t d, uint8_t r8)
{
    uint32_t aaAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(aa));
    auto* o0u = reinterpret_cast<__ubuf__ uint32_t*>(oo);
    auto* o1u = reinterpret_cast<__ubuf__ uint32_t*>(oo2);
    auto* f0u = reinterpret_cast<__ubuf__ uint32_t*>(off0);
    auto* f1u = reinterpret_cast<__ubuf__ uint32_t*>(off1);
    if (d == 8) {
        vgatherb(o0u, f0u, aaAddr, 8, 1, r8);
        vgatherb(o1u, f1u, aaAddr, 8, 1, r8);
        return;
    }
    vgatherb(o0u, f0u, aaAddr, 16, 2, r8);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(oo + 8), f0u, aaAddr + 32, 16, 2, r8);
    vgatherb(o1u, f1u, aaAddr, 16, 2, r8);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(oo2 + 8), f1u, aaAddr + 32, 16, 2, r8);
}

template <int32_t N>
__aicore__ inline void EcLocalPairsPrepKeysAndOffs(
    const EcBaseLayout& l, __ubuf__ uint32_t* uniqOrd, __ubuf__ uint32_t* dupOrd,
    __ubuf__ int32_t* off0, __ubuf__ int32_t* off1, int32_t kp, int32_t d, int32_t rows8)
{
    pipe_barrier(PIPE_V);
    vreducev2(uniqOrd, l.ord, l.ord, static_cast<uint8_t>(N >> 6), 1, 1, 8, 0);
    vreducev2(dupOrd, l.ord, l.ord, static_cast<uint8_t>(N >> 6), 1, 2, 8, 0);
    pipe_barrier(PIPE_V);
    if (rows8 > kp) {
        int32_t kpAl = kp & ~7;
        EcMaskCount(rows8 - kpAl);
        vector_dup(off0 + kpAl, 0, 1, 1, 1, 8, 0);
        vector_dup(off1 + kpAl, 0, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
    }
    __ubuf__ uint32_t* uByte = reinterpret_cast<__ubuf__ uint32_t*>(l.bufA);
    EcMaskCount(kp);
    vmuls(reinterpret_cast<__ubuf__ int32_t*>(uByte), reinterpret_cast<__ubuf__ int32_t*>(uniqOrd), 4, 1, 1, 1, 8, 8);
    vmuls(off0, reinterpret_cast<__ubuf__ int32_t*>(uniqOrd), d * 4, 1, 1, 1, 8, 8);
    vmuls(off1, reinterpret_cast<__ubuf__ int32_t*>(dupOrd), d * 4, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(l.sf), uByte,
            static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.s)), 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(l.tf), uByte,
            static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.t)), 8, 1);
    EcMaskNormAll();
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
}

template <int32_t N>
__aicore__ inline bool EcLocalPairsFastAttrD8D16(
    const EcBaseLayout& l, const EcKernelArgs& args,
    __ubuf__ uint8_t* maskFirst, const EcLocalAuxBufs& b, __ubuf__ float* oo2)
{
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t kp = static_cast<int32_t>(args.numUnique);
    int32_t d = static_cast<int32_t>(args.attrDim);
    int32_t rows8 = (kp + 7) & ~7;
    __ubuf__ int32_t* off0 = reinterpret_cast<__ubuf__ int32_t*>(b.scratch);
    __ubuf__ int32_t* off1 = reinterpret_cast<__ubuf__ int32_t*>(b.scratch + N);
    EcLocalPairsPrepKeysAndOffs<N>(l, b.uniqOrd, b.dupOrd, off0, off1, kp, d, rows8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    EcGatherPairAttrD8Or16(b.aa, b.oo, oo2, off0, off1, d, static_cast<uint8_t>(rows8 >> 3));
    pipe_barrier(PIPE_V);
    EcVaddN(b.oo, b.oo, oo2, kp * d);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    if (EcCheckAllPairs(maskFirst, k, kp)) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(args.outSrc, reinterpret_cast<__ubuf__ int32_t*>(l.sf),
                                  0, 1, static_cast<uint32_t>(kp * 4), 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b32(args.outDst, reinterpret_cast<__ubuf__ int32_t*>(l.tf),
                                  0, 1, static_cast<uint32_t>(kp * 4), 0, 0, 0, 0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(args.outAttr, b.oo, 0, 1, static_cast<uint16_t>((kp * d) >> 3), 0, 0);
        return true;
    }
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    return false;
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcLocalAllPairsAttrRun(
    const EcBaseLayout& l, const EcMaskRegs& m, const EcKernelArgs& args,
    const EcLocalAuxBufs& b, __ubuf__ float* oo2)
{
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t d = static_cast<int32_t>(args.attrDim);
    __ubuf__ float* props = EcSort<N>(l.bufA, l.bufB, l.scores, l.idx0);
    EcExtractIdx<N>(l.ord, props);
    if constexpr (!LARGE_NODES) {
        EcExtractVal<N>(l.scores, props);
    }
    pipe_barrier(PIPE_V);
    EcBuildMaskFirst<N, LARGE_NODES>(l, m.maskFirst, m.maskS, m.maskD, m.maskNew, k);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    if ((d == 8 || d == 16) && !LARGE_NODES) {
        if (EcLocalPairsFastAttrD8D16<N>(l, args, m.maskFirst, b, oo2)) {
            return;
        }
        EcLocalAttrGeneralFallback<N>(l, args, reinterpret_cast<__ubuf__ uint32_t*>(m.maskFirst),
                                      reinterpret_cast<__ubuf__ int32_t*>(b.dupPos), b.aa, b.oo, false);
        return;
    }
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    EcLocalAttrGeneralFallback<N>(l, args, reinterpret_cast<__ubuf__ uint32_t*>(m.maskFirst),
                                  reinterpret_cast<__ubuf__ int32_t*>(b.dupPos), b.aa, b.oo, LARGE_NODES);
}

template <int32_t N>
__aicore__ inline void EcLocalInitLoad(
    const EcKernelArgs& args, int32_t bid, EcBaseLayout& l, EcMaskRegs& m, EcLocalAuxBufs& b)
{
    int32_t k = static_cast<int32_t>(args.numEdges);
    EcMaskNormAll();
    l = EcMakeBaseLayout<N>();
    m = EcMakeMaskRegs(l.auxOff);
    b = EcMakeLocalAuxBufs(l.auxOff);
    EcLoadSrcDstPair<N>(l, args.src, args.dst, k, false);
    if (bid == 0) {
        int32_t d = static_cast<int32_t>(args.attrDim);
        copy_gm_to_ubuf(b.aa, const_cast<__gm__ float*>(args.attr), 0, 1, static_cast<uint16_t>((k * d) >> 3), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcLocalAllPairs5CoreExec(const EcKernelArgs& args)
{
    static constexpr int32_t kBSize = 256;
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    static constexpr uint8_t kBrep = static_cast<uint8_t>((kBSize + 63) >> 6);
    int32_t bid = static_cast<int32_t>(get_block_idx());
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t lo = (bid - 1) * kBSize;
    if (bid != 0 && lo >= k) {
        return;
    }
    int32_t hi = (lo + kBSize < k) ? (lo + kBSize) : k;
    EcBaseLayout l{};
    EcMaskRegs m{};
    EcLocalAuxBufs b{};
    EcLocalInitLoad<N>(args, bid, l, m, b);
    EcPrepScorePadsAndIdx<N>(l, true, true);
    if (bid != 0 && !LARGE_NODES) {
        float negBig = -3.4e38f;
        float negOne = -1.0f;
        vector_dup(b.subSc, negBig, kBrep, 1, 1, 8, 0);
        vshr(b.dupPos, l.idx0, 1u, kRep, 1, 1, 8, 8, false);
        vconv_s322f32(reinterpret_cast<__ubuf__ float*>(b.uniqOrd),
                      reinterpret_cast<__ubuf__ int32_t*>(l.idx0), kRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(reinterpret_cast<__ubuf__ float*>(b.uniqOrd),
              reinterpret_cast<__ubuf__ float*>(b.uniqOrd), negOne, kRep, 1, 1, 8, 8);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    EcComputeScores<N, LARGE_NODES>(l, k, static_cast<int32_t>(args.numNodes), false);
    if (bid != 0) {
        EcAllPairsSpecInvCore<N, kBSize, LARGE_NODES>(
            l, m, args, reinterpret_cast<__ubuf__ float*>(b.uniqOrd), b.dupPos,
            EcUbPtr<float>(l.auxOff + 8192), EcUbPtr<uint32_t>(l.auxOff + 9216),
            b.subSc, EcUbPtr<uint32_t>(l.auxOff + 11264), b.scratch, lo, hi, false);
        return;
    }
    EcLocalAllPairsAttrRun<N, LARGE_NODES>(l, m, args, b, EcUbPtr<float>(l.auxOff + 30720 + 98304));
}

__aicore__ inline void EcAddDupRowsD8(
    __ubuf__ float* oo, __ubuf__ float* aa, __ubuf__ const uint32_t* dupPos,
    __ubuf__ const uint32_t* dupOrd, int32_t kp, int32_t mCnt)
{
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    EcMaskCount(8);
    int32_t prevG = -1;
    for (int32_t j = 0; j < mCnt; ++j) {
        int32_t g = static_cast<int32_t>(dupPos[j]) - 1 - j;
        if (g >= 0 && g < kp) {
            int32_t p = static_cast<int32_t>(dupOrd[j]);
            if (g == prevG) { pipe_barrier(PIPE_V); }
            vadd(oo + g * 8, oo + g * 8, aa + p * 8, 1, 1, 1, 1, 8, 8, 8);
            prevG = g;
        }
    }
    EcMaskNormAll();
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcLocalGenAttrFastD8(
    const EcBaseLayout& l, const EcKernelArgs& args,
    __ubuf__ uint8_t* maskS, __ubuf__ uint8_t* maskFirst, const EcLocalAuxBufs& b)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t kp = static_cast<int32_t>(args.numUnique);
    int32_t mCnt = k - kp;
    __ubuf__ uint32_t* maskFirstU32 = reinterpret_cast<__ubuf__ uint32_t*>(maskFirst);
    if (mCnt > 0) {
        if constexpr (!LARGE_NODES) {
            vcmpv_eq(maskS, l.scores, l.bufA, kRep, 1, 1, 1, 8, 8, 8);
        } else {
            vnot(reinterpret_cast<__ubuf__ uint16_t*>(maskS),
                 reinterpret_cast<__ubuf__ uint16_t*>(maskFirst), 1, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
        EcCompactU32(b.dupPos, l.idx0, reinterpret_cast<__ubuf__ uint32_t*>(maskS), k);
        EcCompactU32(b.dupOrd, l.ord, reinterpret_cast<__ubuf__ uint32_t*>(maskS), k);
        set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    }
    EcCompactU32(b.uniqOrd, l.ord, maskFirstU32, k);
    pipe_barrier(PIPE_V);
    EcEmitOutSrcDstHelper<N>(args.outSrc, args.outDst, l, maskFirstU32, k, kp, LARGE_NODES, false);
    int32_t rows8 = (kp + 7) & ~7;
    __ubuf__ int32_t* rowOff = reinterpret_cast<__ubuf__ int32_t*>(b.scratch);
    if (rows8 > kp) {
        vector_dup(rowOff, 0, static_cast<uint8_t>((rows8 + 63) >> 6), 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
    }
    EcMaskCount(kp);
    vmuls(rowOff, reinterpret_cast<__ubuf__ int32_t*>(b.uniqOrd), 32, 1, 1, 1, 8, 8);
    EcMaskNormAll();
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(b.oo), reinterpret_cast<__ubuf__ uint32_t*>(rowOff),
             static_cast<uint32_t>(reinterpret_cast<uint64_t>(b.aa)), 8, 1, static_cast<uint8_t>(rows8 >> 3));
    pipe_barrier(PIPE_V);
    if (mCnt > 0) { EcAddDupRowsD8(b.oo, b.aa, b.dupPos, b.dupOrd, kp, mCnt); }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(args.outAttr, b.oo, 0, 1, static_cast<uint16_t>(kp), 0, 0);
}

template <int32_t N, int32_t B_SIZE>
__aicore__ inline void EcLocalGenInvRun(
    const EcBaseLayout& l, const EcMaskRegs& m, const EcKernelArgs& args,
    const EcLocalAuxBufs& b, int32_t lo, int32_t hi)
{
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t kp = static_cast<int32_t>(args.numUnique);
    int32_t mCnt = k - kp;
    if (mCnt > 0 && mCnt <= 12) {
        EcBucketInvM12Compute<N, B_SIZE>(
            l.ord, l.idx0, m.maskFirst, l.scores, m.maskS, m.maskD, m.maskNew,
            EcUbPtr<float>(l.auxOff + 8192), EcUbPtr<uint32_t>(l.auxOff + 9216), b.subSc,
            b.scratch, EcUbPtr<uint32_t>(l.auxOff + 11264), k, mCnt, lo, hi);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        EcStoreInvSlice(args.inverse, lo, EcUbPtr<uint32_t>(l.auxOff + 11264), hi - lo);
        return;
    }
    if (mCnt > 12) {
        EcBuildMaskNewFromBit0(m.bit0, m.maskFirst, m.maskS, m.maskNew, true);
    }
    __ubuf__ uint32_t* grpU32 = reinterpret_cast<__ubuf__ uint32_t*>(l.bufB + N);
    __ubuf__ float* onesF = EcUbPtr<float>(l.auxOff + 12288 + static_cast<uint64_t>(4 * N) * 4u);
    EcPrefixSumSmart<N>(grpU32, m.maskFirst, m.maskNew, l.idx0, l.idx4, b.scratch, b.scratch + 2 * N,
                        onesF, m.maskS, k, kp, false);
    EcBucketInvEmit<N, B_SIZE>(args.inverse, l.ord, grpU32, l.scores, m.maskS, m.maskD, m.maskNew,
                               EcUbPtr<float>(l.auxOff + 8192), EcUbPtr<uint32_t>(l.auxOff + 9216),
                               b.subSc, b.scratch, b.scratch + 2 * B_SIZE,
                               EcUbPtr<uint32_t>(l.auxOff + 11264), k, lo, hi);
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcLocalGenPostSortDispatch(
    const EcBaseLayout& l, const EcMaskRegs& m, const EcKernelArgs& args,
    const EcLocalAuxBufs& b, int32_t bid, int32_t lo, int32_t hi)
{
    static constexpr int32_t kBSize = 256;
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t mCnt = k - static_cast<int32_t>(args.numUnique);
    __ubuf__ float* props = EcSort<N>(l.bufA, l.bufB, l.scores, l.idx0);
    EcExtractIdx<N>(l.ord, props);
    if constexpr (!LARGE_NODES) {
        EcExtractVal<N>(l.scores, props);
    }
    pipe_barrier(PIPE_V);
    EcBuildMaskFirst<N, LARGE_NODES>(l, m.maskFirst, m.maskS, m.maskD, m.maskNew, k);
    if (bid != 0) {
        EcLocalGenInvRun<N, kBSize>(l, m, args, b, lo, hi);
        return;
    }
    if (mCnt <= 16 && args.attrDim == 8) {
        EcLocalGenAttrFastD8<N, LARGE_NODES>(l, args, m.maskS, m.maskFirst, b);
        return;
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    EcLocalAttrGeneralFallback<N>(l, args, reinterpret_cast<__ubuf__ uint32_t*>(m.maskFirst),
                                  reinterpret_cast<__ubuf__ int32_t*>(b.dupPos), b.aa, b.oo, LARGE_NODES);
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcLocalGeneral5CoreExec(const EcKernelArgs& args)
{
    static constexpr int32_t kBSize = 256;
    int32_t bid = static_cast<int32_t>(get_block_idx());
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t mCnt = k - static_cast<int32_t>(args.numUnique);
    int32_t lo = (bid - 1) * kBSize;
    if (bid != 0 && lo >= k) {
        return;
    }
    int32_t hi = (lo + kBSize < k) ? (lo + kBSize) : k;
    EcBaseLayout l{};
    EcMaskRegs m{};
    EcLocalAuxBufs b{};
    EcLocalInitLoad<N>(args, bid, l, m, b);
    bool fastM12 = !LARGE_NODES && (bid != 0) && (mCnt > 0) && (mCnt <= 12);
    EcPrepScorePadsAndIdx<N>(l, true, true);
    if (fastM12) {
        EcPrepFastM12NegBufs<N, kBSize>(l.idx0, b.subSc, b.scratch + 2 * kBSize, m.maskS,
                                        reinterpret_cast<__ubuf__ float*>(b.uniqOrd),
                                        reinterpret_cast<__ubuf__ float*>(b.dupOrd));
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    EcComputeScores<N, LARGE_NODES>(l, k, static_cast<int32_t>(args.numNodes), false);
    if (fastM12) {
        EcFastM12NegInvPath<N, kBSize>(
            l, args.inverse, reinterpret_cast<__ubuf__ float*>(b.uniqOrd),
            reinterpret_cast<__ubuf__ float*>(b.dupOrd), b.scratch, m.maskS, m.maskD, m.maskNew,
            b.subSc, EcUbPtr<uint32_t>(l.auxOff + 9216), EcUbPtr<uint32_t>(l.auxOff + 11264),
            b.dupPos, k, mCnt, lo, hi);
        return;
    }
    EcLocalGenPostSortDispatch<N, LARGE_NODES>(l, m, args, b, bid, lo, hi);
}

#endif

}

#endif
