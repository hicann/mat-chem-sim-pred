/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_EC_NOMIR_H
#define KUNIT_EC_NOMIR_H

#include "kunit_ec_chunked20.h"

namespace ec_coal_dev {

#ifndef __DAV_C220_CUBE__

__aicore__ inline uint64_t EcExtractU64Bits(__ubuf__ const uint64_t* mf64, int32_t pos)
{
    int32_t w = pos >> 6;
    int32_t b = pos & 63;
    uint64_t lo = mf64[w];
    if (b == 0) {
        return lo;
    }
    uint64_t hi = (w < 7) ? mf64[w + 1] : 0ULL;
    return (lo >> b) | (hi << (64 - b));
}

__aicore__ inline int32_t EcPopcountPrefix(__ubuf__ const uint64_t* mf64, int32_t limit)
{
    int32_t w = limit >> 6;
    int32_t b = limit & 63;
    int32_t sum = 0;
    for (int32_t wi = 0; wi < w; ++wi) {
        sum += __builtin_popcountll(mf64[wi]);
    }
    if (b > 0) {
        sum += __builtin_popcountll(mf64[w] & ((1ULL << b) - 1ULL));
    }
    return sum;
}

template <int32_t N>
__aicore__ inline void EcGatherPairUniqSrcDst(
    const EcBaseLayout& l, __ubuf__ uint32_t* ord, int32_t kp, uint8_t rep, int32_t bufOff)
{
    __ubuf__ uint32_t* uord = reinterpret_cast<__ubuf__ uint32_t*>(l.bufA);
    vreducev2(uord, ord, ord, rep, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    EcMaskCount(kp);
    vmuls(reinterpret_cast<__ubuf__ int32_t*>(uord), reinterpret_cast<__ubuf__ int32_t*>(uord), 4, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(l.bufB), uord,
            static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.s)), 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(l.bufB + bufOff), uord,
            static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.t)), 8, 1);
    EcMaskNormAll();
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
}

__aicore__ inline void EcCommitPairAddRanges(
    const EcKernelArgs& args, __ubuf__ float* aa, __ubuf__ float* oo,
    __ubuf__ float* bufB, int32_t dstOff, int32_t gBase, int32_t lg0, int32_t c0,
    int32_t ng, int32_t d, int32_t kpOut, bool emitKeys)
{
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    if (c0 > 0) {
        EcVaddN(aa, aa, oo, c0 * d);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(args.outAttr + (gBase + lg0) * d, aa, 0, 1, static_cast<uint16_t>((c0 * d) >> 3), 0, 0);
    }
    if (ng > c0) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        EcVaddN(aa + c0 * d, aa + c0 * d, oo + c0 * d, (ng - c0) * d);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        copy_ubuf_to_gm(args.outAttr + (gBase + lg0 + c0) * d, aa + c0 * d, 0, 1,
                        static_cast<uint16_t>(((ng - c0) * d) >> 3), 0, 0);
    }
    if (emitKeys) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(args.outSrc + gBase, reinterpret_cast<__ubuf__ int32_t*>(bufB),
                                  0, 1, static_cast<uint32_t>(kpOut * 4), 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b32(args.outDst + gBase, reinterpret_cast<__ubuf__ int32_t*>(bufB + dstOff),
                                  0, 1, static_cast<uint32_t>(kpOut * 4), 0, 0, 0, 0);
    }
}

template <int32_t N, int32_t INV_CORES, bool LARGE_NODES>
__aicore__ inline void EcNomirV2InvCore(
    const EcBaseLayout& l, const EcMaskRegs& m, const EcKernelArgs& args, int32_t bid)
{
    static constexpr int32_t kInvB = N / INV_CORES;
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    static constexpr uint8_t kBrep = static_cast<uint8_t>((kInvB + 63) >> 6);
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t lo = bid * kInvB;
    if (lo >= k) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        return;
    }
    int32_t hi = (lo + kInvB < k) ? (lo + kInvB) : k;
    __ubuf__ float* negIdxF = EcUbPtr<float>(l.auxOff + 2048);
    __ubuf__ uint32_t* grpPre = EcUbPtr<uint32_t>(l.auxOff + 4096);
    __ubuf__ float* subSc = EcUbPtr<float>(l.auxOff + 6144);
    if constexpr (!LARGE_NODES) {
        float negBig = -3.4e38f;
        float negOne = -1.0f;
        vector_dup(subSc, negBig, kBrep, 1, 1, 8, 0);
        vshr(grpPre, l.idx0, 1u, kRep, 1, 1, 8, 8, false);
        vconv_s322f32(negIdxF, reinterpret_cast<__ubuf__ int32_t*>(l.idx0), kRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(negIdxF, negIdxF, negOne, kRep, 1, 1, 8, 8);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    EcComputeScores<N, LARGE_NODES>(l, k, static_cast<int32_t>(args.numNodes), false);
    EcAllPairsSpecInvCore<N, kInvB, LARGE_NODES>(
        l, m, args, negIdxF, grpPre, EcUbPtr<float>(l.auxOff + 9216), EcUbPtr<uint32_t>(l.auxOff + 7168),
        subSc, EcUbPtr<uint32_t>(l.auxOff + 8192), EcUbPtr<float>(l.auxOff + 10240), lo, hi, true);
}

__aicore__ inline void EcComputeNomirSlice(
    int32_t kp, int32_t aid, int32_t ablk, int32_t& lg0, int32_t& lg1)
{
    lg0 = EcSafeDivI32(kp * aid, ablk);
    lg1 = (aid + 1 == ablk) ? kp : EcSafeDivI32(kp * (aid + 1), ablk);
    if (ablk < 4 || kp < ablk * 6) {
        return;
    }
    int32_t p0Cnt = EcSafeDivI32(kp, ablk) - 3;
    if (aid == 0) {
        lg0 = 0;
        lg1 = p0Cnt;
        return;
    }
    int32_t remP = kp - p0Cnt;
    int32_t sid = aid - 1;
    int32_t sb = ablk - 1;
    lg0 = p0Cnt + EcSafeDivI32(remP * sid, sb);
    lg1 = (sid + 1 == sb) ? kp : (p0Cnt + EcSafeDivI32(remP * (sid + 1), sb));
}

template <int32_t N>
__aicore__ inline bool EcNomirTrySpecPairs(
    const EcBaseLayout& l, const EcMaskRegs& m, const EcKernelArgs& args, __ubuf__ float* props,
    __ubuf__ float* aa, __ubuf__ float* oo, int32_t aid, int32_t lg0, int32_t ng, int32_t d, uint16_t dBlk)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t kp = static_cast<int32_t>(args.numUnique);
    int32_t c0 = ng >> 1;
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    const __ubuf__ uint64_t* ord64 = reinterpret_cast<const __ubuf__ uint64_t*>(l.ord);
    EcCopyPairRange(aa, oo, args.attr, ord64, lg0, 0, c0, d, dBlk);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    EcExtractVal<N>(l.scores, props);
    pipe_barrier(PIPE_V);
    EcBuildMaskFirst<N, false>(l, m.maskFirst, m.maskS, m.maskD, m.maskNew, k);
    EcCheckAllPairsVecPrep<N>(m.maskFirst, m.maskS, m.maskS + 256, k);
    if (aid == 0) {
        EcGatherPairUniqSrcDst<N>(l, l.ord, kp, kRep, N);
    }
    EcCopyPairRange(aa, oo, args.attr, ord64, lg0, c0, ng, d, dBlk);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    if (EcCheckAllPairsScalarRead<N>(m.maskFirst, m.maskS + 256, k, kp)) {
        EcCommitPairAddRanges(args, aa, oo, l.bufB, N, 0, lg0, c0, ng, d, kp, aid == 0);
        return true;
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    if (aid == 0) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    }
    return false;
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcNomirFallbackAttr(
    const EcBaseLayout& l, const EcMaskRegs& m, const EcKernelArgs& args,
    __ubuf__ float* aa, __ubuf__ float* oo, int32_t aid, int32_t lg0, int32_t lg1, int32_t d, int32_t maxRows)
{
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t kp = static_cast<int32_t>(args.numUnique);
    if constexpr (LARGE_NODES) {
        EcBuildMaskFirst<N, true>(l, m.maskFirst, m.maskS, m.maskD, m.maskNew, k);
    }
    if (aid == 0) {
        EcEmitOutSrcDstHelper<N>(args.outSrc, args.outDst, l,
                                 reinterpret_cast<__ubuf__ uint32_t*>(m.maskFirst), k, kp, LARGE_NODES, false);
    }
    __ubuf__ int32_t* stP = EcUbPtr<int32_t>(l.auxOff + 2048);
    EcCompactU32(reinterpret_cast<__ubuf__ uint32_t*>(stP), l.idx0,
                 reinterpret_cast<__ubuf__ uint32_t*>(m.maskFirst), k);
    set_flag(PIPE_V, PIPE_S, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
    if (lg1 > lg0) {
        EcMultiBatchAttrFallback(args.attr, args.outAttr, l.ord, stP, aa, oo, k, kp, d, lg0, lg1, maxRows);
    }
}

template <int32_t N, int32_t INV_CORES, int32_t FIXED_D, bool LARGE_NODES>
__aicore__ inline void EcNomirV2Exec(const EcKernelArgs& args)
{
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t kp = static_cast<int32_t>(args.numUnique);
    int32_t d = (FIXED_D > 0) ? FIXED_D : static_cast<int32_t>(args.attrDim);
    uint16_t dBlk = static_cast<uint16_t>(d >> 3);
    int32_t bid = static_cast<int32_t>(get_block_idx());
    EcMaskNormAll();
    EcBaseLayout l = EcMakeBaseLayout<N>();
    EcMaskRegs m = EcMakeMaskRegs(l.auxOff);
    EcLoadSrcDstPair<N>(l, args.src, args.dst, k, (bid & 1) != 0);
    EcPrepScorePadsAndIdx<N>(l, true, true);
    if (bid < INV_CORES) {
        EcNomirV2InvCore<N, INV_CORES, LARGE_NODES>(l, m, args, bid);
        return;
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    EcComputeScores<N, LARGE_NODES>(l, k, static_cast<int32_t>(args.numNodes), false);
    __ubuf__ float* props = EcSort<N>(l.bufA, l.bufB, l.scores, l.idx0);
    EcExtractIdx<N>(l.ord, props);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    int32_t aid = bid - INV_CORES;
    int32_t lg0 = 0;
    int32_t lg1 = 0;
    EcComputeNomirSlice(kp, aid, args.blocks - INV_CORES, lg0, lg1);
    int32_t ng = lg1 - lg0;
    __ubuf__ float* aa = EcUbPtr<float>(49152ULL);
    __ubuf__ float* oo = EcUbPtr<float>(49152ULL + 65536ULL);
    int32_t maxRows = EcSafeDivI32(65536, d * 4);
    bool canSpec = (k == 2 * kp) && (ng > 0) && (ng <= maxRows) && (!LARGE_NODES || args.numNodes <= 2097152);
    if (canSpec) {
        if (EcNomirTrySpecPairs<N>(l, m, args, props, aa, oo, aid, lg0, ng, d, dBlk)) {
            return;
        }
    } else {
        wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        EcExtractVal<N>(l.scores, props);
        pipe_barrier(PIPE_V);
        EcBuildMaskFirst<N, false>(l, m.maskFirst, m.maskS, m.maskD, m.maskNew, k);
    }
    EcNomirFallbackAttr<N, LARGE_NODES>(l, m, args, aa, oo, aid, lg0, lg1, d, maxRows);
}

#endif

}

#endif
