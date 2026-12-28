/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_EC_MIRRORZG_H
#define KUNIT_EC_MIRRORZG_H

#include "kunit_ec_specr.h"

namespace ec_coal_dev {

#ifndef __DAV_C220_CUBE__

__aicore__ inline void EcMirrorCheckPairs4x512(
    const EcBaseLayout& l, __ubuf__ float* qSc,
    __ubuf__ uint8_t* m1, __ubuf__ uint8_t* m2, __ubuf__ uint8_t* maskFirst)
{
    __ubuf__ uint32_t* qsc32 = reinterpret_cast<__ubuf__ uint32_t*>(qSc);
    __ubuf__ float* evSc = l.bufA;
    __ubuf__ float* odSc = l.bufA + 1024;
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(evSc), qsc32, qsc32, 32, 1, 1, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(odSc), qsc32, qsc32, 32, 1, 2, 8, 0);
    vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(l.bufB),
                   reinterpret_cast<__ubuf__ float*>(l.idx4), 16, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    float zeroVal = 0.0f;
    float bigNeg = -3.0e38f;
    vcmpv_ne(maskFirst, evSc, odSc, 16, 1, 1, 1, 8, 8, 8);
    vadds(l.scoresPad + 8, evSc, zeroVal, 16, 1, 1, 8, 8);
    vcmpvs_gt(m1, evSc, bigNeg, 16, 1, 1, 8, 8);
    vmuls(reinterpret_cast<__ubuf__ int32_t*>(l.bufB),
          reinterpret_cast<__ubuf__ int32_t*>(l.bufB), -4, 16, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    uint32_t evpAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.scoresPad)) + 28u;
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(odSc),
            reinterpret_cast<__ubuf__ uint32_t*>(l.bufB), evpAddr, 8, 16);
    pipe_barrier(PIPE_V);
    vcmpv_eq(m2, evSc, odSc, 16, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(m2), reinterpret_cast<__ubuf__ uint16_t*>(m2),
         reinterpret_cast<__ubuf__ uint16_t*>(m1), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vor(reinterpret_cast<__ubuf__ uint16_t*>(maskFirst), reinterpret_cast<__ubuf__ uint16_t*>(maskFirst),
        reinterpret_cast<__ubuf__ uint16_t*>(m2), 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
}

__aicore__ inline void EcMirrorPackQuartileIdx(
    const EcBaseLayout& l, __ubuf__ uint8_t* m0, __ubuf__ uint8_t* m1, __ubuf__ uint8_t* m2, __ubuf__ uint8_t* m3,
    __ubuf__ float* qSc, __ubuf__ float* qNegIdx, __ubuf__ uint32_t* grpU32,
    int32_t k, int32_t c0, int32_t c1, int32_t c2)
{
    static constexpr uint8_t kQrep = 8;
    EcCompactU32(reinterpret_cast<__ubuf__ uint32_t*>(qSc + 1536),
                 reinterpret_cast<__ubuf__ uint32_t*>(l.scores), reinterpret_cast<__ubuf__ uint32_t*>(m3), k);
    EcCompactU32(reinterpret_cast<__ubuf__ uint32_t*>(qNegIdx + 0),
                 l.idx4, reinterpret_cast<__ubuf__ uint32_t*>(m0), k);
    EcCompactU32(reinterpret_cast<__ubuf__ uint32_t*>(qNegIdx + 512),
                 l.idx4, reinterpret_cast<__ubuf__ uint32_t*>(m1), k);
    EcCompactU32(reinterpret_cast<__ubuf__ uint32_t*>(qNegIdx + 1024),
                 l.idx4, reinterpret_cast<__ubuf__ uint32_t*>(m2), k);
    EcCompactU32(reinterpret_cast<__ubuf__ uint32_t*>(qNegIdx + 1536),
                 l.idx4, reinterpret_cast<__ubuf__ uint32_t*>(m3), k);
    pipe_barrier(PIPE_V);
    vadds(reinterpret_cast<__ubuf__ int32_t*>(grpU32 + 512),
          reinterpret_cast<__ubuf__ int32_t*>(grpU32), c0 >> 1, kQrep, 1, 1, 8, 8);
    vadds(reinterpret_cast<__ubuf__ int32_t*>(grpU32 + 1024),
          reinterpret_cast<__ubuf__ int32_t*>(grpU32), (c0 + c1) >> 1, kQrep, 1, 1, 8, 8);
    vadds(reinterpret_cast<__ubuf__ int32_t*>(grpU32 + 1536),
          reinterpret_cast<__ubuf__ int32_t*>(grpU32), (c0 + c1 + c2) >> 1, kQrep, 1, 1, 8, 8);
}

template <int32_t N, int32_t INV_B>
__aicore__ inline bool EcMirrorInvFastPath(
    const EcBaseLayout& l, const EcKernelArgs& args,
    __ubuf__ uint8_t* m0, __ubuf__ uint8_t* m1, __ubuf__ uint8_t* m2, __ubuf__ uint8_t* m3,
    __ubuf__ uint8_t* maskFirst, __ubuf__ float* qSc, __ubuf__ float* qNegIdx,
    __ubuf__ uint32_t* grpU32, __ubuf__ float* subSc, __ubuf__ uint32_t* subGrp,
    __ubuf__ uint32_t* invLoc, int32_t c0, int32_t c1, int32_t c2, int32_t lo, int32_t hi)
{
    int32_t k = static_cast<int32_t>(args.numEdges);
    EcMirrorPackQuartileIdx(l, m0, m1, m2, m3, qSc, qNegIdx, grpU32, k, c0, c1, c2);
    __ubuf__ float* props = EcSort4x512(l.bufA, l.bufB, qSc, reinterpret_cast<__ubuf__ uint32_t*>(qNegIdx));
    __ubuf__ float* negOrdF = reinterpret_cast<__ubuf__ float*>(l.ord);
    EcExtractIdx<N>(l.ord, props);
    EcExtractVal<N>(qSc, props);
    pipe_barrier(PIPE_V);
    EcMirrorCheckPairs4x512(l, qSc, m1, m2, maskFirst);
    __ubuf__ uint32_t* mb32 = EcSelectBucketMaskNeg<N>(negOrdF, m0, m1, m2, k, lo, hi, false);
    EcCompactU32(reinterpret_cast<__ubuf__ uint32_t*>(subSc), l.ord, mb32, N);
    EcCompactU32(subGrp, grpU32, mb32, N);
    pipe_barrier(PIPE_V);
    __ubuf__ float* p2 = EcSort<INV_B>(l.bufA, l.bufB, subSc, subGrp);
    EcExtractIdx<INV_B>(invLoc, p2);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    uint64_t badOr = EcAnyMaskBits(reinterpret_cast<__ubuf__ const uint64_t*>(maskFirst), 1024);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    if (badOr == 0ULL) {
        EcStoreInvSlice(args.inverse, lo, invLoc, hi - lo);
        return true;
    }
    return false;
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcMirrorBuildQuartileMasks(
    const EcBaseLayout& l, int32_t k, int32_t nodes, float q1F, float q2F, float q3F,
    __ubuf__ uint8_t* m0, __ubuf__ uint8_t* m1, __ubuf__ uint8_t* m2, __ubuf__ uint8_t* m3,
    __ubuf__ uint8_t* mTmp, __ubuf__ uint8_t* maskFirst)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    vconv_s322f32(l.sf, l.s, kRep, 1, 1, 8, 8);
    vconv_s322f32(l.tf, l.t, kRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(m0, l.sf, q1F, kRep, 1, 1, 8, 8);
    vcmpvs_lt(m1, l.sf, q2F, kRep, 1, 1, 8, 8);
    vcmpvs_lt(m2, l.sf, q3F, kRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    EcComputeScores<N, LARGE_NODES>(l, k, nodes, false);
    vnot(reinterpret_cast<__ubuf__ uint16_t*>(m3), reinterpret_cast<__ubuf__ uint16_t*>(m2), 1, 1, 1, 8, 8);
    vnot(reinterpret_cast<__ubuf__ uint16_t*>(mTmp), reinterpret_cast<__ubuf__ uint16_t*>(m0), 1, 1, 1, 8, 8);
    vnot(reinterpret_cast<__ubuf__ uint16_t*>(maskFirst), reinterpret_cast<__ubuf__ uint16_t*>(m1), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(m1), reinterpret_cast<__ubuf__ uint16_t*>(mTmp),
         reinterpret_cast<__ubuf__ uint16_t*>(m1), 1, 1, 1, 1, 8, 8, 8);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(m2), reinterpret_cast<__ubuf__ uint16_t*>(maskFirst),
         reinterpret_cast<__ubuf__ uint16_t*>(m2), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <int32_t N, int32_t INV_B, bool LARGE_NODES>
__aicore__ inline void EcMirrorInvFallback(
    const EcBaseLayout& l, const EcKernelArgs& args,
    __ubuf__ uint8_t* m0, __ubuf__ uint8_t* m1, __ubuf__ uint8_t* m2,
    __ubuf__ uint8_t* maskFirst, __ubuf__ uint16_t* bit0,
    __ubuf__ float* qSc, __ubuf__ uint32_t* grpU32, __ubuf__ float* subSc,
    __ubuf__ uint32_t* subGrp, __ubuf__ uint32_t* invLoc, int32_t lo, int32_t hi)
{
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t kp = static_cast<int32_t>(args.numUnique);
    EcPrepScorePadsAndIdx<N>(l, false, true);
    EcComputeScores<N, LARGE_NODES>(l, k, static_cast<int32_t>(args.numNodes), false);
    __ubuf__ float* props = EcSort<N>(l.bufA, l.bufB, l.scores, l.idx0);
    EcExtractIdx<N>(l.ord, props);
    if constexpr (!LARGE_NODES) {
        EcExtractVal<N>(l.scores, props);
    }
    pipe_barrier(PIPE_V);
    EcBuildMaskFirst<N, LARGE_NODES>(l, maskFirst, m0, m1, m2, k);
    if (k - kp > 12) {
        EcBuildMaskNewFromBit0(bit0, maskFirst, m0, m2, true);
    }
    __ubuf__ float* pbuf = EcUbPtr<float>(l.auxOff + 32768);
    EcPrefixSumSmart<N>(grpU32, maskFirst, m2, l.idx0, l.idx4, pbuf, pbuf + 2 * N, l.bufB, m0, k, kp, false);
    EcBucketInvEmit<N, INV_B>(args.inverse, l.ord, grpU32, l.scores, m0, m1, m2,
                              qSc, subGrp, subSc, pbuf, pbuf + 2 * INV_B, invLoc, k, lo, hi);
}

template <int32_t N, int32_t INV_B>
__aicore__ inline void EcMirrorInitInvBufs(
    const EcBaseLayout& l, __ubuf__ float* qSc, __ubuf__ float* qNegIdx,
    __ubuf__ uint32_t* grpU32, __ubuf__ float* subSc)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    static constexpr uint8_t kBrep = static_cast<uint8_t>((INV_B + 63) >> 6);
    float posBig = 3.4e38f;
    float negBig = -3.4e38f;
    float neg9999 = -9999.0f;
    EcMaskCount(8);
    vector_dup(l.scoresPad, posBig, 1, 1, 1, 8, 0);
    EcMaskNormAll();
    vector_dup(qSc, negBig, kRep, 1, 1, 8, 0);
    vector_dup(qNegIdx, neg9999, kRep, 1, 1, 8, 0);
    vector_dup(subSc, negBig, kBrep, 1, 1, 8, 0);
    EcInitNegIdxF<N>(reinterpret_cast<__ubuf__ float*>(l.idx4));
    EcInitHalfIdx<512>(grpU32);
}

template <int32_t N, int32_t INV_CORES, bool LARGE_NODES>
__aicore__ inline void EcMirrorInvCore(
    const EcBaseLayout& l, const EcKernelArgs& args,
    __ubuf__ uint8_t* m0, __ubuf__ uint8_t* m1, __ubuf__ uint8_t* m2, __ubuf__ uint8_t* m3,
    __ubuf__ uint8_t* mTmp, __ubuf__ uint8_t* maskFirst, __ubuf__ uint16_t* bit0,
    int32_t bid, float q1F, float q2F, float q3F)
{
    static constexpr int32_t kNq = 512;
    static constexpr int32_t kInvB = N / INV_CORES;
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t lo = bid * kInvB;
    if (lo >= k) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        return;
    }
    int32_t hi = (lo + kInvB < k) ? (lo + kInvB) : k;
    __ubuf__ float* qSc = EcUbPtr<float>(l.auxOff + 2048);
    __ubuf__ float* qNegIdx = EcUbPtr<float>(l.auxOff + 10240);
    __ubuf__ uint32_t* grpU32 = EcUbPtr<uint32_t>(l.auxOff + 18432);
    __ubuf__ float* subSc = EcUbPtr<float>(l.auxOff + 26624);
    __ubuf__ uint32_t* subGrp = EcUbPtr<uint32_t>(l.auxOff + 28672);
    __ubuf__ uint32_t* invLoc = EcUbPtr<uint32_t>(l.auxOff + 30720);
    EcMirrorInitInvBufs<N, kInvB>(l, qSc, qNegIdx, grpU32, subSc);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    EcMirrorBuildQuartileMasks<N, LARGE_NODES>(l, k, static_cast<int32_t>(args.numNodes),
                                               q1F, q2F, q3F, m0, m1, m2, m3, mTmp, maskFirst);
    auto* sc32 = reinterpret_cast<__ubuf__ uint32_t*>(l.scores);
    int32_t c0 = EcCompactCnt(reinterpret_cast<__ubuf__ uint32_t*>(qSc),
                              sc32, reinterpret_cast<__ubuf__ uint32_t*>(m0), k);
    int32_t c1 = EcCompactCnt(reinterpret_cast<__ubuf__ uint32_t*>(qSc + 512),
                              sc32, reinterpret_cast<__ubuf__ uint32_t*>(m1), k);
    int32_t c2 = EcCompactCnt(reinterpret_cast<__ubuf__ uint32_t*>(qSc + 1024),
                              sc32, reinterpret_cast<__ubuf__ uint32_t*>(m2), k);
    int32_t c3 = k - c0 - c1 - c2;
    bool fitQ = (c0 <= kNq) && (c1 <= kNq) && (c2 <= kNq) && (c3 <= kNq);
    bool evenQ = (((c0 | c1 | c2 | c3) & 1) == 0) && (!LARGE_NODES || args.numNodes <= 2097152);
    if (fitQ && evenQ && EcMirrorInvFastPath<N, kInvB>(l, args, m0, m1, m2, m3, maskFirst, qSc, qNegIdx,
                                                       grpU32, subSc, subGrp, invLoc, c0, c1, c2, lo, hi)) {
        return;
    }
    EcMirrorInvFallback<N, kInvB, LARGE_NODES>(l, args, m0, m1, m2, maskFirst, bit0,
                                               qSc, grpU32, subSc, subGrp, invLoc, lo, hi);
}

__aicore__ inline void EcMirrorComputeSubSlice(int32_t kpQ, int32_t subId, int32_t& lg0, int32_t& lg1)
{
    static constexpr int32_t kAttrPerQ = 3;
    int32_t baseDiv = EcSafeDivI32(kpQ, kAttrPerQ);
    int32_t p0Cnt = (baseDiv > 6) ? (baseDiv - 4) : baseDiv;
    if (subId == 0) {
        lg0 = 0;
        lg1 = p0Cnt;
        return;
    }
    int32_t remP = kpQ - p0Cnt;
    int32_t sid = subId - 1;
    int32_t sb = kAttrPerQ - 1;
    lg0 = p0Cnt + EcSafeDivI32(remP * sid, sb);
    lg1 = (sid + 1 == sb) ? kpQ : (p0Cnt + EcSafeDivI32(remP * (sid + 1), sb));
}

template <int32_t N>
__aicore__ inline bool EcMirrorAttrVerifyAndCommit(
    const EcBaseLayout& l, const EcKernelArgs& args, __ubuf__ float* props,
    __ubuf__ float* subScPad, __ubuf__ float* subSc, __ubuf__ uint32_t* subOrd,
    __ubuf__ uint8_t* maskFirst, __ubuf__ float* aa, __ubuf__ float* oo,
    int32_t cntQ, int32_t gBase, int32_t lg0, int32_t ng, int32_t subId, int32_t d, uint16_t dBlk)
{
    static constexpr int32_t kNq = 512;
    static constexpr uint8_t kQrep = 8;
    int32_t kpQ = cntQ >> 1;
    int32_t c0 = ng >> 1;
    const __ubuf__ uint64_t* ord64 = reinterpret_cast<const __ubuf__ uint64_t*>(subOrd);
    EcCopyPairRange(aa, oo, args.attr, ord64, lg0, 0, c0, d, dBlk);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    EcExtractVal<kNq>(subSc, props);
    pipe_barrier(PIPE_V);
    uint32_t sspAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(subScPad)) + 28u;
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(l.bufA), l.idx4, sspAddr, 8, kQrep);
    pipe_barrier(PIPE_V);
    vcmpv_ne(maskFirst, subSc, l.bufA, kQrep, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    if (subId == 0) {
        EcGatherPairUniqSrcDst<N>(l, subOrd, kpQ, kQrep, kNq);
    }
    EcCopyPairRange(aa, oo, args.attr, ord64, lg0, c0, ng, d, dBlk);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    if (EcCheckAllPairs(maskFirst, cntQ, kpQ)) {
        EcCommitPairAddRanges(args, aa, oo, l.bufB, kNq, gBase, lg0, c0, ng, d, kpQ, subId == 0);
        return true;
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    if (subId == 0) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    }
    return false;
}

template <int32_t N>
__aicore__ inline bool EcMirrorAttrFastPath(
    const EcBaseLayout& l, const EcKernelArgs& args,
    __ubuf__ float* subScPad, __ubuf__ float* subSc, __ubuf__ uint32_t* subIdx, __ubuf__ uint32_t* subOrd,
    __ubuf__ uint8_t* m2, __ubuf__ uint8_t* maskFirst, __ubuf__ float* aa, __ubuf__ float* oo,
    int32_t cntQ, int32_t cntBefore, int32_t subId, int32_t d, uint16_t dBlk, int32_t maxRows)
{
    static constexpr int32_t kNq = 512;
    int32_t k = static_cast<int32_t>(args.numEdges);
    EcCompactU32(subIdx, l.idx0, reinterpret_cast<__ubuf__ uint32_t*>(m2), k);
    pipe_barrier(PIPE_V);
    __ubuf__ float* props = EcSort<kNq>(l.bufA, l.bufB, subSc, subIdx);
    EcExtractIdx<kNq>(subOrd, props);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    int32_t lg0 = 0;
    int32_t lg1 = 0;
    EcMirrorComputeSubSlice(cntQ >> 1, subId, lg0, lg1);
    int32_t ng = lg1 - lg0;
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    if (ng <= 0 || ng > maxRows) {
        return false;
    }
    return EcMirrorAttrVerifyAndCommit<N>(l, args, props, subScPad, subSc, subOrd, maskFirst, aa, oo,
                                          cntQ, cntBefore >> 1, lg0, ng, subId, d, dBlk);
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcMirrorAttrQuartileSelect(
    const EcBaseLayout& l, int32_t k, int32_t nodes, int32_t q, float q1F, float q2F, float q3F,
    __ubuf__ uint8_t* m0, __ubuf__ uint8_t* m1, __ubuf__ uint8_t* m2, __ubuf__ uint8_t* mTmp,
    __ubuf__ float* subSc, int32_t& cntQ, int32_t& cntBefore)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    vconv_s322f32(l.sf, l.s, kRep, 1, 1, 8, 8);
    vconv_s322f32(l.tf, l.t, kRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (q == 0) { vcmpvs_lt(m2, l.sf, q1F, kRep, 1, 1, 8, 8); }
    else if (q == 1) { vcmpvs_lt(m0, l.sf, q1F, kRep, 1, 1, 8, 8); vcmpvs_lt(m1, l.sf, q2F, kRep, 1, 1, 8, 8); }
    else if (q == 2) { vcmpvs_lt(m0, l.sf, q2F, kRep, 1, 1, 8, 8); vcmpvs_lt(m1, l.sf, q3F, kRep, 1, 1, 8, 8); }
    else { vcmpvs_gt(m2, l.sf, q3F, kRep, 1, 1, 8, 8); }
    pipe_barrier(PIPE_V);
    EcComputeScores<N, LARGE_NODES>(l, k, nodes, false);
    if (q == 1 || q == 2) {
        vnot(reinterpret_cast<__ubuf__ uint16_t*>(mTmp), reinterpret_cast<__ubuf__ uint16_t*>(m0), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(m2), reinterpret_cast<__ubuf__ uint16_t*>(mTmp),
             reinterpret_cast<__ubuf__ uint16_t*>(m1), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    cntBefore = 0;
    if (q == 1 || q == 2) {
        cntBefore = EcCompactCnt(reinterpret_cast<__ubuf__ uint32_t*>(l.bufA),
                                 l.idx0, reinterpret_cast<__ubuf__ uint32_t*>(m0), k);
    }
    cntQ = EcCompactCnt(reinterpret_cast<__ubuf__ uint32_t*>(subSc),
                        reinterpret_cast<__ubuf__ uint32_t*>(l.scores),
                        reinterpret_cast<__ubuf__ uint32_t*>(m2), k);
    if (q == 3) { cntBefore = k - cntQ; }
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcMirrorAttrFallback(
    const EcBaseLayout& l, const EcKernelArgs& args,
    __ubuf__ uint8_t* m0, __ubuf__ uint8_t* m1, __ubuf__ uint8_t* m2, __ubuf__ uint8_t* maskFirst,
    __ubuf__ float* aa, __ubuf__ float* oo, int32_t aid, int32_t ablk, int32_t d, int32_t maxRows)
{
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t kp = static_cast<int32_t>(args.numUnique);
    EcPrepScorePadsAndIdx<N>(l, true, true);
    EcComputeScores<N, LARGE_NODES>(l, k, static_cast<int32_t>(args.numNodes), false);
    __ubuf__ float* props = EcSort<N>(l.bufA, l.bufB, l.scores, l.idx0);
    EcExtractIdx<N>(l.ord, props);
    if constexpr (!LARGE_NODES) { EcExtractVal<N>(l.scores, props); }
    pipe_barrier(PIPE_V);
    EcBuildMaskFirst<N, LARGE_NODES>(l, maskFirst, m0, m1, m2, k);
    if (aid == 0) {
        EcEmitOutSrcDstHelper<N>(args.outSrc, args.outDst, l,
                                 reinterpret_cast<__ubuf__ uint32_t*>(maskFirst), k, kp, LARGE_NODES, false);
    }
    __ubuf__ int32_t* stP = EcUbPtr<int32_t>(l.auxOff + 2048);
    EcCompactU32(reinterpret_cast<__ubuf__ uint32_t*>(stP), l.idx0,
                 reinterpret_cast<__ubuf__ uint32_t*>(maskFirst), k);
    set_flag(PIPE_V, PIPE_S, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
    int32_t lg0 = EcSafeDivI32(kp * aid, ablk);
    int32_t lg1 = (aid + 1 == ablk) ? kp : EcSafeDivI32(kp * (aid + 1), ablk);
    if (lg1 > lg0) {
        EcMultiBatchAttrFallback(args.attr, args.outAttr, l.ord, stP, aa, oo, k, kp, d, lg0, lg1, maxRows);
    }
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcMirrorAttrCore(
    const EcBaseLayout& l, const EcKernelArgs& args,
    __ubuf__ uint8_t* m0, __ubuf__ uint8_t* m1, __ubuf__ uint8_t* m2, __ubuf__ uint8_t* mTmp,
    __ubuf__ uint8_t* maskFirst, int32_t aid, int32_t ablk, int32_t d, uint16_t dBlk,
    float q1F, float q2F, float q3F)
{
    static constexpr int32_t kNq = 512;
    static constexpr uint8_t kQrep = 8;
    int32_t q = aid / 3;
    int32_t subId = aid - q * 3;
    if (q >= 4) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        return;
    }
    __ubuf__ float* subScPad = EcUbPtr<float>(l.auxOff + 2048);
    __ubuf__ float* subSc = subScPad + 8;
    __ubuf__ uint32_t* subIdx = EcUbPtr<uint32_t>(l.auxOff + 4608);
    __ubuf__ uint32_t* subOrd = EcUbPtr<uint32_t>(l.auxOff + 6656);
    float posBig = 3.4e38f;
    float negBig = -3.4e38f;
    EcMaskCount(8);
    vector_dup(subScPad, posBig, 1, 1, 1, 8, 0);
    EcMaskNormAll();
    vector_dup(subSc, negBig, kQrep, 1, 1, 8, 0);
    vector_dup(subIdx, 0u, kQrep, 1, 1, 8, 0);
    EcInitIdx0<N>(l.idx0);
    vmuls(reinterpret_cast<__ubuf__ int32_t*>(l.idx4),
          reinterpret_cast<__ubuf__ int32_t*>(l.idx0), 4, kQrep, 1, 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t nodes = static_cast<int32_t>(args.numNodes);
    int32_t cntQ = 0;
    int32_t cntBefore = 0;
    EcMirrorAttrQuartileSelect<N, LARGE_NODES>(l, k, nodes, q, q1F, q2F, q3F, m0, m1, m2, mTmp,
                                               subSc, cntQ, cntBefore);
    __ubuf__ float* aa = EcUbPtr<float>(l.auxOff + 12288);
    __ubuf__ float* oo = EcUbPtr<float>(l.auxOff + 12288 + 32768);
    int32_t maxRows = EcSafeDivI32(32768, d * 4);
    bool tryFast = (cntQ <= kNq) && (((cntQ | cntBefore) & 1) == 0) && (!LARGE_NODES || nodes <= 2097152);
    if (tryFast && EcMirrorAttrFastPath<N>(l, args, subScPad, subSc, subIdx, subOrd, m2, maskFirst,
                                           aa, oo, cntQ, cntBefore, subId, d, dBlk, maxRows)) {
        return;
    }
    EcMirrorAttrFallback<N, LARGE_NODES>(l, args, m0, m1, m2, maskFirst, aa, oo, aid, ablk, d, maxRows);
}

template <int32_t N, int32_t INV_CORES, int32_t FIXED_D, bool LARGE_NODES>
__aicore__ inline void EcMirrorZgExec(const EcKernelArgs& args)
{
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t nodes = static_cast<int32_t>(args.numNodes);
    int32_t d = (FIXED_D > 0) ? FIXED_D : static_cast<int32_t>(args.attrDim);
    uint16_t dBlk = static_cast<uint16_t>(d >> 3);
    int32_t bid = static_cast<int32_t>(get_block_idx());
    EcMaskNormAll();
    EcBaseLayout l = EcMakeBaseLayout<N>();
    __ubuf__ uint8_t* m0 = EcUbPtr<uint8_t>(l.auxOff + 0);
    __ubuf__ uint8_t* m1 = EcUbPtr<uint8_t>(l.auxOff + 256);
    __ubuf__ uint8_t* m2 = EcUbPtr<uint8_t>(l.auxOff + 512);
    __ubuf__ uint8_t* m3 = EcUbPtr<uint8_t>(l.auxOff + 768);
    __ubuf__ uint8_t* mTmp = EcUbPtr<uint8_t>(l.auxOff + 1024);
    __ubuf__ uint8_t* maskFirst = EcUbPtr<uint8_t>(l.auxOff + 1536);
    __ubuf__ uint16_t* bit0 = EcUbPtr<uint16_t>(l.auxOff + 1792);
    EcLoadSrcDstPair<N>(l, args.src, args.dst, k, (bid & 1) != 0);
    float q1F = static_cast<float>(nodes >> 2) - 0.5f;
    float q2F = static_cast<float>(nodes >> 1) - 0.5f;
    float q3F = static_cast<float>((nodes >> 1) + (nodes >> 2)) - 0.5f;
    if (bid < INV_CORES) {
        EcMirrorInvCore<N, INV_CORES, LARGE_NODES>(l, args, m0, m1, m2, m3, mTmp, maskFirst, bit0, bid, q1F, q2F, q3F);
        return;
    }
    EcMirrorAttrCore<N, LARGE_NODES>(l, args, m0, m1, m2, mTmp, maskFirst, bid - INV_CORES,
                                     args.blocks - INV_CORES, d, dBlk, q1F, q2F, q3F);
}

#endif

}

#endif
