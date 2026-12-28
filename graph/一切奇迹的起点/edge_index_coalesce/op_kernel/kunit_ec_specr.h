/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_EC_SPECR_H
#define KUNIT_EC_SPECR_H

#include "kunit_ec_nomir.h"

namespace ec_coal_dev {

#ifndef __DAV_C220_CUBE__

__aicore__ inline void EcCopyOrdPairs256(
    __ubuf__ float* aa, __gm__ const float* attr, const __ubuf__ uint64_t* ord64,
    int32_t pStart, int32_t pEnd, int32_t baseP)
{
    for (int32_t p = pStart; p < pEnd; ++p) {
        uint64_t q0 = ord64[p];
        int32_t o = (p - baseP) * 2;
        copy_gm_to_ubuf(aa + (o + 0) * 256,
                        const_cast<__gm__ float*>(attr + static_cast<int32_t>(q0 & 0xFFFFFFFFULL) * 256),
                        0, 1, 32, 0, 0);
        copy_gm_to_ubuf(aa + (o + 1) * 256,
                        const_cast<__gm__ float*>(attr + static_cast<int32_t>(q0 >> 32) * 256),
                        0, 1, 32, 0, 0);
    }
}

__aicore__ inline int32_t EcSpecG31MergeLoop(
    __ubuf__ float* aa, __ubuf__ float* oo, uint64_t m, uint64_t dups,
    int32_t r0, int32_t rLo, int32_t len, int32_t outOffG)
{
    int32_t cur = 0;
    int32_t lg = outOffG;
    float zeroVal = 0.0f;
    while (cur < len) {
        int32_t nd = (dups != 0ULL) ? __builtin_ctzll(dups) : len;
        if (nd <= cur) {
            break;
        }
        int32_t head = (nd < len) ? (nd - 1) : nd;
        int32_t rlen = head - cur;
        if (rlen > 0) {
            vadds(oo + lg * 256, aa + (rLo - r0 + cur) * 256, zeroVal,
                  static_cast<uint8_t>((rlen * 256) >> 6), 1, 1, 8, 8);
            lg += rlen;
            cur = head;
        }
        if (nd < len) {
            int32_t q = nd + 1;
            while (q < len && ((m >> q) & 1ULL) == 0ULL) { ++q; }
            vadd(oo + lg * 256, aa + (rLo - r0 + cur) * 256, aa + (rLo - r0 + nd) * 256, 4, 1, 1, 1, 8, 8, 8);
            for (int32_t kk = nd + 1; kk < q; ++kk) {
                pipe_barrier(PIPE_V);
                vadd(oo + lg * 256, oo + lg * 256, aa + (rLo - r0 + kk) * 256, 4, 1, 1, 1, 8, 8, 8);
            }
            ++lg;
            cur = q;
            dups &= (q < 64) ? (~0ULL << q) : 0ULL;
        }
    }
    return lg - outOffG;
}

template <int32_t EV_M2, int32_t EV_M3>
__aicore__ inline int32_t EcSpecG31EmitSlice(
    __gm__ float* outAttr, __ubuf__ float* aa, __ubuf__ float* oo,
    __ubuf__ const uint64_t* mf64, int32_t r0, int32_t rLo, int32_t rHi, int32_t gStart, int32_t outOffG)
{
    int32_t len = rHi - rLo;
    if (len <= 0) {
        wait_flag(PIPE_MTE2, PIPE_V, EV_M2);
        return 0;
    }
    uint64_t m = EcExtractU64Bits(mf64, rLo);
    uint64_t valid = (len == 64) ? ~0ULL : ((1ULL << len) - 1ULL);
    uint64_t dups = (~m) & valid;
    wait_flag(PIPE_MTE2, PIPE_V, EV_M2);
    if (dups == 0ULL) {
        set_flag(PIPE_V, PIPE_MTE3, EV_M3);
        wait_flag(PIPE_V, PIPE_MTE3, EV_M3);
        copy_ubuf_to_gm(outAttr + (gStart + outOffG) * 256, aa + (rLo - r0) * 256,
                        0, 1, static_cast<uint16_t>((len * 256) >> 3), 0, 0);
        return len;
    }
    int32_t outN = EcSpecG31MergeLoop(aa, oo, m, dups, r0, rLo, len, outOffG);
    set_flag(PIPE_V, PIPE_MTE3, EV_M3);
    wait_flag(PIPE_V, PIPE_MTE3, EV_M3);
    copy_ubuf_to_gm(outAttr + (gStart + outOffG) * 256, oo + outOffG * 256,
                    0, 1, static_cast<uint16_t>((outN * 256) >> 3), 0, 0);
    return outN;
}

template <int32_t N>
__aicore__ inline void EcSpecRD256FlushKeys(const EcBaseLayout& l, const EcKernelArgs& args, int32_t kp)
{
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(args.outSrc, reinterpret_cast<__ubuf__ int32_t*>(l.bufB),
                              0, 1, static_cast<uint32_t>(kp * 4), 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(args.outDst, reinterpret_cast<__ubuf__ int32_t*>(l.bufB + N),
                              0, 1, static_cast<uint32_t>(kp * 4), 0, 0, 0, 0);
}

template <int32_t N>
__aicore__ inline void EcSpecRD256PrefetchAndMask(
    const EcBaseLayout& l, const EcMaskRegs& m, const EcKernelArgs& args, __ubuf__ float* props,
    __ubuf__ float* aa, int32_t aid, int32_t r0, int32_t rMid, int32_t r1)
{
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t kp = static_cast<int32_t>(args.numUnique);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    const __ubuf__ uint64_t* ord64 = reinterpret_cast<const __ubuf__ uint64_t*>(l.ord);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    int32_t baseP = r0 >> 1;
    EcCopyOrdPairs256(aa, args.attr, ord64, baseP, rMid >> 1, baseP);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    EcExtractVal<N>(l.scores, props);
    pipe_barrier(PIPE_V);
    EcBuildMaskFirst<N, false>(l, m.maskFirst, m.maskS, m.maskD, m.maskNew, k);
    set_flag(PIPE_V, PIPE_S, EVENT_ID4);
    if (aid == 0) {
        __ubuf__ uint32_t* uord = reinterpret_cast<__ubuf__ uint32_t*>(l.bufA);
        EcCompactU32(uord, l.ord, reinterpret_cast<__ubuf__ uint32_t*>(m.maskFirst), k);
        pipe_barrier(PIPE_V);
        EcMaskCount(kp);
        vmuls(reinterpret_cast<__ubuf__ int32_t*>(uord), reinterpret_cast<__ubuf__ int32_t*>(uord), 4, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(l.bufB), uord,
                static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.s)), 8, 1);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(l.bufB + N), uord,
                static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.t)), 8, 1);
        EcMaskNormAll();
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    }
    EcCopyOrdPairs256(aa, args.attr, ord64, rMid >> 1, r1 >> 1, baseP);
    if ((r1 & 1) != 0) {
        copy_gm_to_ubuf(aa + (r1 - 1 - r0) * 256,
                        const_cast<__gm__ float*>(args.attr + static_cast<int32_t>(l.ord[r1 - 1]) * 256),
                        0, 1, 32, 0, 0);
    }
}

template <int32_t N>
__aicore__ inline void EcSpecRD256EmitFast64(
    const EcBaseLayout& l, const EcKernelArgs& args, __ubuf__ const uint64_t* mf64,
    __ubuf__ float* aa, __ubuf__ float* oo, uint64_t sliceM,
    int32_t aid, int32_t r0, int32_t rMid, int32_t r1, int32_t aR0, int32_t extra)
{
    int32_t kp = static_cast<int32_t>(args.numUnique);
    for (int32_t kk = 0; kk < extra; ++kk) {
        copy_gm_to_ubuf(aa + (r1 - r0 + kk) * 256,
                        const_cast<__gm__ float*>(args.attr + static_cast<int32_t>(l.ord[r1 + kk]) * 256),
                        0, 1, 32, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    int32_t gStart = EcPopcountPrefix(mf64, aR0);
    int32_t splitR = aR0;
    if (rMid > aR0) {
        int32_t rel = rMid - r0;
        if (((sliceM >> rel) & 1ULL) != 0ULL) {
            splitR = rMid;
        } else {
            uint64_t loM = sliceM & ((1ULL << rel) - 1ULL);
            splitR = (loM != 0ULL) ? (r0 + 63 - __builtin_clzll(loM)) : aR0;
        }
    }
    int32_t outN0 = EcSpecG31EmitSlice<EVENT_ID2, EVENT_ID2>(
        args.outAttr, aa, oo, mf64, r0, aR0, splitR, gStart, 0);
    EcSpecG31EmitSlice<EVENT_ID3, EVENT_ID3>(
        args.outAttr, aa, oo, mf64, r0, splitR, r1 + extra, gStart, outN0);
    if (aid == 0) { EcSpecRD256FlushKeys<N>(l, args, kp); }
}

template <int32_t N>
__aicore__ inline void EcSpecRGeneralD256Fast(
    const EcBaseLayout& l, const EcMaskRegs& m, const EcKernelArgs& args, __ubuf__ float* props,
    __ubuf__ float* aa, __ubuf__ float* oo, int32_t aid, int32_t r0, int32_t r1, int32_t maxRows)
{
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t kp = static_cast<int32_t>(args.numUnique);
    int32_t nr = r1 - r0;
    int32_t rMid = r0 + ((nr >> 1) & ~1);
    EcSpecRD256PrefetchAndMask<N>(l, m, args, props, aa, aid, r0, rMid, r1);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
    __ubuf__ const uint64_t* mf64 = reinterpret_cast<__ubuf__ const uint64_t*>(m.maskFirst);
    uint64_t sliceM = EcExtractU64Bits(mf64, r0);
    int32_t leadSkip = (sliceM != 0ULL) ? __builtin_ctzll(sliceM) : nr;
    int32_t aR0 = (r0 + leadSkip < r1) ? (r0 + leadSkip) : r1;
    int32_t extra = 0;
    if (r1 < k) {
        uint64_t tailM = EcExtractU64Bits(mf64, r1);
        extra = (tailM != 0ULL) ? __builtin_ctzll(tailM) : (k - r1);
        if (r1 + extra > k) { extra = k - r1; }
    }
    if (nr + extra <= 64) {
        EcSpecRD256EmitFast64<N>(l, args, mf64, aa, oo, sliceM, aid, r0, rMid, r1, aR0, extra);
        return;
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    if (aid == 0) { EcSpecRD256FlushKeys<N>(l, args, kp); }
    __ubuf__ int32_t* stP = EcUbPtr<int32_t>(l.auxOff + 2048);
    EcCompactU32(reinterpret_cast<__ubuf__ uint32_t*>(stP), l.idx0,
                 reinterpret_cast<__ubuf__ uint32_t*>(m.maskFirst), k);
    set_flag(PIPE_V, PIPE_S, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
    int32_t g0F = EcPopcountPrefix(mf64, aR0);
    int32_t g1F = EcPopcountPrefix(mf64, r1 + extra);
    if (g1F > g0F) {
        EcMultiBatchAttrFallback(args.attr, args.outAttr, l.ord, stP, aa, oo, k, kp, 256, g0F, g1F, maxRows);
    }
}

template <int32_t N, int32_t INV_B, bool LARGE_NODES>
__aicore__ inline void EcSpecRInvCore(
    const EcBaseLayout& l, const EcMaskRegs& m, const EcKernelArgs& args,
    __ubuf__ float* props, __ubuf__ float* pbuf, __ubuf__ float* onesF, int32_t bid)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    int32_t k = static_cast<int32_t>(args.numEdges);
    if constexpr (!LARGE_NODES) {
        EcExtractVal<N>(l.scores, props);
    }
    pipe_barrier(PIPE_V);
    EcBuildMaskFirst<N, LARGE_NODES>(l, m.maskFirst, m.maskS, m.maskD, m.maskNew, k);
    set_cmpmask(pbuf);
    pipe_barrier(PIPE_V);
    vsel(pbuf + N, onesF, m.maskFirst, kRep, 1, 1, 1, 8, 8, 8, 1);
    pipe_barrier(PIPE_V);
    float zeroVal = 0.0f;
    EcMaskCount(1);
    vector_dup(pbuf + N, zeroVal, 1, 1, 1, 8, 0);
    EcMaskNormAll();
    pipe_barrier(PIPE_V);
    __ubuf__ uint32_t* grpU32 = reinterpret_cast<__ubuf__ uint32_t*>(l.bufB + N);
    EcHillisSteeleSteps<N>(grpU32, pbuf, pbuf + 2 * N, l.idx4);
    int32_t lo = bid * INV_B;
    if (lo < k) {
        int32_t hi = (lo + INV_B < k) ? (lo + INV_B) : k;
        EcBucketInvEmit<N, INV_B>(
            args.inverse, l.ord, grpU32, l.scores, m.maskS, m.maskD, m.maskNew,
            EcUbPtr<float>(l.auxOff + 2048), EcUbPtr<uint32_t>(l.auxOff + 2048 + INV_B * 4),
            EcUbPtr<float>(l.auxOff + 2048 + 2 * INV_B * 4), pbuf, pbuf + 2 * INV_B,
            EcUbPtr<uint32_t>(l.auxOff + 2048 + 3 * INV_B * 4), k, lo, hi);
    }
}

template <int32_t N, int32_t FIXED_D, bool LARGE_NODES>
__aicore__ inline void EcSpecRAttrCore(
    const EcBaseLayout& l, const EcMaskRegs& m, const EcKernelArgs& args,
    __ubuf__ float* props, int32_t aid, int32_t ablk, int32_t d)
{
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t kp = static_cast<int32_t>(args.numUnique);
    __ubuf__ float* aa = EcUbPtr<float>(49152ULL);
    __ubuf__ float* oo = EcUbPtr<float>(49152ULL + 65536ULL);
    int32_t maxRows = EcSafeDivI32(65536, d * 4);
    int32_t r0 = (aid == 0) ? 0 : (EcSafeDivI32(k * aid, ablk) & ~1);
    int32_t r1 = (aid + 1 == ablk) ? k : (EcSafeDivI32(k * (aid + 1), ablk) & ~1);
    if constexpr (!LARGE_NODES && FIXED_D == 256) {
        if (r1 - r0 > 0 && r1 - r0 <= 56) {
            EcSpecRGeneralD256Fast<N>(l, m, args, props, aa, oo, aid, r0, r1, maxRows);
            return;
        }
    }
    if constexpr (!LARGE_NODES) {
        EcExtractVal<N>(l.scores, props);
    }
    pipe_barrier(PIPE_V);
    EcBuildMaskFirst<N, LARGE_NODES>(l, m.maskFirst, m.maskS, m.maskD, m.maskNew, k);
    if (aid == 0) {
        EcEmitOutSrcDstHelper<N>(args.outSrc, args.outDst, l,
                                 reinterpret_cast<__ubuf__ uint32_t*>(m.maskFirst), k, kp, LARGE_NODES, false);
    }
    __ubuf__ int32_t* stP = EcUbPtr<int32_t>(l.auxOff + 2048);
    EcCompactU32(reinterpret_cast<__ubuf__ uint32_t*>(stP), l.idx0,
                 reinterpret_cast<__ubuf__ uint32_t*>(m.maskFirst), k);
    set_flag(PIPE_V, PIPE_S, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
    int32_t g0 = EcSafeDivI32(kp * aid, ablk);
    int32_t g1 = (aid + 1 == ablk) ? kp : EcSafeDivI32(kp * (aid + 1), ablk);
    if (g1 > g0) {
        EcMultiBatchAttrFallback(args.attr, args.outAttr, l.ord, stP, aa, oo, k, kp, d, g0, g1, maxRows);
    }
}

template <int32_t N, int32_t INV_CORES, int32_t FIXED_D, bool LARGE_NODES>
__aicore__ inline void EcSpecRGeneralExec(const EcKernelArgs& args)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    static constexpr int32_t kInvB = N / INV_CORES;
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t d = (FIXED_D > 0) ? FIXED_D : static_cast<int32_t>(args.attrDim);
    int32_t bid = static_cast<int32_t>(get_block_idx());
    EcMaskNormAll();
    EcBaseLayout l = EcMakeBaseLayout<N>();
    EcMaskRegs m = EcMakeMaskRegs(l.auxOff);
    __ubuf__ float* pbuf = EcUbPtr<float>(l.auxOff + 10240);
    __ubuf__ float* onesF = EcUbPtr<float>(l.auxOff + 10240 + static_cast<uint64_t>(4 * N) * 4u);
    EcLoadSrcDstPair<N>(l, args.src, args.dst, k, (bid & 1) != 0);
    if (bid < INV_CORES) {
        float zeroVal = 0.0f;
        float oneVal = 1.0f;
        vector_dup(pbuf, zeroVal, kRep, 1, 1, 8, 0);
        vector_dup(pbuf + 2 * N, zeroVal, kRep, 1, 1, 8, 0);
        vector_dup(onesF, oneVal, kRep, 1, 1, 8, 0);
    }
    EcPrepScorePadsAndIdx<N>(l, true, true);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    EcComputeScores<N, LARGE_NODES>(l, k, static_cast<int32_t>(args.numNodes), false);
    __ubuf__ float* props = EcSort<N>(l.bufA, l.bufB, l.scores, l.idx0);
    EcExtractIdx<N>(l.ord, props);
    if (bid < INV_CORES) {
        EcSpecRInvCore<N, kInvB, LARGE_NODES>(l, m, args, props, pbuf, onesF, bid);
        return;
    }
    EcSpecRAttrCore<N, FIXED_D, LARGE_NODES>(l, m, args, props, bid - INV_CORES, args.blocks - INV_CORES, d);
}

#endif

}

#endif
