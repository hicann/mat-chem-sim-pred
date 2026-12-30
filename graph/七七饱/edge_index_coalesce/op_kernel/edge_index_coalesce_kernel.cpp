/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>

#include "kernel_operator.h"

namespace eic_impl
{

using namespace AscendC;

constexpr uint32_t kRadixBits = 10U;
constexpr uint32_t kRadixBuckets = 1U << kRadixBits;
constexpr uint32_t kRadixMask = kRadixBuckets - 1U;
constexpr uint32_t kSmallLimit = 4096U;
constexpr uint32_t kStreamChunk = 2048U;

struct KernelTiling
{
    uint32_t numEdges, attrDim, numNodes, outCap;
    uint32_t pathKey, blockDim, reserved0, reserved1;
};

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

__aicore__ inline KernelTiling LoadKernelTiling(const __gm__ KernelTiling* raw)
{
    KernelTiling plan{};
    plan.numEdges = raw->numEdges;
    plan.attrDim = raw->attrDim;
    plan.numNodes = raw->numNodes;
    plan.outCap = raw->outCap;
    plan.pathKey = raw->pathKey;
    plan.blockDim = raw->blockDim;
    plan.reserved0 = raw->reserved0;
    plan.reserved1 = raw->reserved1;
    return plan;
}

#ifdef __DAV_C220_VEC__

__aicore__ inline void LoadI32(__ubuf__ int32_t* dst, __gm__ int32_t* src, uint32_t count)
{
    if (count == 0U)
    {
        return;
    }
    copy_gm_to_ubuf_align_b32(dst, src, 0, 1, count * 4U, 0, 0, 0, 0);
}

__aicore__ inline void StoreI32(__gm__ int32_t* dst, __ubuf__ int32_t* src, uint32_t count)
{
    if (count == 0U)
    {
        return;
    }
    copy_ubuf_to_gm_align_b32(dst, src, 0, 1, count * 4U, 0, 0, 0, 0);
}

__aicore__ inline void LoadF32(__ubuf__ float* dst, __gm__ float* src, uint32_t count)
{
    if (count == 0U)
    {
        return;
    }
    copy_gm_to_ubuf_align_b32(dst, src, 0, 1, count * 4U, 0, 0, 0, 0);
}

__aicore__ inline void StoreF32(__gm__ float* dst, __ubuf__ float* src, uint32_t count)
{
    if (count == 0U)
    {
        return;
    }
    copy_ubuf_to_gm_align_b32(dst, src, 0, 1, count * 4U, 0, 0, 0, 0);
}

__aicore__ inline void SetLaneMask(uint32_t lanes)
{
    set_mask_norm();
    const uint64_t lo = (lanes >= 64U) ? ~0ULL : ((1ULL << lanes) - 1ULL);
    set_vector_mask(0ULL, lo);
}

__aicore__ inline void VecZero(__ubuf__ float* dst, uint32_t count)
{
    float z = 0.0F;
    const uint32_t full = count >> 6;
    const uint32_t tail = count & 63U;
    if (full > 0U)
    {
        SetLaneMask(64U);
        vector_dup(dst, z, static_cast<uint8_t>(full), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (tail > 0U)
    {
        SetLaneMask(tail);
        vector_dup(dst + (full << 6), z, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void VecAddInPlace(__ubuf__ float* dst, __ubuf__ float* rhs, uint32_t count)
{
    const uint32_t full = count >> 6;
    const uint32_t tail = count & 63U;
    if (full > 0U)
    {
        SetLaneMask(64U);
        vadd(dst, dst, rhs, static_cast<uint8_t>(full), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (tail > 0U)
    {
        const uint32_t off = full << 6;
        SetLaneMask(tail);
        vadd(dst + off, dst + off, rhs + off, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void PrefixSumHist(__ubuf__ uint32_t* hist)
{
    uint32_t run = 0U;
    for (uint32_t b = 0U; b < kRadixBuckets; ++b)
    {
        const uint32_t c = hist[b];
        hist[b] = run;
        run += c;
    }
}

__aicore__ inline void RadixPassUb(__ubuf__ int32_t* sIn, __ubuf__ int32_t* dIn, __ubuf__ int32_t* iIn,
                                   __ubuf__ int32_t* sOut, __ubuf__ int32_t* dOut, __ubuf__ int32_t* iOut,
                                   __ubuf__ uint32_t* hist, uint32_t k, bool useSrc, uint32_t shift)
{
    for (uint32_t b = 0U; b < kRadixBuckets; ++b)
    {
        hist[b] = 0U;
    }
    for (uint32_t p = 0U; p < k; ++p)
    {
        const uint32_t key = static_cast<uint32_t>(useSrc ? sIn[p] : dIn[p]);
        hist[(key >> shift) & kRadixMask] += 1U;
    }
    PrefixSumHist(hist);
    for (uint32_t p = 0U; p < k; ++p)
    {
        const uint32_t key = static_cast<uint32_t>(useSrc ? sIn[p] : dIn[p]);
        const uint32_t dstPos = hist[(key >> shift) & kRadixMask]++;
        sOut[dstPos] = sIn[p];
        dOut[dstPos] = dIn[p];
        iOut[dstPos] = iIn[p];
    }
}

__aicore__ inline void ReduceGroupAttr(GM_ADDR attr, GM_ADDR outAttr, __ubuf__ const int32_t* iArr, uint32_t runStart,
                                       uint32_t runEnd, uint32_t g, uint32_t d, __ubuf__ float* accUb,
                                       __ubuf__ float* rowUb)
{
    VecZero(accUb, d);
    __gm__ float* attrGm = reinterpret_cast<__gm__ float*>(attr);
    for (uint32_t p = runStart; p < runEnd; ++p)
    {
        const uint64_t orig = static_cast<uint64_t>(iArr[p]);
        LoadF32(rowUb, attrGm + orig * d, d);
        pipe_barrier(PIPE_ALL);
        VecAddInPlace(accUb, rowUb, d);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreF32(reinterpret_cast<__gm__ float*>(outAttr) + static_cast<uint64_t>(g) * d, accUb, d);
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void EmitSmallSorted(GM_ADDR attr, GM_ADDR outSrc, GM_ADDR outDst, GM_ADDR outAttr, GM_ADDR inverse,
                                       __ubuf__ int32_t* sCur, __ubuf__ int32_t* dCur, __ubuf__ int32_t* iCur,
                                       __ubuf__ int32_t* osUb, __ubuf__ int32_t* odUb, __ubuf__ int32_t* invUb,
                                       __ubuf__ float* accUb, __ubuf__ float* rowUb, const KernelTiling& plan)
{
    uint32_t g = 0U;
    uint32_t pos = 0U;
    while (pos < plan.numEdges)
    {
        const int32_t sv = sCur[pos];
        const int32_t dv = dCur[pos];
        uint32_t end = pos + 1U;
        while (end < plan.numEdges && sCur[end] == sv && dCur[end] == dv)
        {
            ++end;
        }
        if (g < plan.outCap)
        {
            osUb[g] = sv;
            odUb[g] = dv;
            for (uint32_t p = pos; p < end; ++p)
            {
                invUb[static_cast<uint32_t>(iCur[p])] = static_cast<int32_t>(g);
            }
            if (plan.attrDim > 0U)
            {
                ReduceGroupAttr(attr, outAttr, iCur, pos, end, g, plan.attrDim, accUb, rowUb);
            }
        }
        ++g;
        pos = end;
    }
    const uint32_t emitCount = MinU32(g, plan.outCap);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    StoreI32(reinterpret_cast<__gm__ int32_t*>(outSrc), osUb, emitCount);
    StoreI32(reinterpret_cast<__gm__ int32_t*>(outDst), odUb, emitCount);
    StoreI32(reinterpret_cast<__gm__ int32_t*>(inverse), invUb, plan.numEdges);
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void SwapUbPtrs(__ubuf__ int32_t** sCur, __ubuf__ int32_t** dCur, __ubuf__ int32_t** iCur,
                                  __ubuf__ int32_t** sNxt, __ubuf__ int32_t** dNxt, __ubuf__ int32_t** iNxt)
{
    __ubuf__ int32_t* ts = *sCur;
    __ubuf__ int32_t* td = *dCur;
    __ubuf__ int32_t* ti = *iCur;
    *sCur = *sNxt;
    *dCur = *dNxt;
    *iCur = *iNxt;
    *sNxt = ts;
    *dNxt = td;
    *iNxt = ti;
}

__aicore__ inline void SwapGmPtrs(__gm__ int32_t** sCur, __gm__ int32_t** dCur, __gm__ int32_t** iCur,
                                  __gm__ int32_t** sNxt, __gm__ int32_t** dNxt, __gm__ int32_t** iNxt)
{
    __gm__ int32_t* ts = *sCur;
    __gm__ int32_t* td = *dCur;
    __gm__ int32_t* ti = *iCur;
    *sCur = *sNxt;
    *dCur = *dNxt;
    *iCur = *iNxt;
    *sNxt = ts;
    *dNxt = td;
    *iNxt = ti;
}

__aicore__ inline void RunSmallInUb(GM_ADDR src, GM_ADDR dst, GM_ADDR attr, GM_ADDR outSrc, GM_ADDR outDst,
                                    GM_ADDR outAttr, GM_ADDR inverse, const KernelTiling& plan)
{
    __ubuf__ int32_t* sA = reinterpret_cast<__ubuf__ int32_t*>(0U);
    __ubuf__ int32_t* dA = reinterpret_cast<__ubuf__ int32_t*>(16384U);
    __ubuf__ int32_t* iA = reinterpret_cast<__ubuf__ int32_t*>(32768U);
    __ubuf__ int32_t* sB = reinterpret_cast<__ubuf__ int32_t*>(49152U);
    __ubuf__ int32_t* dB = reinterpret_cast<__ubuf__ int32_t*>(65536U);
    __ubuf__ int32_t* iB = reinterpret_cast<__ubuf__ int32_t*>(81920U);
    __ubuf__ uint32_t* hist = reinterpret_cast<__ubuf__ uint32_t*>(98304U);
    __ubuf__ float* accUb = reinterpret_cast<__ubuf__ float*>(102400U);
    __ubuf__ float* rowUb = reinterpret_cast<__ubuf__ float*>(103424U);

    LoadI32(sA, reinterpret_cast<__gm__ int32_t*>(src), plan.numEdges);
    LoadI32(dA, reinterpret_cast<__gm__ int32_t*>(dst), plan.numEdges);
    pipe_barrier(PIPE_ALL);
    for (uint32_t p = 0U; p < plan.numEdges; ++p)
    {
        iA[p] = static_cast<int32_t>(p);
    }

    __ubuf__ int32_t* sCur = sA;
    __ubuf__ int32_t* dCur = dA;
    __ubuf__ int32_t* iCur = iA;
    __ubuf__ int32_t* sNxt = sB;
    __ubuf__ int32_t* dNxt = dB;
    __ubuf__ int32_t* iNxt = iB;
    if (plan.numNodes > 1U)
    {
        const bool hiPass = plan.numNodes > kRadixBuckets;
        RadixPassUb(sCur, dCur, iCur, sNxt, dNxt, iNxt, hist, plan.numEdges, false, 0U);
        SwapUbPtrs(&sCur, &dCur, &iCur, &sNxt, &dNxt, &iNxt);
        if (hiPass)
        {
            RadixPassUb(sCur, dCur, iCur, sNxt, dNxt, iNxt, hist, plan.numEdges, false, kRadixBits);
            SwapUbPtrs(&sCur, &dCur, &iCur, &sNxt, &dNxt, &iNxt);
        }
        RadixPassUb(sCur, dCur, iCur, sNxt, dNxt, iNxt, hist, plan.numEdges, true, 0U);
        SwapUbPtrs(&sCur, &dCur, &iCur, &sNxt, &dNxt, &iNxt);
        if (hiPass)
        {
            RadixPassUb(sCur, dCur, iCur, sNxt, dNxt, iNxt, hist, plan.numEdges, true, kRadixBits);
            SwapUbPtrs(&sCur, &dCur, &iCur, &sNxt, &dNxt, &iNxt);
        }
    }
    EmitSmallSorted(attr, outSrc, outDst, outAttr, inverse, sCur, dCur, iCur, sNxt, dNxt, iNxt, accUb, rowUb, plan);
}

__aicore__ inline void RadixPassGm(__gm__ int32_t* sIn, __gm__ int32_t* dIn, __gm__ int32_t* iIn, __gm__ int32_t* sOut,
                                   __gm__ int32_t* dOut, __gm__ int32_t* iOut, __ubuf__ uint32_t* hist,
                                   __ubuf__ int32_t* sBuf, __ubuf__ int32_t* dBuf, __ubuf__ int32_t* iBuf,
                                   __ubuf__ int32_t* oneUb, uint32_t k, bool useSrc, uint32_t shift)
{
    for (uint32_t b = 0U; b < kRadixBuckets; ++b)
    {
        hist[b] = 0U;
    }
    for (uint32_t p0 = 0U; p0 < k; p0 += kStreamChunk)
    {
        const uint32_t cnt = MinU32(kStreamChunk, k - p0);
        LoadI32(sBuf, (useSrc ? sIn : dIn) + p0, cnt);
        pipe_barrier(PIPE_ALL);
        for (uint32_t j = 0U; j < cnt; ++j)
        {
            hist[(static_cast<uint32_t>(sBuf[j]) >> shift) & kRadixMask] += 1U;
        }
    }
    PrefixSumHist(hist);
    for (uint32_t p0 = 0U; p0 < k; p0 += kStreamChunk)
    {
        const uint32_t cnt = MinU32(kStreamChunk, k - p0);
        LoadI32(sBuf, sIn + p0, cnt);
        LoadI32(dBuf, dIn + p0, cnt);
        LoadI32(iBuf, iIn + p0, cnt);
        pipe_barrier(PIPE_ALL);
        for (uint32_t j = 0U; j < cnt; ++j)
        {
            const uint32_t key = static_cast<uint32_t>(useSrc ? sBuf[j] : dBuf[j]);
            const uint32_t dstPos = hist[(key >> shift) & kRadixMask]++;
            oneUb[0] = sBuf[j];
            oneUb[8] = dBuf[j];
            oneUb[16] = iBuf[j];
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
            StoreI32(sOut + dstPos, oneUb, 1U);
            StoreI32(dOut + dstPos, oneUb + 8, 1U);
            StoreI32(iOut + dstPos, oneUb + 16, 1U);
            pipe_barrier(PIPE_ALL);
        }
    }
}

__aicore__ inline void InitLargeWorkspace(GM_ADDR src, GM_ADDR dst, __gm__ int32_t* sA, __gm__ int32_t* dA,
                                          __gm__ int32_t* iA, __ubuf__ int32_t* sBuf, __ubuf__ int32_t* dBuf,
                                          __ubuf__ int32_t* iBuf, uint32_t k)
{
    for (uint32_t p0 = 0U; p0 < k; p0 += kStreamChunk)
    {
        const uint32_t cnt = MinU32(kStreamChunk, k - p0);
        LoadI32(sBuf, reinterpret_cast<__gm__ int32_t*>(src) + p0, cnt);
        LoadI32(dBuf, reinterpret_cast<__gm__ int32_t*>(dst) + p0, cnt);
        pipe_barrier(PIPE_ALL);
        for (uint32_t j = 0U; j < cnt; ++j)
        {
            iBuf[j] = static_cast<int32_t>(p0 + j);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        StoreI32(sA + p0, sBuf, cnt);
        StoreI32(dA + p0, dBuf, cnt);
        StoreI32(iA + p0, iBuf, cnt);
        pipe_barrier(PIPE_ALL);
    }
}

struct LargeEmitState
{
    uint32_t g;
    int32_t prevS;
    int32_t prevD;
    bool hasOpen;
};

__aicore__ inline void FlushOpenAttr(GM_ADDR outAttr, uint32_t g, uint32_t attrDim, __ubuf__ float* accUb)
{
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreF32(reinterpret_cast<__gm__ float*>(outAttr) + static_cast<uint64_t>(g) * attrDim, accUb, attrDim);
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void HandleLargeEntry(GM_ADDR attr, GM_ADDR outSrc, GM_ADDR outDst, GM_ADDR outAttr, GM_ADDR inverse,
                                        int32_t sv, int32_t dv, int32_t orig, __ubuf__ int32_t* oneUb,
                                        __ubuf__ float* accUb, __ubuf__ float* rowUb, const KernelTiling& plan,
                                        LargeEmitState* st)
{
    if (!st->hasOpen || sv != st->prevS || dv != st->prevD)
    {
        if (st->hasOpen && plan.attrDim > 0U && st->g < plan.outCap)
        {
            FlushOpenAttr(outAttr, st->g, plan.attrDim, accUb);
        }
        st->g = st->hasOpen ? (st->g + 1U) : 0U;
        st->hasOpen = true;
        st->prevS = sv;
        st->prevD = dv;
        if (st->g < plan.outCap)
        {
            oneUb[0] = sv;
            oneUb[8] = dv;
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
            StoreI32(reinterpret_cast<__gm__ int32_t*>(outSrc) + st->g, oneUb, 1U);
            StoreI32(reinterpret_cast<__gm__ int32_t*>(outDst) + st->g, oneUb + 8, 1U);
            pipe_barrier(PIPE_ALL);
            if (plan.attrDim > 0U)
            {
                VecZero(accUb, plan.attrDim);
            }
        }
    }
    if (st->g < plan.outCap)
    {
        oneUb[16] = static_cast<int32_t>(st->g);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
        StoreI32(reinterpret_cast<__gm__ int32_t*>(inverse) + static_cast<uint64_t>(orig), oneUb + 16, 1U);
        pipe_barrier(PIPE_ALL);
        if (plan.attrDim > 0U)
        {
            LoadF32(rowUb, reinterpret_cast<__gm__ float*>(attr) + static_cast<uint64_t>(orig) * plan.attrDim,
                    plan.attrDim);
            pipe_barrier(PIPE_ALL);
            VecAddInPlace(accUb, rowUb, plan.attrDim);
        }
    }
}

__aicore__ inline void EmitLargeSorted(GM_ADDR attr, GM_ADDR outSrc, GM_ADDR outDst, GM_ADDR outAttr, GM_ADDR inverse,
                                       __gm__ int32_t* sCur, __gm__ int32_t* dCur, __gm__ int32_t* iCur,
                                       __ubuf__ int32_t* sBuf, __ubuf__ int32_t* dBuf, __ubuf__ int32_t* iBuf,
                                       __ubuf__ int32_t* oneUb, __ubuf__ float* accUb, __ubuf__ float* rowUb,
                                       const KernelTiling& plan)
{
    LargeEmitState st{0U, -1, -1, false};
    for (uint32_t p0 = 0U; p0 < plan.numEdges; p0 += kStreamChunk)
    {
        const uint32_t cnt = MinU32(kStreamChunk, plan.numEdges - p0);
        LoadI32(sBuf, sCur + p0, cnt);
        LoadI32(dBuf, dCur + p0, cnt);
        LoadI32(iBuf, iCur + p0, cnt);
        pipe_barrier(PIPE_ALL);
        for (uint32_t j = 0U; j < cnt; ++j)
        {
            HandleLargeEntry(attr, outSrc, outDst, outAttr, inverse, sBuf[j], dBuf[j], iBuf[j], oneUb, accUb, rowUb,
                             plan, &st);
        }
    }
    if (st.hasOpen && plan.attrDim > 0U && st.g < plan.outCap)
    {
        FlushOpenAttr(outAttr, st.g, plan.attrDim, accUb);
    }
}

__aicore__ inline void RunLargeGmRadix(GM_ADDR src, GM_ADDR dst, GM_ADDR attr, GM_ADDR outSrc, GM_ADDR outDst,
                                       GM_ADDR outAttr, GM_ADDR inverse, GM_ADDR workspace, const KernelTiling& plan)
{
    __gm__ int32_t* ws = reinterpret_cast<__gm__ int32_t*>(workspace);
    const uint64_t k = static_cast<uint64_t>(plan.numEdges);
    __gm__ int32_t* sCur = ws;
    __gm__ int32_t* dCur = ws + k;
    __gm__ int32_t* iCur = ws + 2ULL * k;
    __gm__ int32_t* sNxt = ws + 3ULL * k;
    __gm__ int32_t* dNxt = ws + 4ULL * k;
    __gm__ int32_t* iNxt = ws + 5ULL * k;
    __ubuf__ int32_t* sBuf = reinterpret_cast<__ubuf__ int32_t*>(0U);
    __ubuf__ int32_t* dBuf = reinterpret_cast<__ubuf__ int32_t*>(8192U);
    __ubuf__ int32_t* iBuf = reinterpret_cast<__ubuf__ int32_t*>(16384U);
    __ubuf__ uint32_t* hist = reinterpret_cast<__ubuf__ uint32_t*>(24576U);
    __ubuf__ int32_t* oneUb = reinterpret_cast<__ubuf__ int32_t*>(28672U);
    __ubuf__ float* accUb = reinterpret_cast<__ubuf__ float*>(29696U);
    __ubuf__ float* rowUb = reinterpret_cast<__ubuf__ float*>(30720U);

    InitLargeWorkspace(src, dst, sCur, dCur, iCur, sBuf, dBuf, iBuf, plan.numEdges);
    if (plan.numNodes > 1U)
    {
        const bool hiPass = plan.numNodes > kRadixBuckets;
        RadixPassGm(sCur, dCur, iCur, sNxt, dNxt, iNxt, hist, sBuf, dBuf, iBuf, oneUb, plan.numEdges, false, 0U);
        SwapGmPtrs(&sCur, &dCur, &iCur, &sNxt, &dNxt, &iNxt);
        if (hiPass)
        {
            RadixPassGm(sCur, dCur, iCur, sNxt, dNxt, iNxt, hist, sBuf, dBuf, iBuf, oneUb, plan.numEdges, false,
                        kRadixBits);
            SwapGmPtrs(&sCur, &dCur, &iCur, &sNxt, &dNxt, &iNxt);
        }
        RadixPassGm(sCur, dCur, iCur, sNxt, dNxt, iNxt, hist, sBuf, dBuf, iBuf, oneUb, plan.numEdges, true, 0U);
        SwapGmPtrs(&sCur, &dCur, &iCur, &sNxt, &dNxt, &iNxt);
        if (hiPass)
        {
            RadixPassGm(sCur, dCur, iCur, sNxt, dNxt, iNxt, hist, sBuf, dBuf, iBuf, oneUb, plan.numEdges, true,
                        kRadixBits);
            SwapGmPtrs(&sCur, &dCur, &iCur, &sNxt, &dNxt, &iNxt);
        }
    }
    EmitLargeSorted(attr, outSrc, outDst, outAttr, inverse, sCur, dCur, iCur, sBuf, dBuf, iBuf, oneUb, accUb, rowUb,
                    plan);
}

#endif

__aicore__ inline void ExecuteEdgeIndexCoalesce(GM_ADDR src, GM_ADDR dst, GM_ADDR attr, GM_ADDR outSrc, GM_ADDR outDst,
                                                GM_ADDR outAttr, GM_ADDR inverse, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    const KernelTiling plan = LoadKernelTiling(reinterpret_cast<const __gm__ KernelTiling*>(tiling));
    if (GetBlockIdx() != 0U || plan.numEdges == 0U)
    {
        return;
    }
    if (plan.numEdges <= kSmallLimit)
    {
        RunSmallInUb(src, dst, attr, outSrc, outDst, outAttr, inverse, plan);
    }
    else
    {
        RunLargeGmRadix(src, dst, attr, outSrc, outDst, outAttr, inverse, workspace, plan);
    }
#else
    (void)src;
    (void)dst;
    (void)attr;
    (void)outSrc;
    (void)outDst;
    (void)outAttr;
    (void)inverse;
    (void)workspace;
    (void)tiling;
#endif
}

}  // namespace eic_impl

#ifndef EDGE_INDEX_COALESCE_OPP
extern "C" __global__ __aicore__ void edge_index_coalesce_kernel(GM_ADDR src, GM_ADDR dst, GM_ADDR attr, GM_ADDR outSrc,
                                                                 GM_ADDR outDst, GM_ADDR outAttr, GM_ADDR inverse,
                                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    eic_impl::ExecuteEdgeIndexCoalesce(src, dst, attr, outSrc, outDst, outAttr, inverse, workspace, tiling);
}

#ifndef __CCE_KT_TEST__
extern "C" void edge_index_coalesce_do(uint32_t blockDim, void* stream, uint8_t* src, uint8_t* dst, uint8_t* attr,
                                       uint8_t* outSrc, uint8_t* outDst, uint8_t* outAttr, uint8_t* inverse,
                                       uint8_t* workspace, uint8_t* tiling)
{
    edge_index_coalesce_kernel<<<blockDim, nullptr, stream>>>(src, dst, attr, outSrc, outDst, outAttr, inverse,
                                                              workspace, tiling);
}
#endif
#endif
