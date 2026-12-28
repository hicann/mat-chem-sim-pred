/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_ME_VEC_PRIM_H
#define KUNIT_ME_VEC_PRIM_H

#include "kunit_me_common.h"

namespace me_mp_dev {

#ifdef __DAV_C220_VEC__

struct MePipeSync {
    __aicore__ __attribute__((always_inline)) static void Mte2ToV()
    {
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    __aicore__ __attribute__((always_inline)) static void Mte2ToS()
    {
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    }
    __aicore__ __attribute__((always_inline)) static void VToMte3()
    {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    }
    __aicore__ __attribute__((always_inline)) static void VToMte2()
    {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }
    __aicore__ __attribute__((always_inline)) static void Mte3ToV()
    {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }
    __aicore__ __attribute__((always_inline)) static void Mte3ToM2()
    {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
    __aicore__ __attribute__((always_inline)) static void VToS()
    {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    }
    __aicore__ __attribute__((always_inline)) static void SToV()
    {
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    }
    __aicore__ __attribute__((always_inline)) static void Mte3ToS()
    {
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
};

struct MeDma {
    template <typename T>
    __aicore__ __attribute__((always_inline)) static void Fetch(
        __ubuf__ T* dst, const __gm__ T* src, uint16_t blocks32)
    {
        copy_gm_to_ubuf(dst, const_cast<__gm__ T*>(src), 0, 1, blocks32, 0, 0);
    }
    template <typename T>
    __aicore__ __attribute__((always_inline)) static void Commit(
        __gm__ T* dst, __ubuf__ T* src, uint16_t blocks32)
    {
        copy_ubuf_to_gm(dst, src, 0, 1, blocks32, 0, 0);
    }
    __aicore__ __attribute__((always_inline)) static void MaskAll()
    {
        set_mask_norm();
        set_vector_mask(0, ~0ULL);
    }
    __aicore__ __attribute__((always_inline)) static void MaskLow(int32_t lanes)
    {
        set_mask_norm();
        uint64_t m = (lanes >= 64) ? ~0ULL : ((1ULL << lanes) - 1ULL);
        set_vector_mask(0, m);
    }
};

template <typename IdxOutT, typename LocOutT>
__aicore__ __attribute__((always_inline)) inline void MePushIfInSpan(
    uint32_t d, uint32_t span, int32_t eIdx, IdxOutT* outE, LocOutT* outR, int32_t& cnt, int32_t cap)
{
    if (d < span && cnt < cap) {
        outE[cnt] = static_cast<IdxOutT>(eIdx);
        outR[cnt] = static_cast<LocOutT>(d);
        ++cnt;
    }
}

template <typename IdxOutT, typename LocOutT>
__aicore__ __attribute__((always_inline)) inline int32_t MeFilterIncomingEdges(
    const __ubuf__ int32_t* dstArr, int32_t numEdges, int32_t nLo, int32_t myN,
    IdxOutT* outE, LocOutT* outR, int32_t cap)
{
    int32_t cnt = 0;
    const uint32_t span = static_cast<uint32_t>(myN);
    int32_t e = 0;
    for (; e + 4 <= numEdges; e += 4) {
        uint32_t d0 = static_cast<uint32_t>(dstArr[e + 0] - nLo);
        uint32_t d1 = static_cast<uint32_t>(dstArr[e + 1] - nLo);
        uint32_t d2 = static_cast<uint32_t>(dstArr[e + 2] - nLo);
        uint32_t d3 = static_cast<uint32_t>(dstArr[e + 3] - nLo);
        if (((d0 < span) | (d1 < span) | (d2 < span) | (d3 < span)) != 0) {
            MePushIfInSpan(d0, span, e + 0, outE, outR, cnt, cap);
            MePushIfInSpan(d1, span, e + 1, outE, outR, cnt, cap);
            MePushIfInSpan(d2, span, e + 2, outE, outR, cnt, cap);
            MePushIfInSpan(d3, span, e + 3, outE, outR, cnt, cap);
        }
    }
    for (; e < numEdges; ++e) {
        uint32_t d = static_cast<uint32_t>(dstArr[e] - nLo);
        MePushIfInSpan(d, span, e, outE, outR, cnt, cap);
    }
    return cnt;
}

__aicore__ __attribute__((always_inline)) inline void MeFastActRelu(
    __ubuf__ float* buf, int32_t count)
{
    int32_t full = count >> 6;
    int32_t tail = count & 63;
    float zeroVal = 0.0f;
    if (full > 0) {
        MeDma::MaskAll();
        int32_t off = 0;
        while (full > 0) {
            uint8_t r = (full > 255) ? 255 : static_cast<uint8_t>(full);
            vmaxs(buf + off, buf + off, zeroVal, r, 1, 1, 8, 8);
            off += static_cast<int32_t>(r) * 64;
            full -= static_cast<int32_t>(r);
        }
    }
    if (tail > 0) {
        MeDma::MaskLow(tail);
        vmaxs(buf + (count - tail), buf + (count - tail), zeroVal, 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void MeFastActTanh(
    __ubuf__ float* buf, __ubuf__ float* scr0, __ubuf__ float* scr1, int32_t count)
{
    int32_t rep = (count + 63) >> 6;
    MeDma::MaskAll();
    int32_t off = 0;
    float hiVal = 9.0f;
    float loVal = -9.0f;
    float twoVal = 2.0f;
    float oneVal = 1.0f;
    float negOneVal = -1.0f;
    while (rep > 0) {
        uint8_t r = (rep > 255) ? 255 : static_cast<uint8_t>(rep);
        vmins(scr0 + off, buf + off, hiVal, r, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmaxs(scr0 + off, scr0 + off, loVal, r, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(scr0 + off, scr0 + off, twoVal, r, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vexp(scr0 + off, scr0 + off, r, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(scr1 + off, scr0 + off, oneVal, r, 1, 1, 8, 8);
        vadds(scr0 + off, scr0 + off, negOneVal, r, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(buf + off, scr0 + off, scr1 + off, r, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        off += static_cast<int32_t>(r) * 64;
        rep -= static_cast<int32_t>(r);
    }
}

__aicore__ __attribute__((always_inline)) inline void MeFastActRaw(
    __ubuf__ float* buf, __ubuf__ float* scr0, __ubuf__ float* scr1,
    int32_t count, int32_t actMode)
{
    if (count <= 0) {
        return;
    }
    if (actMode == 0) {
        MeFastActRelu(buf, count);
        return;
    }
    MeFastActTanh(buf, scr0, scr1, count);
}

__aicore__ __attribute__((always_inline)) inline void MeLoadF32Ub(
    __ubuf__ float* dst, const __gm__ float* src, int32_t cnt)
{
    int32_t pad = (cnt + 7) & ~7;
    copy_gm_to_ubuf_align_b32(dst, const_cast<__gm__ float*>(src),
                              0, 1, static_cast<uint32_t>(cnt * 4), 0, static_cast<uint8_t>(pad - cnt), 0, 0);
    MePipeSync::Mte2ToS();
}

__aicore__ __attribute__((always_inline)) inline void MeStoreF32Ub(
    __gm__ float* dst, __ubuf__ float* src, int32_t cnt)
{
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(dst, src, 0, 1, static_cast<uint32_t>(cnt * 4), 0, 0, 0, 0);
    MePipeSync::Mte3ToS();
}

template <typename DstIdxT>
__aicore__ __attribute__((always_inline)) inline void MeAccumDstRows(
    __ubuf__ float* pAgg, __ubuf__ float* pSrcRows, const DstIdxT* dstIdx,
    int32_t count, int32_t aggStride, int32_t srcStride, int32_t vecLanes)
{
    MeDma::MaskLow(vecLanes);
    uint8_t aggBlk = static_cast<uint8_t>(aggStride >> 3);
    uint8_t srcBlk = static_cast<uint8_t>(srcStride >> 3);
    uint32_t seen = 0u;
    for (int32_t i = 0; i < count; ++i) {
        int32_t r = static_cast<int32_t>(dstIdx[i]);
        uint32_t bit = 1u << (r & 31);
        if ((seen & bit) != 0u) {
            pipe_barrier(PIPE_V);
            seen = 0u;
        }
        vadd(pAgg + r * aggStride, pAgg + r * aggStride, pSrcRows + i * srcStride,
             1, 1, 1, 1, aggBlk, aggBlk, srcBlk);
        seen |= bit;
    }
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void MeAddHalfStep(
    __ubuf__ float* dst, __ubuf__ float* a, __ubuf__ float* b, int32_t nElem)
{
    int32_t rep = nElem >> 6;
    if (rep > 0) {
        MeDma::MaskAll();
        vadd(dst, a, b, static_cast<uint8_t>(rep), 1, 1, 1, 8, 8, 8);
    }
    int32_t tail = nElem & 63;
    if (tail > 0) {
        MeDma::MaskLow(tail);
        vadd(dst + rep * 64, a + rep * 64, b + rep * 64, 1, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void MeTreeReduceRows(
    __ubuf__ float* dstRow, __ubuf__ float* srcRows, int32_t nRows, int32_t dim)
{
    uint8_t dBlk = static_cast<uint8_t>(dim >> 3);
    if (nRows <= 1) {
        float zeroVal = 0.0f;
        MeDma::MaskLow(dim);
        vadds(dstRow, srcRows, zeroVal, 1, 1, 1, dBlk, dBlk);
        pipe_barrier(PIPE_V);
        return;
    }
    int32_t h0 = nRows >> 1;
    MeAddHalfStep(dstRow, srcRows, srcRows + h0 * dim, h0 * dim);
    if ((nRows & 1) != 0) {
        MeDma::MaskLow(dim);
        vadd(dstRow, dstRow, srcRows + (nRows - 1) * dim, 1, 1, 1, 1, dBlk, dBlk, dBlk);
        pipe_barrier(PIPE_V);
    }
    int32_t rem = h0;
    while (rem > 1) {
        int32_t hf = rem >> 1;
        MeAddHalfStep(dstRow, dstRow, dstRow + hf * dim, hf * dim);
        if ((rem & 1) != 0) {
            MeDma::MaskLow(dim);
            vadd(dstRow, dstRow, dstRow + (rem - 1) * dim, 1, 1, 1, 1, dBlk, dBlk, dBlk);
            pipe_barrier(PIPE_V);
        }
        rem = hf;
    }
}

__aicore__ __attribute__((always_inline)) inline bool MeDetectUniDst(
    const __ubuf__ int32_t* pDst, int32_t eCnt, int32_t& d0)
{
    if (eCnt <= 0) {
        d0 = 0;
        return false;
    }
    d0 = pDst[0];
    for (int32_t i = 1; i < eCnt; ++i) {
        if (pDst[i] != d0) {
            return false;
        }
    }
    return true;
}

__aicore__ __attribute__((always_inline)) inline bool MeResolveNodeSpan(
    int32_t numNodes, int32_t vid, int32_t groups, int32_t& nLo, int32_t& myN)
{
    int32_t nHi = 0;
    MeSplitRange(numNodes, vid, groups, nLo, nHi);
    myN = nHi - nLo;
    return myN > 0;
}

#endif

}

#endif
