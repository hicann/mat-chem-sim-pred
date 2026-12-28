/*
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
#ifndef SLIDING_WINDOW_GATHER_OPP
#include "sliding_window_gather_tiling.h"
#endif

using namespace AscendC;

namespace swg_kernel
{

enum KernelMode : uint32_t
{
    KERNEL_MODE_FALLBACK = 0U,
    KERNEL_MODE_MIX_COPY = 1U,
    KERNEL_MODE_MIX_GATHER_W4C2 = 2U,
    KERNEL_MODE_MIX_GATHER_1D = 3U,
    KERNEL_MODE_MIX_SPARSE_W8 = 4U,
    KERNEL_MODE_AIV_CONTIG_1SHOT = 5U,
    KERNEL_MODE_AIV_HOV_32K = 6U,
    KERNEL_MODE_AIV_MED_64 = 7U,
    KERNEL_MODE_AIV_OV4X_DBUF8 = 8U,
};

#ifdef __DAV_C220_VEC__

__aicore__ inline int64_t KernelSafeDiv(int64_t dividend, int64_t divisor)
{
    if (divisor == 0 || divisor < 0) {
        return 0;
    }
    return dividend / divisor;
}

__aicore__ inline int64_t KernelSafeMod(int64_t dividend, int64_t divisor)
{
    if (divisor == 0 || divisor < 0) {
        return 0;
    }
    return dividend % divisor;
}

__aicore__ inline int64_t KernelCeilDiv(int64_t dividend, int64_t divisor)
{
    if (divisor == 0 || divisor < 0) {
        return 0;
    }
    return (dividend + divisor - 1) / divisor;
}

__aicore__ inline bool IsAligned32(GM_ADDR x, GM_ADDR out, GM_ADDR index)
{
    const bool xOk = (reinterpret_cast<uintptr_t>(x) & 31U) == 0U;
    const bool outOk = (reinterpret_cast<uintptr_t>(out) & 31U) == 0U;
    const bool idxOk = (reinterpret_cast<uintptr_t>(index) & 31U) == 0U;
    return xOk && outOk && idxOk;
}

__aicore__ inline void Iota64(__ubuf__ int32_t* dst, int32_t origin)
{
    __ubuf__ uint64_t* dst64 = reinterpret_cast<__ubuf__ uint64_t*>(dst);
    uint64_t pair = static_cast<uint64_t>(static_cast<uint32_t>(origin)) |
                    (static_cast<uint64_t>(static_cast<uint32_t>(origin + 1)) << 32);
#pragma unroll
    for (int32_t k = 0; k < 8; ++k)
    {
        dst64[k] = pair;
        pair += 0x0000000200000002ULL;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(dst + 16, dst, 16, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(dst + 32, dst, 32, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void IotaM64(__ubuf__ int32_t* dst, int32_t origin, int32_t count)
{
    Iota64(dst, origin);
    set_vector_mask(0ULL, ~0ULL);
    for (int32_t span = 64; span < count; span <<= 1)
    {
        const int32_t rem = count - span;
        const int32_t take = (rem < span) ? rem : span;
        vadds(dst + span, dst, span, static_cast<uint8_t>((take + 63) >> 6), 1, 1, 8, 8);
        if (span + take < count)
        {
            pipe_barrier(PIPE_V);
        }
    }
}

__aicore__ inline event_t Ring3(int32_t slot)
{
    return (slot == 0) ? EVENT_ID0 : ((slot == 1) ? EVENT_ID1 : EVENT_ID2);
}

template <typename ElemT>
__aicore__ inline void GenericSwg(int64_t coreId, int64_t numCores, __gm__ ElemT* srcX, __gm__ ElemT* dstY,
                                  __gm__ int32_t* dstIdx, int64_t winTotal, int64_t channels, int64_t winSz,
                                  int64_t stepSz, int64_t dilSz)
{
    if (numCores <= 0 || winSz <= 0)
    {
        return;
    }
    const int64_t allRows = winTotal * winSz;
    const int64_t perCore = ((KernelCeilDiv(allRows, numCores) + 63) >> 6) << 6;
    const int64_t beginR = coreId * perCore;
    const int64_t endR = (beginR + perCore < allRows) ? (beginR + perCore) : allRows;
    for (int64_t r = beginR; r < endR; ++r)
    {
        const int64_t w = KernelSafeDiv(r, winSz);
        const int64_t j = r - w * winSz;
        const int64_t s = w * stepSz + j * dilSz;
        dstIdx[r] = static_cast<int32_t>(s);
        const int64_t dBase = r * channels;
        const int64_t sBase = s * channels;
        for (int64_t c = 0; c < channels; ++c)
        {
            dstY[dBase + c] = srcX[sBase + c];
        }
    }
}

__aicore__ inline void RunMixCopyData(__gm__ float* srcX, __gm__ float* dstY, uint32_t yBytes, bool yM32)
{
    __ubuf__ float* ubY = reinterpret_cast<__ubuf__ float*>(0);
    const uint16_t yBlks = static_cast<uint16_t>((yBytes + 31U) >> 5);
    copy_gm_to_ubuf(ubY, srcX, 0, 1, yBlks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    if (yM32)
    {
        copy_ubuf_to_gm(dstY, ubY, 0, 1, yBlks, 0, 0);
    }
    else
    {
        copy_ubuf_to_gm_align_b32(dstY, ubY, 0, 1, yBytes, 0, 0, 0, 0);
    }
}

__aicore__ inline void RunMixCopyIdx(__gm__ int32_t* dstIdx, uint32_t iBytes, int32_t pairs, bool iM32)
{
    __ubuf__ uint64_t* ubI = reinterpret_cast<__ubuf__ uint64_t*>(0);
    uint64_t val = 0x0000000100000000ULL;
    for (int32_t k = 0; k < pairs; ++k)
    {
        ubI[k] = val;
        val += 0x0000000200000002ULL;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    if (iM32)
    {
        copy_ubuf_to_gm(dstIdx, reinterpret_cast<__ubuf__ int32_t*>(0), 0, 1,
                        static_cast<uint16_t>(iBytes >> 5), 0, 0);
    }
    else
    {
        copy_ubuf_to_gm_align_b32(dstIdx, reinterpret_cast<__ubuf__ int32_t*>(0), 0, 1, iBytes, 0, 0, 0, 0);
    }
}

__aicore__ inline void RunMixCopy(__gm__ float* srcX, __gm__ float* dstY, __gm__ int32_t* dstIdx, uint64_t desc)
{
    const uint32_t yBytes = static_cast<uint32_t>(desc & 0xFFFFU);
    const uint32_t iBytes = static_cast<uint32_t>((desc >> 16) & 0xFFFFU);
    const int32_t pairs = static_cast<int32_t>((desc >> 32) & 0xFFFFU);
    const bool yM32 = ((desc >> 48) & 1ULL) != 0ULL;
    const bool iM32 = ((desc >> 49) & 1ULL) != 0ULL;
    if (GetSubBlockIdx() == 0)
    {
        RunMixCopyData(srcX, dstY, yBytes, yM32);
    }
    else
    {
        RunMixCopyIdx(dstIdx, iBytes, pairs, iM32);
    }
}

__aicore__ inline int32_t FillGather1DOffsets(__ubuf__ uint32_t* ubOff, int32_t nWin, int32_t wLen, int32_t stepSz,
                                              int32_t dilSz)
{
    int32_t posO = 0;
    int32_t rowB = 0;
    const int32_t stB = stepSz << 2;
    const int32_t dlB = dilSz << 2;
    if (wLen == 3)
    {
        const int32_t dl2 = dlB << 1;
        for (int32_t wi = 0; wi < nWin; ++wi)
        {
            ubOff[posO] = static_cast<uint32_t>(rowB);
            ubOff[posO + 1] = static_cast<uint32_t>(rowB + dlB);
            ubOff[posO + 2] = static_cast<uint32_t>(rowB + dl2);
            posO += 3;
            rowB += stB;
        }
        return posO;
    }
    for (int32_t wi = 0; wi < nWin; ++wi)
    {
        int32_t curB = rowB;
        for (int32_t ti = 0; ti < wLen; ++ti)
        {
            ubOff[posO++] = static_cast<uint32_t>(curB);
            curB += dlB;
        }
        rowB += stB;
    }
    return posO;
}

__aicore__ inline void RunMixGather1DData(__gm__ float* srcX, __gm__ float* dstY, uint16_t srcBlks, uint32_t outLen,
                                          int32_t nWin, int32_t wLen, int32_t stepSz, int32_t dilSz)
{
    __ubuf__ float* ubSrc = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ uint32_t* ubOff = reinterpret_cast<__ubuf__ uint32_t*>(32768);
    __ubuf__ uint32_t* ubOut = reinterpret_cast<__ubuf__ uint32_t*>(33088);

    copy_gm_to_ubuf(ubSrc, srcX, 0, 1, srcBlks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    const int32_t posO = FillGather1DOffsets(ubOff, nWin, wLen, stepSz, dilSz);
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    set_vector_mask(0ULL, (posO >= 64) ? ~0ULL : ((1ULL << posO) - 1ULL));
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vgather(ubOut, ubOff, 0U, 8, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(dstY, reinterpret_cast<__ubuf__ float*>(ubOut), 0, 1, outLen, 0, 0, 0, 0);
}

__aicore__ inline void RunMixGather1DIdx(__gm__ int32_t* dstIdx, uint32_t outLen, int32_t nWin, int32_t wLen,
                                         int32_t stepSz, int32_t dilSz)
{
    __ubuf__ int32_t* ubIdx = reinterpret_cast<__ubuf__ int32_t*>(0);
    int32_t posI = 0;
    int32_t rowI = 0;
    if (wLen == 3)
    {
        const int32_t dl2 = dilSz << 1;
        for (int32_t wi = 0; wi < nWin; ++wi)
        {
            ubIdx[posI] = rowI;
            ubIdx[posI + 1] = rowI + dilSz;
            ubIdx[posI + 2] = rowI + dl2;
            posI += 3;
            rowI += stepSz;
        }
    }
    else
    {
        for (int32_t wi = 0; wi < nWin; ++wi)
        {
            int32_t curI = rowI;
            for (int32_t ti = 0; ti < wLen; ++ti)
            {
                ubIdx[posI++] = curI;
                curI += dilSz;
            }
            rowI += stepSz;
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(dstIdx, ubIdx, 0, 1, outLen, 0, 0, 0, 0);
}

__aicore__ inline void RunMixGather1D(__gm__ float* srcX, __gm__ float* dstY, __gm__ int32_t* dstIdx,
                                      uint64_t shapeMeta, uint64_t strideMeta)
{
    const uint16_t srcBlks = static_cast<uint16_t>(shapeMeta & 0xFFFFU);
    const uint32_t outLen = static_cast<uint32_t>(static_cast<uint16_t>(shapeMeta >> 16));
    const int32_t nWin = static_cast<int32_t>(static_cast<uint16_t>(shapeMeta >> 32));
    const int32_t wLen = static_cast<int32_t>(static_cast<uint16_t>(shapeMeta >> 48));
    const int32_t stepSz = static_cast<int32_t>(strideMeta);
    const int32_t dilSz = static_cast<int32_t>(strideMeta >> 32);

    if (GetSubBlockIdx() == 0)
    {
        RunMixGather1DData(srcX, dstY, srcBlks, outLen, nWin, wLen, stepSz, dilSz);
    }
    else
    {
        RunMixGather1DIdx(dstIdx, outLen, nWin, wLen, stepSz, dilSz);
    }
}

__aicore__ inline void FillW4C2Offsets(__ubuf__ uint64_t* off64, int32_t nWin, uint32_t stepU)
{
    const uint32_t bstep = stepU << 3;
    const uint64_t bs64 = static_cast<uint64_t>(bstep) | (static_cast<uint64_t>(bstep) << 32);
    uint64_t o0 = 0x0000000400000000ULL;
    uint64_t o1 = 0x0000000C00000008ULL;
    uint64_t o2 = 0x0000001400000010ULL;
    uint64_t o3 = 0x0000001C00000018ULL;
    for (int32_t w = 0; w < nWin; ++w)
    {
        off64[w * 4 + 0] = o0;
        off64[w * 4 + 1] = o1;
        off64[w * 4 + 2] = o2;
        off64[w * 4 + 3] = o3;
        o0 += bs64;
        o1 += bs64;
        o2 += bs64;
        o3 += bs64;
    }
    const int32_t padEnd = (nWin <= 8) ? 32 : 64;
    for (int32_t k = nWin << 2; k < padEnd; ++k)
    {
        off64[k] = 0ULL;
    }
}

__aicore__ inline void RunMixGatherW4C2Data(__gm__ float* srcX, __gm__ float* dstY, uint16_t srcBlks, uint16_t outBlks,
                                            uint32_t stepU)
{
    __ubuf__ float* ubSrc = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ uint64_t* off64 = reinterpret_cast<__ubuf__ uint64_t*>(16384);
    __ubuf__ uint32_t* ubOut = reinterpret_cast<__ubuf__ uint32_t*>(17472);
    const int32_t nWin = static_cast<int32_t>(outBlks);

    copy_gm_to_ubuf(ubSrc, srcX, 0, 1, srcBlks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    FillW4C2Offsets(off64, nWin, stepU);
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    set_vector_mask(0ULL, ~0ULL);
    const uint8_t vrep = (nWin <= 8) ? 1 : 2;
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vgather(ubOut, reinterpret_cast<__ubuf__ uint32_t*>(off64), 0U, 8, vrep);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(dstY, reinterpret_cast<__ubuf__ float*>(ubOut), 0, 1, outBlks, 0, 0);
}

__aicore__ inline void RunMixGatherW4C2Idx(__gm__ int32_t* dstIdx, uint32_t iBytes, uint32_t stepU, int32_t nWin)
{
    __ubuf__ uint64_t* idx64 = reinterpret_cast<__ubuf__ uint64_t*>(0);
    const uint64_t st64 = static_cast<uint64_t>(stepU) | (static_cast<uint64_t>(stepU) << 32);
    uint64_t i0 = 0x0000000100000000ULL;
    uint64_t i1 = 0x0000000300000002ULL;
    for (int32_t w = 0; w < nWin; ++w)
    {
        idx64[w * 2 + 0] = i0;
        idx64[w * 2 + 1] = i1;
        i0 += st64;
        i1 += st64;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(dstIdx, reinterpret_cast<__ubuf__ int32_t*>(idx64), 0, 1, iBytes, 0, 0, 0, 0);
}

__aicore__ inline void RunMixGatherW4C2(__gm__ float* srcX, __gm__ float* dstY, __gm__ int32_t* dstIdx, uint64_t desc)
{
    const uint16_t srcBlks = static_cast<uint16_t>(desc & 0xFFFFU);
    const uint16_t outBlks = static_cast<uint16_t>((desc >> 16) & 0xFFFFU);
    const uint32_t iBytes = static_cast<uint32_t>((desc >> 32) & 0xFFFFU);
    const uint32_t stepU = static_cast<uint32_t>(desc >> 48);

    if (GetSubBlockIdx() == 0)
    {
        RunMixGatherW4C2Data(srcX, dstY, srcBlks, outBlks, stepU);
    }
    else
    {
        RunMixGatherW4C2Idx(dstIdx, iBytes, stepU, static_cast<int32_t>(outBlks));
    }
}

__aicore__ inline void RunMixSparseW8Data(__gm__ float* srcX, __gm__ float* dstY, int32_t nWin, uint16_t srcBlks,
                                          uint8_t blkStep)
{
    __ubuf__ uint16_t* ubSrc = reinterpret_cast<__ubuf__ uint16_t*>(0);
    __ubuf__ uint16_t* ubOut = reinterpret_cast<__ubuf__ uint16_t*>(16448);
    copy_gm_to_ubuf(ubSrc, reinterpret_cast<__gm__ uint16_t*>(srcX), 0, 1, srcBlks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_vector_mask(~0ULL, ~0ULL);
    const uint8_t repSt = static_cast<uint8_t>(blkStep << 3);
    vor(ubOut, ubSrc, ubSrc, static_cast<uint8_t>((nWin + 7) >> 3), 1, blkStep, blkStep, 8, repSt, repSt);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ uint16_t*>(dstY), ubOut, 0, 1, static_cast<uint16_t>(nWin), 0, 0);
}

__aicore__ inline void RunMixSparseW8Idx(__gm__ int32_t* dstIdx, int32_t nWin, int32_t stepSz)
{
    __ubuf__ int32_t* ubIdx = reinterpret_cast<__ubuf__ int32_t*>(0);
    __ubuf__ uint64_t* idx64 = reinterpret_cast<__ubuf__ uint64_t*>(0);
    idx64[0] = 0x0000000100000000ULL;
    idx64[1] = 0x0000000300000002ULL;
    idx64[2] = 0x0000000500000004ULL;
    idx64[3] = 0x0000000700000006ULL;
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_vector_mask(0ULL, 0xFFULL);
    vadds(ubIdx + 8, ubIdx, stepSz, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(ubIdx + 16, ubIdx, stepSz << 1, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(ubIdx + 32, ubIdx, stepSz << 2, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, ~0ULL);
    vadds(ubIdx + 64, ubIdx, stepSz << 3, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(ubIdx + 128, ubIdx, stepSz << 4, 2, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(ubIdx + 256, ubIdx, stepSz << 5, 4, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(dstIdx, ubIdx, 0, 1, static_cast<uint16_t>(nWin), 0, 0);
}

__aicore__ inline void RunMixSparseW8(__gm__ float* srcX, __gm__ float* dstY, __gm__ int32_t* dstIdx, uint64_t desc)
{
    const int32_t nWin = static_cast<int32_t>(desc & 0xFFFFU);
    const uint16_t srcBlks = static_cast<uint16_t>((desc >> 16) & 0xFFFFU);
    const uint8_t blkStep = static_cast<uint8_t>((desc >> 32) & 0xFFU);
    const int32_t stepSz = static_cast<int32_t>(desc >> 40);

    if (GetSubBlockIdx() == 0)
    {
        RunMixSparseW8Data(srcX, dstY, nWin, srcBlks, blkStep);
    }
    else
    {
        RunMixSparseW8Idx(dstIdx, nWin, stepSz);
    }
}

__aicore__ inline void EmitMed64Indices(__gm__ int32_t* dstIdx, int64_t wStart, int64_t myWins)
{
    __ubuf__ int32_t* ubI = reinterpret_cast<__ubuf__ int32_t*>(98304);
    Iota64(ubI, static_cast<int32_t>(wStart * 32));
    if (myWins > 1)
    {
        set_vector_mask(0ULL, ~0ULL);
        for (int64_t span = 1; span < myWins; span <<= 1)
        {
            const int64_t take = (myWins - span < span) ? (myWins - span) : span;
            vadds(ubI + (span << 6), ubI, static_cast<int32_t>(span * 32), static_cast<uint8_t>(take), 1, 1, 8, 8);
            if (span + take < myWins)
            {
                pipe_barrier(PIPE_V);
            }
        }
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(dstIdx + (wStart << 6), ubI, 0, 1, static_cast<uint16_t>(myWins << 3), 0, 0);
}

__aicore__ inline void RunAivMed64(__gm__ float* srcX, __gm__ float* dstY, __gm__ int32_t* dstIdx, int64_t winTotal,
                                   int64_t segWords)
{
    const int64_t coreId = GetBlockIdx();
    const int64_t numCores = GetBlockNum();
    const int64_t quot = KernelSafeDiv(winTotal, numCores);
    const int64_t rem = KernelSafeMod(winTotal, numCores);
    const int64_t wStart = coreId * quot + (coreId < rem ? coreId : rem);
    const int64_t myWins = quot + (coreId < rem ? 1 : 0);
    if (myWins <= 0)
    {
        return;
    }

    const int64_t winWords = segWords << 1;
    const uint16_t wBlks = static_cast<uint16_t>(winWords >> 3);
    __ubuf__ float* ubX = reinterpret_cast<__ubuf__ float*>(0);
    copy_gm_to_ubuf(ubX, srcX + wStart * segWords, 0, 1, static_cast<uint16_t>((myWins + 1) * (segWords >> 3)), 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);

    EmitMed64Indices(dstIdx, wStart, myWins);

    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    const uint16_t nbEven = static_cast<uint16_t>((myWins + 1) >> 1);
    copy_ubuf_to_gm(dstY + wStart * winWords, ubX, 0, nbEven, wBlks, 0, wBlks);
    if (myWins > 1)
    {
        const uint16_t nbOdd = static_cast<uint16_t>(myWins >> 1);
        copy_ubuf_to_gm(dstY + (wStart + 1) * winWords, ubX + segWords, 0, nbOdd, wBlks, 0, wBlks);
    }
}

__aicore__ inline void RunAivContig1Shot(__gm__ float* srcX, __gm__ float* dstY, __gm__ int32_t* dstIdx,
                                         uint64_t qrMeta)
{
    const int64_t coreId = GetBlockIdx();
    const int64_t qU = static_cast<int64_t>(qrMeta & 0xFFFFFFFFULL);
    const int64_t rU = static_cast<int64_t>(qrMeta >> 32);
    const int64_t units = qU + (coreId < rU ? 1 : 0);
    if (units <= 0)
    {
        return;
    }

    const int64_t rowLo = (coreId * qU + (coreId < rU ? coreId : rU)) << 7;
    const int64_t rowHi = rowLo + (units << 7);
    __ubuf__ float* ubY = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ int32_t* ubI = reinterpret_cast<__ubuf__ int32_t*>(65536);

    for (int64_t pos = rowLo; pos < rowHi;)
    {
        const int64_t take = (rowHi - pos > 16256) ? 16256 : (rowHi - pos);
        const uint16_t blks = static_cast<uint16_t>(take >> 3);

        copy_gm_to_ubuf(ubY, srcX + pos, 0, 1, blks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);

        IotaM64(ubI, static_cast<int32_t>(pos), static_cast<int32_t>(take));
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm(dstIdx + pos, ubI, 0, 1, blks, 0, 0);

        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(dstY + pos, ubY, 0, 1, blks, 0, 0);

        pos += take;
        if (pos < rowHi)
        {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
    }
}

struct Hov32kSchedule
{
    int64_t wElems;
    int64_t rankLo;
    int64_t stripe;
    int64_t mySegs;
    bool liteBlk;
};

__aicore__ inline __ubuf__ float* Hov32kBufF(int32_t slot)
{
    return reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(slot) << 16);
}

__aicore__ inline __ubuf__ uint16_t* Hov32kBufU(int32_t slot)
{
    return reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(slot) << 16);
}

__aicore__ inline Hov32kSchedule ComputeHov32kSchedule(uint64_t segPack, uint64_t recipCores, int64_t me,
                                                       int64_t totalBlk)
{
    const int64_t baseCnt = static_cast<int64_t>(segPack & 0xFFFFFFFFULL);
    const int64_t liteNum = static_cast<int64_t>((segPack >> 32) & 0xFFFFULL);
    const int64_t wElems = static_cast<int64_t>(segPack >> 48);
    const int64_t rankLo = (recipCores != 0ULL)
        ? static_cast<int64_t>((static_cast<uint64_t>(me * liteNum) * recipCores) >> 32)
        : me;
    const int64_t rankHi = (recipCores != 0ULL)
        ? static_cast<int64_t>((static_cast<uint64_t>((me + 1) * liteNum) * recipCores) >> 32)
        : (me + 1);
    const bool liteBlk = (rankHi > rankLo);
    const int64_t heavyNum = totalBlk - liteNum;
    const int64_t stripe = (recipCores == 0ULL) ? me : (liteBlk ? (heavyNum + rankLo) : (me - rankLo));
    const int64_t mySegs = liteBlk ? baseCnt : (baseCnt + 1);
    return Hov32kSchedule{wElems, rankLo, stripe, mySegs, liteBlk};
}

__aicore__ inline void PrefetchHov32kInitial(__gm__ float* srcX, const Hov32kSchedule& sch, int64_t totalBlk)
{
    constexpr int64_t kSegElems = 8192;
    copy_gm_to_ubuf(Hov32kBufF(0), srcX + sch.stripe * kSegElems, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    if (sch.mySegs > 1)
    {
        copy_gm_to_ubuf(Hov32kBufF(1), srcX + (sch.stripe + totalBlk) * kSegElems, 0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    if (!sch.liteBlk && sch.mySegs > 2)
    {
        copy_gm_to_ubuf(Hov32kBufF(2), srcX + (sch.stripe + 2 * totalBlk) * kSegElems, 0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    }
}

__aicore__ inline void EmitHov32kFirstSegment(__gm__ float* dstY, int64_t stripe, int64_t winTotal)
{
    constexpr int64_t kSegElems = 8192;
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    if (stripe > 0)
    {
        copy_ubuf_to_gm(dstY + (2 * stripe - 1) * kSegElems, Hov32kBufF(0), 0, 1, 1024, 0, 0);
    }
    if (stripe < winTotal)
    {
        copy_ubuf_to_gm(dstY + (2 * stripe) * kSegElems, Hov32kBufF(0), 0, 1, 1024, 0, 0);
    }
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
}

__aicore__ inline bool EmitHov32kIndices(__gm__ int32_t* dstIdx, uint64_t idxPack, int64_t rankLo, int64_t wElems)
{
    const int64_t iq = static_cast<int64_t>(idxPack & 0xFFFFFFFFULL);
    const int64_t ir = static_cast<int64_t>(idxPack >> 32);
    const int64_t w0 = rankLo * iq + (rankLo < ir ? rankLo : ir);
    const int64_t wcnt = iq + (rankLo < ir ? 1 : 0);
    const int64_t capW = KernelSafeDiv(12288LL, wElems);
    if (wcnt <= 0 || capW <= 0)
    {
        return false;
    }
    __ubuf__ int32_t* protoUb = reinterpret_cast<__ubuf__ int32_t*>(131072);
    __ubuf__ int32_t* emitUb = reinterpret_cast<__ubuf__ int32_t*>(147456);
    IotaM64(protoUb, 0, static_cast<int32_t>(wElems));
    pipe_barrier(PIPE_V);

    const int64_t stepE = wElems >> 1;
    const uint8_t vrep = static_cast<uint8_t>(wElems >> 6);
    set_vector_mask(0ULL, ~0ULL);
    for (int64_t offW = 0; offW < wcnt;)
    {
        const int64_t grp = (wcnt - offW < capW) ? (wcnt - offW) : capW;
        for (int64_t j = 0; j < grp; ++j)
        {
            vadds(emitUb + j * wElems, protoUb, static_cast<int32_t>((w0 + offW + j) * stepE), vrep, 1, 1, 8, 8);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        copy_ubuf_to_gm(dstIdx + (w0 + offW) * wElems, emitUb, 0, 1,
                        static_cast<uint16_t>((grp * wElems) >> 3), 0, 0);
        offW += grp;
        if (offW < wcnt)
        {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        }
    }
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    return true;
}

__aicore__ inline void EmitHov32kRingSegment(int32_t curS, event_t ce, int64_t sg, int64_t winTotal, __gm__ float* dstY)
{
    constexpr int64_t kSegElems = 8192;
    wait_flag(PIPE_MTE2, PIPE_V, ce);
    if (sg < winTotal)
    {
        __ubuf__ uint16_t* curU = Hov32kBufU(curS);
        vor(curU + 16384, curU, curU, 128, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, ce);
        wait_flag(PIPE_V, PIPE_MTE3, ce);
        copy_ubuf_to_gm(dstY + (2 * sg - 1) * kSegElems, Hov32kBufF(curS), 0, 1, 2048, 0, 0);
    }
    else
    {
        set_flag(PIPE_V, PIPE_MTE3, ce);
        wait_flag(PIPE_V, PIPE_MTE3, ce);
        copy_ubuf_to_gm(dstY + (2 * winTotal - 1) * kSegElems, Hov32kBufF(curS), 0, 1, 1024, 0, 0);
    }
    set_flag(PIPE_MTE3, PIPE_MTE2, ce);
}

__aicore__ inline void RunHov32kRing(__gm__ float* srcX, __gm__ float* dstY, const Hov32kSchedule& sch,
                                     int64_t winTotal, int64_t totalBlk)
{
    constexpr int64_t kSegElems = 8192;
    set_vector_mask(~0ULL, ~0ULL);
    const int32_t ringLen = sch.liteBlk ? 2 : 3;
    int64_t fetchK = (sch.mySegs < ringLen) ? sch.mySegs : ringLen;
    int32_t curS = 1;
    int32_t preS = 0;
    for (int64_t k = 1; k < sch.mySegs; ++k)
    {
        if (fetchK < sch.mySegs && fetchK <= k + ringLen - 1)
        {
            const event_t pe = Ring3(preS);
            wait_flag(PIPE_MTE3, PIPE_MTE2, pe);
            copy_gm_to_ubuf(Hov32kBufF(preS), srcX + (sch.stripe + fetchK * totalBlk) * kSegElems, 0, 1, 1024, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, pe);
            ++fetchK;
            preS = (preS + 1 == ringLen) ? 0 : (preS + 1);
        }
        EmitHov32kRingSegment(curS, Ring3(curS), sch.stripe + k * totalBlk, winTotal, dstY);
        curS = (curS + 1 == ringLen) ? 0 : (curS + 1);
    }
}

__aicore__ inline void RunAivHov32k(__gm__ float* srcX, __gm__ float* dstY, __gm__ int32_t* dstIdx, int64_t winTotal,
                                    uint64_t segPack, uint64_t idxPack, uint64_t recipCores)
{
    const int64_t me = GetBlockIdx();
    const int64_t totalBlk = GetBlockNum();
    const Hov32kSchedule sch = ComputeHov32kSchedule(segPack, recipCores, me, totalBlk);
    if (sch.mySegs <= 0)
    {
        return;
    }

    PrefetchHov32kInitial(srcX, sch, totalBlk);
    EmitHov32kFirstSegment(dstY, sch.stripe, winTotal);
    const bool idxEmitted = sch.liteBlk ? EmitHov32kIndices(dstIdx, idxPack, sch.rankLo, sch.wElems) : false;
    RunHov32kRing(srcX, dstY, sch, winTotal, totalBlk);

    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    if (sch.mySegs > 1)
    {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }
    if (idxEmitted || (!sch.liteBlk && sch.mySegs > 2))
    {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    }
}

__aicore__ inline __ubuf__ uint16_t* Ov4xUbIn(int32_t ping)
{
    return reinterpret_cast<__ubuf__ uint16_t*>(ping ? 12288 : 0);
}

__aicore__ inline __ubuf__ uint16_t* Ov4xUbY(int32_t ping)
{
    return reinterpret_cast<__ubuf__ uint16_t*>(ping ? 57344 : 24576);
}

__aicore__ inline __ubuf__ int32_t* Ov4xUbI(int32_t ping)
{
    return reinterpret_cast<__ubuf__ int32_t*>(ping ? 122880 : 90112);
}

__aicore__ inline void InitOv4xDbuf8(__gm__ float* srcX, __gm__ int32_t* dstIdx, int64_t wLo, int64_t wHi)
{
    const int64_t b0 = (wHi - wLo < 8) ? (wHi - wLo) : 8;
    copy_gm_to_ubuf(Ov4xUbIn(0), reinterpret_cast<__gm__ uint16_t*>(srcX + (wLo << 8)), 0, 1,
                    static_cast<uint16_t>((b0 + 3) << 5), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (wLo + b0 < wHi)
    {
        const int64_t b1 = (wHi - (wLo + b0) < 8) ? (wHi - (wLo + b0)) : 8;
        copy_gm_to_ubuf(Ov4xUbIn(1), reinterpret_cast<__gm__ uint16_t*>(srcX + ((wLo + b0) << 8)), 0, 1,
                        static_cast<uint16_t>((b1 + 3) << 5), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    __ubuf__ int32_t* ubI0 = Ov4xUbI(0);
    IotaM64(ubI0, static_cast<int32_t>(wLo << 8), 1024);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, ~0ULL);
    vadds(ubI0 + 1024, ubI0, 256, 16, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(ubI0 + 2048, ubI0, 512, 32, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(ubI0 + 4096, ubI0, 1024, 64, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(dstIdx + (wLo << 10), ubI0, 0, 1, static_cast<uint16_t>(b0 << 7), 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);

    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
}

__aicore__ inline void StepOv4xDbuf8(__gm__ float* srcX, __gm__ float* dstY, __gm__ int32_t* dstIdx, int64_t wLo,
                                     int64_t wHi, int64_t cur, int64_t take, int32_t ping)
{
    const event_t yEv = ping ? EVENT_ID1 : EVENT_ID0;
    const event_t iEv = ping ? EVENT_ID3 : EVENT_ID2;

    if (cur > wLo)
    {
        wait_flag(PIPE_MTE3, PIPE_V, iEv);
        set_vector_mask(0ULL, ~0ULL);
        vadds(Ov4xUbI(ping), Ov4xUbI(ping ^ 1), 2048, 128, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, iEv);
        wait_flag(PIPE_V, PIPE_MTE3, iEv);
        copy_ubuf_to_gm(dstIdx + (cur << 10), Ov4xUbI(ping), 0, 1, static_cast<uint16_t>(take << 7), 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, iEv);
    }

    wait_flag(PIPE_MTE2, PIPE_V, yEv);
    wait_flag(PIPE_MTE3, PIPE_V, yEv);
    set_vector_mask(~0ULL, ~0ULL);
    __ubuf__ uint16_t* curIn = Ov4xUbIn(ping);
    __ubuf__ uint16_t* curY = Ov4xUbY(ping);
    for (int64_t j = 0; j < take; ++j)
    {
        vor(curY + (j << 11), curIn + (j << 9), curIn + (j << 9), 16, 1, 1, 1, 8, 8, 8);
    }
    if (cur + 16 < wHi)
    {
        set_flag(PIPE_V, PIPE_MTE2, yEv);
        wait_flag(PIPE_V, PIPE_MTE2, yEv);
        const int64_t nxt = (wHi - (cur + 16) < 8) ? (wHi - (cur + 16)) : 8;
        copy_gm_to_ubuf(curIn, reinterpret_cast<__gm__ uint16_t*>(srcX + ((cur + 16) << 8)), 0, 1,
                        static_cast<uint16_t>((nxt + 3) << 5), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, yEv);
    }
    set_flag(PIPE_V, PIPE_MTE3, yEv);
    wait_flag(PIPE_V, PIPE_MTE3, yEv);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ uint16_t*>(dstY + (cur << 10)), curY, 0, 1,
                    static_cast<uint16_t>(take << 7), 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, yEv);
}

__aicore__ inline void RunAivOv4xDbuf8(__gm__ float* srcX, __gm__ float* dstY, __gm__ int32_t* dstIdx, uint64_t qrMeta)
{
    const int64_t coreId = GetBlockIdx();
    const int64_t qW = static_cast<int64_t>(qrMeta & 0xFFFFFFFFULL);
    const int64_t rW = static_cast<int64_t>(qrMeta >> 32);
    const int64_t wLo = coreId * qW + (coreId < rW ? coreId : rW);
    const int64_t wHi = wLo + qW + (coreId < rW ? 1 : 0);
    if (wLo >= wHi)
    {
        return;
    }

    InitOv4xDbuf8(srcX, dstIdx, wLo, wHi);
    int32_t ping = 0;
    for (int64_t cur = wLo; cur < wHi;)
    {
        const int64_t take = (wHi - cur < 8) ? (wHi - cur) : 8;
        StepOv4xDbuf8(srcX, dstY, dstIdx, wLo, wHi, cur, take, ping);
        cur += take;
        ping ^= 1;
    }

    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
}

template <typename Tiling>
__aicore__ inline bool TryRunMixFastPath(__gm__ float* srcX, __gm__ float* dstY, __gm__ int32_t* dstIdx,
                                         const Tiling& data)
{
    if (data.mode == KERNEL_MODE_MIX_COPY)
    {
        RunMixCopy(srcX, dstY, dstIdx, data.meta0);
        return true;
    }
    if (data.mode == KERNEL_MODE_MIX_GATHER_W4C2)
    {
        RunMixGatherW4C2(srcX, dstY, dstIdx, data.meta0);
        return true;
    }
    if (data.mode == KERNEL_MODE_MIX_GATHER_1D)
    {
        RunMixGather1D(srcX, dstY, dstIdx, data.meta0, data.meta1);
        return true;
    }
    if (data.mode == KERNEL_MODE_MIX_SPARSE_W8)
    {
        RunMixSparseW8(srcX, dstY, dstIdx, data.meta0);
        return true;
    }
    return false;
}

template <typename Tiling>
__aicore__ inline bool TryRunAivFastPath(__gm__ float* srcX, __gm__ float* dstY, __gm__ int32_t* dstIdx,
                                         const Tiling& data)
{
    if (data.mode == KERNEL_MODE_AIV_CONTIG_1SHOT)
    {
        RunAivContig1Shot(srcX, dstY, dstIdx, data.meta0);
        return true;
    }
    if (data.mode == KERNEL_MODE_AIV_HOV_32K)
    {
        RunAivHov32k(srcX, dstY, dstIdx, data.winTotal, data.meta0, data.meta1, data.meta2);
        return true;
    }
    if (data.mode == KERNEL_MODE_AIV_MED_64)
    {
        RunAivMed64(srcX, dstY, dstIdx, data.winTotal, static_cast<int64_t>(data.meta0));
        return true;
    }
    if (data.mode == KERNEL_MODE_AIV_OV4X_DBUF8)
    {
        RunAivOv4xDbuf8(srcX, dstY, dstIdx, data.meta0);
        return true;
    }
    return false;
}

#endif  // __DAV_C220_VEC__

template <typename Tiling>
__aicore__ inline void DispatchMix(GM_ADDR x, GM_ADDR out, GM_ADDR index, const Tiling& data)
{
#ifdef __DAV_C220_VEC__
    if (data.winTotal == 0U)
    {
        return;
    }
    __gm__ float* srcX = reinterpret_cast<__gm__ float*>(x);
    __gm__ float* dstY = reinterpret_cast<__gm__ float*>(out);
    __gm__ int32_t* dstIdx = reinterpret_cast<__gm__ int32_t*>(index);
    if (IsAligned32(x, out, index) && TryRunMixFastPath(srcX, dstY, dstIdx, data))
    {
        return;
    }
    if (GetSubBlockIdx() == 0)
    {
        GenericSwg<float>(GetBlockIdx(), GetBlockNum(), srcX, dstY, dstIdx, data.winTotal, data.channels,
                          data.windowSize, data.stride, data.dilation);
    }
#else
    (void)x;
    (void)out;
    (void)index;
    (void)data;
#endif
}

template <typename Tiling>
__aicore__ inline void DispatchAiv(GM_ADDR x, GM_ADDR out, GM_ADDR index, const Tiling& data)
{
#ifdef __DAV_C220_VEC__
    if (data.winTotal == 0U)
    {
        return;
    }
    __gm__ int32_t* dstIdx = reinterpret_cast<__gm__ int32_t*>(index);
    if (data.dtype == 1U)
    {
        GenericSwg<uint16_t>(GetBlockIdx(), GetBlockNum(), reinterpret_cast<__gm__ uint16_t*>(x),
                             reinterpret_cast<__gm__ uint16_t*>(out), dstIdx, data.winTotal, data.channels,
                             data.windowSize, data.stride, data.dilation);
        return;
    }
    __gm__ float* srcX = reinterpret_cast<__gm__ float*>(x);
    __gm__ float* dstY = reinterpret_cast<__gm__ float*>(out);
    if (IsAligned32(x, out, index) && TryRunAivFastPath(srcX, dstY, dstIdx, data))
    {
        return;
    }
    GenericSwg<float>(GetBlockIdx(), GetBlockNum(), srcX, dstY, dstIdx, data.winTotal, data.channels,
                      data.windowSize, data.stride, data.dilation);
#else
    (void)x;
    (void)out;
    (void)index;
    (void)data;
#endif
}

}  // namespace swg_kernel

#ifndef SLIDING_WINDOW_GATHER_OPP
extern "C" __global__ __aicore__ void sliding_window_gather_aiv_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, SlidingWindowGatherTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    swg_kernel::DispatchAiv(x, out, index, tiling);
}

extern "C" __global__ __aicore__ void sliding_window_gather_mix_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, SlidingWindowGatherTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    swg_kernel::DispatchMix(x, out, index, tiling);
}
#endif
