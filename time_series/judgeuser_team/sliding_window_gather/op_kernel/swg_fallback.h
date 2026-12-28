/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SWG_FALLBACK_H
#define SWG_FALLBACK_H

#include <cstdint>
#include "kernel_operator.h"

namespace NsSlidingWindowGather {

constexpr uint32_t kFallbackMaxElems = 8192U;
constexpr uint32_t kFbIdxOff = 0U;
constexpr uint32_t kFbGatherOff = 32768U;
constexpr uint32_t kFbInOff = 65536U;
constexpr uint32_t kFbOutOff = 98304U;

__aicore__ inline void RawLoadU32(uint32_t ubOff, __gm__ uint32_t* srcPtr, uint32_t count)
{
    __ubuf__ void* dst = reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(ubOff));
    __gm__ void* src = reinterpret_cast<__gm__ void*>(srcPtr);
    if ((count & 7U) == 0U && ((reinterpret_cast<uintptr_t>(srcPtr) & 31U) == 0U)) {
        copy_gm_to_ubuf(dst, src, 0, 1U, static_cast<uint16_t>(count >> 3U), 0U, 0U);
    } else {
        copy_gm_to_ubuf_align_b32(dst, src, 0, 1U, count * 4U, 0U, 0U, 0U, 0U);
    }
}

__aicore__ inline void RawStoreU32(__gm__ uint32_t* dstPtr, uint32_t ubOff, uint32_t count)
{
    __gm__ void* dst = reinterpret_cast<__gm__ void*>(dstPtr);
    __ubuf__ void* src = reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(ubOff));
    if ((count & 7U) == 0U && ((reinterpret_cast<uintptr_t>(dstPtr) & 31U) == 0U)) {
        copy_ubuf_to_gm(dst, src, 0, 1U, static_cast<uint16_t>(count >> 3U), 0U, 0U);
    } else {
        copy_ubuf_to_gm_align_b32(dst, src, 0, 1U, count * 4U, 0U, 0U, 0U, 0U);
    }
}

__aicore__ inline void RawStoreI32(__gm__ int32_t* dstPtr, uint32_t ubOff, uint32_t count)
{
    RawStoreU32(reinterpret_cast<__gm__ uint32_t*>(dstPtr), ubOff, count);
}

__aicore__ inline void RawVaddsNorm64(__ubuf__ int32_t* dst, __ubuf__ int32_t* src, int32_t scalar, uint32_t count64)
{
    vadds(dst, src, scalar, static_cast<uint8_t>(count64 >> 6U), 1U, 1U, 8U, 8U);
}

__aicore__ inline void SeedSeq8U64(uint32_t byteOff, int32_t base, int32_t step)
{
    __ubuf__ uint64_t* dstU64 = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(byteOff));
    for (uint32_t pair = 0U; pair < 4U; ++pair) {
        const int32_t v0 = base + static_cast<int32_t>(pair * 2U) * step;
        const int32_t v1 = v0 + step;
        dstU64[pair] = static_cast<uint64_t>(static_cast<uint32_t>(v0)) |
                       (static_cast<uint64_t>(static_cast<uint32_t>(v1)) << 32U);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
}

__aicore__ inline void ExpandArange64(uint32_t byteOff, uint32_t count, bool trailingBarrier)
{
    __ubuf__ int32_t* dstPtr = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(byteOff));
    set_vector_mask(0ULL, 0xFFULL);
    for (int32_t k = 8; k < 64; k += 8) {
        vadds(dstPtr + k, dstPtr, k, 1U, 1U, 1U, 8U, 8U);
    }
    set_vector_mask(~0ULL, ~0ULL);
    if (count > 64U || trailingBarrier) {
        AscendC::PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void BuildArangeI32Fast64(uint32_t byteOff, int32_t base, uint32_t count, bool trailingBarrier)
{
    SeedSeq8U64(byteOff, base, 1);
    ExpandArange64(byteOff, count, trailingBarrier);
    __ubuf__ int32_t* dstPtr = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(byteOff));
    uint32_t built = 64U;
    while (built < count) {
        const uint32_t unit = built;
        for (uint32_t k = 1U; k < 8U && built < count; ++k) {
            const uint32_t rem = count - built;
            const uint32_t cur = (rem < unit) ? rem : unit;
            RawVaddsNorm64(dstPtr + built, dstPtr, static_cast<int32_t>(built), cur);
            built += cur;
        }
        if (built < count || trailingBarrier) {
            AscendC::PipeBarrier<PIPE_V>();
        }
    }
}

__aicore__ inline void BuildArangeI32Fan8(
    AscendC::LocalTensor<int32_t>& dst, uint32_t byteOff, int32_t base, int32_t step,
    uint32_t count, bool trailingBarrier)
{
    SeedSeq8U64(byteOff, base, step);
    uint32_t built = 8U;
    while (built < count) {
        const uint32_t unit = built;
        for (uint32_t k = 1U; k < 8U && built < count; ++k) {
            const uint32_t rem = count - built;
            const uint32_t cur = (rem < unit) ? rem : unit;
            AscendC::Adds<int32_t>(dst[built], dst[0], static_cast<int32_t>(built) * step, cur);
            built += cur;
        }
        if (built < count || trailingBarrier) {
            AscendC::PipeBarrier<PIPE_V>();
        }
    }
}

__aicore__ inline void CalcSrcSpan(
    uint64_t pi0, uint32_t curPI, uint32_t win, uint32_t stride, uint32_t dilation,
    uint32_t& minRow, uint32_t& maxRow)
{
    const uint64_t w64 = static_cast<uint64_t>(win);
    const uint64_t piLast = pi0 + static_cast<uint64_t>(curPI) - 1ULL;
    const uint32_t pFirst = static_cast<uint32_t>(pi0 / w64);
    const uint32_t iFirst = static_cast<uint32_t>(pi0 % w64);
    const uint32_t pLast = static_cast<uint32_t>(piLast / w64);
    const uint32_t iLast = static_cast<uint32_t>(piLast % w64);
    const uint32_t rFirst = pFirst * stride + iFirst * dilation;
    const uint32_t rLast = pLast * stride + iLast * dilation;
    if (pFirst == pLast) {
        minRow = rFirst;
        maxRow = rLast;
        return;
    }
    const uint32_t rNextStart = (pFirst + 1U) * stride;
    const uint32_t rPrevEnd = (pLast - 1U) * stride + (win - 1U) * dilation;
    minRow = (rFirst < rNextStart) ? rFirst : rNextStart;
    maxRow = (rPrevEnd > rLast) ? rPrevEnd : rLast;
}

__aicore__ inline void PadGatherTail(uint32_t totalOut, uint32_t aln64)
{
    __ubuf__ uint32_t* ubGather = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kFbGatherOff));
    #pragma unroll 1
    for (uint32_t t = totalOut; t < aln64; ++t) {
        ubGather[t] = 0U;
    }
}

__aicore__ inline void ExecGatherAndStore(
    __gm__ uint32_t* gmOutPtr, __gm__ int32_t* gmIdxPtr, uint64_t pi0,
    uint32_t curPI, uint32_t C, uint32_t totalOut, uint32_t aln64)
{
    AscendC::LocalTensor<uint32_t> ubInT(AscendC::TPosition::VECCALC, kFbInOff, kFallbackMaxElems);
    AscendC::LocalTensor<uint32_t> ubOutT(AscendC::TPosition::VECCALC, kFbOutOff, kFallbackMaxElems);
    AscendC::LocalTensor<uint32_t> ubGatherT(AscendC::TPosition::VECCALC, kFbGatherOff, kFallbackMaxElems);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    RawStoreI32(gmIdxPtr + pi0, kFbIdxOff, curPI);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Gather(ubOutT, ubInT, ubGatherT, 0U, aln64);
    AscendC::ResetMask();
    AscendC::SetMaskNorm();
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    RawStoreU32(gmOutPtr + pi0 * static_cast<uint64_t>(C), kFbOutOff, totalOut);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
}

__aicore__ inline uint32_t FallbackSpanStep(
    __gm__ uint32_t* gmXPtr, __gm__ uint32_t* gmOutPtr, __gm__ int32_t* gmIdxPtr,
    uint64_t pi0, uint32_t curPI, uint32_t minRow, uint32_t maxRow,
    uint32_t C, uint32_t win, uint32_t stride, uint32_t dilation)
{
    const uint32_t totalOut = curPI * C;
    const uint32_t aln64 = (totalOut + 63U) & ~63U;
    RawLoadU32(kFbInOff, gmXPtr + static_cast<uint64_t>(minRow) * C, (maxRow - minRow + 1U) * C);
    __ubuf__ int32_t* ubIdx = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(kFbIdxOff));
    __ubuf__ uint32_t* ubGather = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kFbGatherOff));
    uint32_t p = static_cast<uint32_t>(pi0 / static_cast<uint64_t>(win));
    uint32_t i = static_cast<uint32_t>(pi0 % static_cast<uint64_t>(win));
    #pragma unroll 1
    for (uint32_t k = 0U; k < curPI; ++k) {
        const uint32_t row = p * stride + i * dilation;
        ubIdx[k] = static_cast<int32_t>(row);
        const uint32_t rowBase = (row - minRow) * C;
        const uint32_t dstBase = k * C;
        #pragma unroll 1
        for (uint32_t c = 0U; c < C; ++c) {
            ubGather[dstBase + c] = (rowBase + c) << 2U;
        }
        i = (i + 1U == win) ? (p++, 0U) : (i + 1U);
    }
    PadGatherTail(totalOut, aln64);
    ExecGatherAndStore(gmOutPtr, gmIdxPtr, pi0, curPI, C, totalOut, aln64);
    return curPI;
}

__aicore__ inline uint32_t FallbackStridedStep(
    __gm__ uint32_t* gmXPtr, __gm__ uint32_t* gmOutPtr, __gm__ int32_t* gmIdxPtr,
    uint64_t pi0, uint64_t remTotal, uint32_t remInWin,
    uint32_t C, uint32_t p0, uint32_t i0, uint32_t stride, uint32_t dilation)
{
    const uint32_t cAln8 = (C + 7U) & ~7U;
    uint32_t curPI = (remTotal < static_cast<uint64_t>(remInWin)) ? static_cast<uint32_t>(remTotal) : remInWin;
    const uint32_t max2DPI = kFallbackMaxElems / cAln8;
    curPI = (curPI > max2DPI) ? max2DPI : curPI;
    curPI = (curPI > 1024U) ? 1024U : curPI;
    const uint32_t startRow = p0 * stride + i0 * dilation;
    copy_gm_to_ubuf_align_b32(
        reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(kFbInOff)),
        reinterpret_cast<__gm__ void*>(gmXPtr + static_cast<uint64_t>(startRow) * C),
        0, static_cast<uint16_t>(curPI), C * 4U, 0U, 0U, (dilation - 1U) * C * 4U, 0U);
    const uint32_t totalOut = curPI * C;
    const uint32_t aln64 = (totalOut + 63U) & ~63U;
    __ubuf__ int32_t* ubIdx = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(kFbIdxOff));
    __ubuf__ uint32_t* ubGather = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kFbGatherOff));
    #pragma unroll 1
    for (uint32_t k = 0U; k < curPI; ++k) {
        ubIdx[k] = static_cast<int32_t>(startRow + k * dilation);
        #pragma unroll 1
        for (uint32_t c = 0U; c < C; ++c) {
            ubGather[k * C + c] = (k * cAln8 + c) << 2U;
        }
    }
    PadGatherTail(totalOut, aln64);
    ExecGatherAndStore(gmOutPtr, gmIdxPtr, pi0, curPI, C, totalOut, aln64);
    return curPI;
}

__aicore__ inline void RunGatherFallback(
    __gm__ uint32_t* gmXPtr, __gm__ uint32_t* gmOutPtr, __gm__ int32_t* gmIdxPtr,
    uint32_t C, uint32_t P, uint32_t win, uint32_t stride, uint32_t dilation,
    uint32_t blkIdx, uint32_t blockNum)
{
    if (C == 0U || win == 0U || blockNum == 0U) {
        return;
    }
    const uint64_t totalPI = static_cast<uint64_t>(P) * static_cast<uint64_t>(win);
    const uint64_t piBlocks16 = (totalPI + 15ULL) >> 4U;
    const uint64_t blocksPerCore = (piBlocks16 + blockNum - 1ULL) / blockNum;
    const uint64_t piStart = static_cast<uint64_t>(blkIdx) * blocksPerCore * 16ULL;
    if (piStart >= totalPI) {
        return;
    }
    uint64_t piEnd = (static_cast<uint64_t>(blkIdx) + 1ULL) * blocksPerCore * 16ULL;
    piEnd = (piEnd > totalPI) ? totalPI : piEnd;
    const uint32_t maxOutPI = kFallbackMaxElems / C;
    const uint32_t capPI = (1024U / C > 0U) ? (1024U / C) : 1U;
    const uint32_t candLimit = (maxOutPI < capPI) ? maxOutPI : capPI;
    uint64_t pi0 = piStart;
    while (pi0 < piEnd) {
        const uint64_t remTotal = piEnd - pi0;
        uint32_t cand = (remTotal < candLimit) ? static_cast<uint32_t>(remTotal) : candLimit;
        uint32_t minRow = 0U;
        uint32_t maxRow = 0U;
        CalcSrcSpan(pi0, cand, win, stride, dilation, minRow, maxRow);
        while (cand > 1U && static_cast<uint64_t>(maxRow - minRow + 1U) * C > kFallbackMaxElems) {
            cand >>= 1U;
            CalcSrcSpan(pi0, cand, win, stride, dilation, minRow, maxRow);
        }
        const uint32_t p0 = static_cast<uint32_t>(pi0 / static_cast<uint64_t>(win));
        const uint32_t i0 = static_cast<uint32_t>(pi0 % static_cast<uint64_t>(win));
        const uint32_t remInWin = win - i0;
        const bool useSpan = (cand >= 8U) || (cand == remTotal) || (cand >= remInWin) || (dilation == 1U);
        const uint32_t step = useSpan
            ? FallbackSpanStep(gmXPtr, gmOutPtr, gmIdxPtr, pi0, cand, minRow, maxRow, C, win, stride, dilation)
            : FallbackStridedStep(gmXPtr, gmOutPtr, gmIdxPtr, pi0, remTotal, remInWin, C, p0, i0, stride, dilation);
        pi0 += static_cast<uint64_t>(step);
    }
}

}  // namespace NsSlidingWindowGather

#endif  // SWG_FALLBACK_H
