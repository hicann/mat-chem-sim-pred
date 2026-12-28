/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "swg_common.h"

namespace sliding_v2 {

#if !defined(__DAV_C220_CUBE__)

static __aicore__ __attribute__((always_inline)) inline void SeedArange16AndStage1(
    uint32_t dstOff, uint32_t base, uint32_t step)
{
    __ubuf__ uint64_t* p64 = UbPtr<uint64_t>(dstOff);
    uint32_t v0  = base;
    uint32_t v1  = v0  + step;
    uint32_t v2  = v1  + step;
    uint32_t v3  = v2  + step;
    uint32_t v4  = v3  + step;
    uint32_t v5  = v4  + step;
    uint32_t v6  = v5  + step;
    uint32_t v7  = v6  + step;
    uint32_t v8  = v7  + step;
    uint32_t v9  = v8  + step;
    uint32_t v10 = v9  + step;
    uint32_t v11 = v10 + step;
    uint32_t v12 = v11 + step;
    uint32_t v13 = v12 + step;
    uint32_t v14 = v13 + step;
    uint32_t v15 = v14 + step;
    p64[0] = static_cast<uint64_t>(v0)  | (static_cast<uint64_t>(v1)  << 32);
    p64[1] = static_cast<uint64_t>(v2)  | (static_cast<uint64_t>(v3)  << 32);
    p64[2] = static_cast<uint64_t>(v4)  | (static_cast<uint64_t>(v5)  << 32);
    p64[3] = static_cast<uint64_t>(v6)  | (static_cast<uint64_t>(v7)  << 32);
    p64[4] = static_cast<uint64_t>(v8)  | (static_cast<uint64_t>(v9)  << 32);
    p64[5] = static_cast<uint64_t>(v10) | (static_cast<uint64_t>(v11) << 32);
    p64[6] = static_cast<uint64_t>(v12) | (static_cast<uint64_t>(v13) << 32);
    p64[7] = static_cast<uint64_t>(v14) | (static_cast<uint64_t>(v15) << 32);
    set_flag(PIPE_S, PIPE_V, EVENT_ID5);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);

    __ubuf__ int32_t* dst = UbPtr<int32_t>(dstOff);
    int32_t s16 = static_cast<int32_t>(step << 4);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(dst + 16u, dst, s16,              1, 1, 1, 8, 8);
    vadds(dst + 32u, dst, s16 << 1,         1, 1, 1, 8, 8);
    vadds(dst + 48u, dst, s16 + (s16 << 1), 1, 1, 1, 8, 8);
}

static __aicore__ __attribute__((always_inline)) inline void ExpandArangeStage2(
    __ubuf__ int32_t* dst, uint32_t step, uint32_t padN)
{
    set_vector_mask(0ULL, ~0ULL);
    int32_t s64 = static_cast<int32_t>(step << 6);
    if (padN >= 512u) {
        int32_t s128 = s64 << 1;
        int32_t s256 = s64 << 2;
        vadds(dst + 64u,  dst, s64,               1, 1, 1, 8, 8);
        vadds(dst + 128u, dst, s128,              1, 1, 1, 8, 8);
        vadds(dst + 192u, dst, s128 + s64,        1, 1, 1, 8, 8);
        vadds(dst + 256u, dst, s256,              1, 1, 1, 8, 8);
        vadds(dst + 320u, dst, s256 + s64,        1, 1, 1, 8, 8);
        vadds(dst + 384u, dst, s256 + s128,       1, 1, 1, 8, 8);
        vadds(dst + 448u, dst, s256 + s128 + s64, 1, 1, 1, 8, 8);
        return;
    }
    int32_t delta = s64;
    for (uint32_t off = 64u; off < padN; off += 64u) {
        vadds(dst + off, dst, delta, 1, 1, 1, 8, 8);
        delta += s64;
    }
}

static __aicore__ __attribute__((always_inline)) inline void ExpandArangeStage3Full(
    __ubuf__ int32_t* dst, int32_t s512)
{
    int32_t s1024 = s512 << 1;
    int32_t s2048 = s512 << 2;
    vadds(dst + 512u,  dst, s512,                8, 1, 1, 8, 8);
    vadds(dst + 1024u, dst, s1024,               8, 1, 1, 8, 8);
    vadds(dst + 1536u, dst, s1024 + s512,        8, 1, 1, 8, 8);
    vadds(dst + 2048u, dst, s2048,               8, 1, 1, 8, 8);
    vadds(dst + 2560u, dst, s2048 + s512,        8, 1, 1, 8, 8);
    vadds(dst + 3072u, dst, s2048 + s1024,       8, 1, 1, 8, 8);
    vadds(dst + 3584u, dst, s2048 + s1024 + s512, 8, 1, 1, 8, 8);
}

static __aicore__ __attribute__((always_inline)) inline void ExpandArangeStage3Small(
    __ubuf__ int32_t* dst, int32_t s512, uint32_t padN)
{
    int32_t delta = s512;
    for (uint32_t off = 512u; off < padN; off += 512u) {
        uint32_t take = padN - off;
        if (take > 512u) {
            take = 512u;
        }
        vadds(dst + off, dst, delta, static_cast<uint8_t>(take >> 6), 1, 1, 8, 8);
        delta += s512;
    }
}

static __aicore__ __attribute__((always_inline)) inline void ExpandArange4096Tail(
    __ubuf__ int32_t* dst, int32_t s512, uint32_t padN)
{
    if (padN <= 4096u) {
        return;
    }
    int32_t s4096 = s512 << 3;
    uint32_t rem = padN - 4096u;
    uint32_t take0 = (rem > 512u) ? 512u : rem;
    vadds(dst + 4096u, dst, s4096, static_cast<uint8_t>(take0 >> 6), 1, 1, 8, 8);
    if (rem > 512u) {
        vadds(dst + 4608u, dst, s4096 + s512, static_cast<uint8_t>((rem - 512u) >> 6), 1, 1, 8, 8);
    }
}

static __aicore__ __attribute__((always_inline)) inline void ExpandArangeStage4(
    __ubuf__ int32_t* dst, uint32_t step, uint32_t padN)
{
    int32_t s4096 = static_cast<int32_t>(step << 12);
    int32_t delta = s4096;
    for (uint32_t off = 4096u; off < padN; off += 4096u) {
        uint32_t take = padN - off;
        if (take > 4096u) {
            take = 4096u;
        }
        vadds(dst + off, dst, delta, static_cast<uint8_t>(take >> 6), 1, 1, 8, 8);
        delta += s4096;
    }
}

// Radix-8 pure-`vadds` BuildArangeI32: ZERO vector_dup, ZERO UB_CONST!
static __aicore__ __attribute__((always_inline)) inline void BuildArangeI32(
    uint32_t dstOff, uint32_t base, uint32_t step, uint32_t padN, bool finalBarrier = true)
{
    SeedArange16AndStage1(dstOff, base, step);
    if (padN <= 64u) {
        if (finalBarrier) {
            pipe_barrier(PIPE_V);
        }
        set_vector_mask(0ULL, ~0ULL);
        return;
    }
    pipe_barrier(PIPE_V);

    __ubuf__ int32_t* dst = UbPtr<int32_t>(dstOff);
    ExpandArangeStage2(dst, step, padN);
    if (padN <= 512u) {
        if (finalBarrier) {
            pipe_barrier(PIPE_V);
        }
        return;
    }
    pipe_barrier(PIPE_V);

    int32_t s512 = static_cast<int32_t>(step << 9);
    if (padN < 4096u) {
        ExpandArangeStage3Small(dst, s512, padN);
        if (finalBarrier) {
            pipe_barrier(PIPE_V);
        }
        return;
    }
    ExpandArangeStage3Full(dst, s512);
    if (padN <= 5120u) {
        ExpandArange4096Tail(dst, s512, padN);
        if (finalBarrier) {
            pipe_barrier(PIPE_V);
        }
        return;
    }
    pipe_barrier(PIPE_V);
    ExpandArangeStage4(dst, step, padN);
    if (finalBarrier) {
        pipe_barrier(PIPE_V);
    }
}

static __aicore__ __attribute__((always_inline)) inline void FillArangeFromPat(
    uint32_t dstOff, uint32_t patOff, uint32_t patLen, uint32_t base, uint32_t cnt)
{
    __ubuf__ int32_t* dst = UbPtr<int32_t>(dstOff);
    __ubuf__ int32_t* pat = UbPtr<int32_t>(patOff);
    set_vector_mask(0ULL, ~0ULL);
    uint32_t done = 0u;
    while (done < cnt) {
        uint32_t take = cnt - done;
        if (take > patLen) {
            take = patLen;
        }
        VaddsI32Full(dst + done, pat, static_cast<int32_t>(base + done), take);
        done += take;
    }
}

static __aicore__ __attribute__((always_inline)) inline void DoublingFillWindowsIdx(
    __ubuf__ int32_t* dst, uint32_t W, uint32_t S, uint32_t K)
{
    uint32_t curK = 1u;
    while (curK < K) {
        uint32_t addK = K - curK;
        if (addK > curK) {
            addK = curK;
        }
        VaddsI32Exact(dst + curK * W, dst, static_cast<int32_t>(curK * S), addK * W);
        curK += addK;
    }
    set_vector_mask(0ULL, ~0ULL);
}

static __aicore__ __attribute__((always_inline)) inline void FillWindowsIdx(
    uint32_t dstOff, uint32_t patOff, uint32_t W, uint32_t S, uint32_t pStart, uint32_t K)
{
    __ubuf__ int32_t* dst = UbPtr<int32_t>(dstOff);
    __ubuf__ int32_t* pat = UbPtr<int32_t>(patOff);
    int32_t base0 = static_cast<int32_t>(pStart * S);

    if ((W & 63u) == 0u) {
        set_vector_mask(0ULL, ~0ULL);
        uint8_t reps = static_cast<uint8_t>(W >> 6);
        int32_t curB = base0;
        int32_t sI32 = static_cast<int32_t>(S);
        uint32_t off = 0u;
        for (uint32_t k = 0u; k < K; ++k) {
            vadds(dst + off, pat, curB, reps, 1, 1, 8, 8);
            curB += sI32;
            off += W;
        }
        return;
    }
    VaddsI32Exact(dst, pat, base0, W);
    DoublingFillWindowsIdx(dst, W, S, K);
}

static __aicore__ __attribute__((always_inline)) inline void VcopyPackSmallTail(
    __ubuf__ uint32_t* oPtr, __ubuf__ uint32_t* iPtr,
    uint32_t rem, uint32_t winBlk, uint32_t strideBlk)
{
    if (winBlk == 1u) {
        SetMaskU32Blocks(rem);
        vcopy(oPtr, iPtr, 1, 1, static_cast<uint8_t>(strideBlk), 0, 0);
        return;
    }
    uint32_t winU32 = winBlk << 3;
    uint32_t strideU32 = strideBlk << 3;
    SetMaskU32Blocks(winBlk);
    for (uint32_t k = 0u; k < rem; ++k) {
        vcopy(oPtr, iPtr, 1, 1, 1, 0, 0);
        oPtr += winU32;
        iPtr += strideU32;
    }
}

static __aicore__ __attribute__((always_inline)) inline void VcopyPackSmall(
    __ubuf__ uint32_t* outU32, __ubuf__ uint32_t* inU32,
    uint32_t K, uint32_t winBlk, uint32_t strideBlk)
{
    uint32_t winU32 = winBlk << 3;
    uint32_t strideU32 = strideBlk << 3;
    uint32_t done = 0u;
    while (done + 8u <= K) {
        uint32_t nFull = (K - done) >> 3;
        if (nFull > 255u) {
            nFull = 255u;
        }
        set_vector_mask(0ULL, ~0ULL);
        uint8_t dBlk = static_cast<uint8_t>(winBlk);
        uint8_t sBlk = static_cast<uint8_t>(strideBlk);
        uint8_t dRep = static_cast<uint8_t>(winBlk << 3);
        uint8_t sRep = static_cast<uint8_t>(strideBlk << 3);
        uint8_t rep8 = static_cast<uint8_t>(nFull);
        __ubuf__ uint32_t* oBase = outU32 + done * winU32;
        __ubuf__ uint32_t* iBase = inU32 + done * strideU32;
        for (uint32_t b = 0u; b < winBlk; ++b) {
            vcopy(oBase + (b << 3), iBase + (b << 3), rep8, dBlk, sBlk, dRep, sRep);
        }
        done += nFull << 3;
    }
    if (done < K) {
        VcopyPackSmallTail(outU32 + done * winU32, inU32 + done * strideU32, K - done, winBlk, strideBlk);
    }
    set_vector_mask(0ULL, ~0ULL);
}

static __aicore__ __attribute__((always_inline)) inline void VcopyPackMedium(
    __ubuf__ uint32_t* outU32, __ubuf__ uint32_t* inU32,
    uint32_t K, uint32_t winBlk, uint32_t strideBlk)
{
    uint32_t winU32 = winBlk << 3;
    uint32_t strideU32 = strideBlk << 3;
    SetMaskU32Blocks(winBlk);
    uint32_t done = 0u;
    uint8_t dRep = static_cast<uint8_t>(winBlk);
    uint8_t sRep = static_cast<uint8_t>(strideBlk);
    while (done < K) {
        uint32_t cur = K - done;
        if (cur > 255u) {
            cur = 255u;
        }
        vcopy(outU32 + done * winU32, inU32 + done * strideU32, static_cast<uint8_t>(cur), 1, 1, dRep, sRep);
        done += cur;
    }
    set_vector_mask(0ULL, ~0ULL);
}

static __aicore__ __attribute__((always_inline)) inline void VcopyPackLargeFull8(
    __ubuf__ uint32_t* oPtr, __ubuf__ uint32_t* iPtr,
    uint32_t K, uint32_t full8, uint32_t winU32, uint32_t strideU32)
{
    set_vector_mask(0ULL, ~0ULL);
    if (full8 <= 255u) {
        uint8_t rep8 = static_cast<uint8_t>(full8);
        for (uint32_t k = 0u; k < K; ++k) {
            vcopy(oPtr, iPtr, rep8, 1, 1, 8, 8);
            oPtr += winU32;
            iPtr += strideU32;
        }
        return;
    }
    for (uint32_t k = 0u; k < K; ++k) {
        uint32_t left = full8;
        uint32_t off = 0u;
        while (left > 0u) {
            uint32_t rep = (left > 255u) ? 255u : left;
            vcopy(oPtr + off, iPtr + off, static_cast<uint8_t>(rep), 1, 1, 8, 8);
            off += rep << 6;
            left -= rep;
        }
        oPtr += winU32;
        iPtr += strideU32;
    }
}

static __aicore__ __attribute__((always_inline)) inline void VcopyPackLarge(
    __ubuf__ uint32_t* outU32, __ubuf__ uint32_t* inU32,
    uint32_t K, uint32_t winBlk, uint32_t strideBlk)
{
    uint32_t winU32 = winBlk << 3;
    uint32_t strideU32 = strideBlk << 3;
    uint32_t full8 = winBlk >> 3;
    uint32_t remBlk = winBlk & 7u;
    if (full8 > 0u) {
        VcopyPackLargeFull8(outU32, inU32, K, full8, winU32, strideU32);
    }
    if (remBlk > 0u) {
        SetMaskU32Blocks(remBlk);
        uint32_t tailU32 = full8 << 6;
        __ubuf__ uint32_t* oPtr = outU32 + tailU32;
        __ubuf__ uint32_t* iPtr = inU32 + tailU32;
        for (uint32_t k = 0u; k < K; ++k) {
            vcopy(oPtr, iPtr, 1, 1, 1, 0, 0);
            oPtr += winU32;
            iPtr += strideU32;
        }
        set_vector_mask(0ULL, ~0ULL);
    }
}

static __aicore__ __attribute__((always_inline)) inline void VcopyPackWindows(
    __ubuf__ uint32_t* outU32, __ubuf__ uint32_t* inU32,
    uint32_t K, uint32_t winBlk, uint32_t strideBlk)
{
    if (winBlk <= 3u && strideBlk <= 31u) {
        VcopyPackSmall(outU32, inU32, K, winBlk, strideBlk);
        return;
    }
    if (winBlk <= 8u && strideBlk <= 255u) {
        VcopyPackMedium(outU32, inU32, K, winBlk, strideBlk);
        return;
    }
    VcopyPackLarge(outU32, inU32, K, winBlk, strideBlk);
}

static __aicore__ __attribute__((always_inline)) inline void SeedTinyIdx8(uint32_t ubIdx)
{
    __ubuf__ uint64_t* idx64 = UbPtr<uint64_t>(ubIdx);
    idx64[0] = 0ULL | (1ULL << 32);
    idx64[1] = 2ULL | (3ULL << 32);
    idx64[2] = 4ULL | (5ULL << 32);
    idx64[3] = 6ULL | (7ULL << 32);
    set_flag(PIPE_S, PIPE_V, EVENT_ID5);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
}

static __aicore__ __attribute__((always_inline)) inline void ExpandTinyIdxW8(
    uint32_t ubIdx, uint32_t P, uint32_t S)
{
    if (P <= 1u) {
        return;
    }
    __ubuf__ int32_t* idxI32 = UbPtr<int32_t>(ubIdx);
    int32_t sI32 = static_cast<int32_t>(S);
    set_vector_mask(0ULL, 0xFFULL);
    int32_t delta = sI32;
    for (uint32_t k = 1u; k < P && k < 8u; ++k) {
        vadds(idxI32 + (k << 3), idxI32, delta, 1, 1, 1, 8, 8);
        delta += sI32;
    }
    if (P <= 8u) {
        return;
    }
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, ~0ULL);
    int32_t s8 = sI32 << 3;
    delta = s8;
    for (uint32_t k = 8u; k < P && k < 64u; k += 8u) {
        vadds(idxI32 + (k << 3), idxI32, delta, 1, 1, 1, 8, 8);
        delta += s8;
    }
    if (P <= 64u) {
        return;
    }
    pipe_barrier(PIPE_V);
    int32_t s64 = sI32 << 6;
    delta = s64;
    for (uint32_t k = 64u; k < P; k += 64u) {
        uint32_t take = P - k;
        if (take > 64u) {
            take = 64u;
        }
        vadds(idxI32 + (k << 3), idxI32, delta, static_cast<uint8_t>((take + 7u) >> 3), 1, 1, 8, 8);
        delta += s64;
    }
}

#endif

}  // namespace sliding_v2
