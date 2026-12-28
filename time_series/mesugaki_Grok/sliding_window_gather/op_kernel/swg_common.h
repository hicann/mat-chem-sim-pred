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

#include <cstdint>
#include "kernel_operator.h"

namespace sliding_v2 {

#if !defined(__DAV_C220_CUBE__)

struct SwgCoreRange {
    uint32_t start;
    uint32_t count;
};

static __aicore__ __attribute__((always_inline)) inline uint32_t Align32(uint32_t x)
{
    return (x + 31u) & ~31u;
}

static __aicore__ __attribute__((always_inline)) inline uint32_t Align64(uint32_t x)
{
    return (x + 63u) & ~63u;
}

template <typename T>
static __aicore__ __attribute__((always_inline)) inline __ubuf__ T* UbPtr(uint32_t off)
{
    return reinterpret_cast<__ubuf__ T*>(static_cast<uint64_t>(off));
}

static __aicore__ __attribute__((always_inline)) inline void ApplyL2CacheHint(
    GM_ADDR& x, GM_ADDR& out, GM_ADDR& index, uint32_t cacheMode)
{
    (void)x;
    if (cacheMode != 0u) {
        out = AscendC::L2CacheAlter<uint8_t, AscendC::CacheRwMode::WRITE>(
            out, AscendC::CacheMode::CACHE_MODE_DISABLE);
        index = AscendC::L2CacheAlter<uint8_t, AscendC::CacheRwMode::WRITE>(
            index, AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
}

static __aicore__ __attribute__((always_inline)) inline float U32ToF32(uint32_t v)
{
    return static_cast<float>(static_cast<int32_t>(v));
}

static __aicore__ __attribute__((always_inline)) inline void LoadContigB32(
    __ubuf__ void* dst, __gm__ const void* src, uint32_t bytes)
{
    uint64_t s = reinterpret_cast<uint64_t>(src);
    __gm__ void* sp = const_cast<__gm__ void*>(src);
    if (((s | static_cast<uint64_t>(bytes)) & 31ULL) == 0ULL) {
        copy_gm_to_ubuf(dst, sp, 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(dst, sp, 0, 1, bytes, 0, 0, 0, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void StoreContigB32(
    __gm__ void* dst, __ubuf__ const void* src, uint32_t bytes)
{
    uint64_t d = reinterpret_cast<uint64_t>(dst);
    __ubuf__ void* sp = const_cast<__ubuf__ void*>(src);
    if (((d | static_cast<uint64_t>(bytes)) & 31ULL) == 0ULL) {
        copy_ubuf_to_gm(dst, sp, 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(dst, sp, 0, 1, bytes, 0, 0, 0, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void LoadAlignedFlag(
    __ubuf__ void* dst, __gm__ const void* src, uint32_t bytes, bool aligned32)
{
    __gm__ void* sp = const_cast<__gm__ void*>(src);
    if (aligned32) {
        copy_gm_to_ubuf(dst, sp, 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(dst, sp, 0, 1, bytes, 0, 0, 0, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void StoreAlignedFlag(
    __gm__ void* dst, __ubuf__ const void* src, uint32_t bytes, bool aligned32)
{
    __ubuf__ void* sp = const_cast<__ubuf__ void*>(src);
    if (aligned32) {
        copy_ubuf_to_gm(dst, sp, 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(dst, sp, 0, 1, bytes, 0, 0, 0, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void StoreIdxAlignedOrContig(
    __gm__ void* dst, __ubuf__ const void* src, uint32_t bytes, bool aligned32)
{
    if (aligned32) {
        copy_ubuf_to_gm(dst, const_cast<__ubuf__ void*>(src), 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        StoreContigB32(dst, src, bytes);
    }
}

static __aicore__ __attribute__((always_inline)) inline void SetMaskU32Blocks(uint32_t nblk)
{
    if (nblk >= 8u) {
        set_vector_mask(0ULL, ~0ULL);
    } else {
        set_vector_mask(0ULL, (1ULL << (nblk << 3)) - 1ULL);
    }
}

static __aicore__ __attribute__((always_inline)) inline void VaddsI32Full(
    __ubuf__ int32_t* dst, __ubuf__ int32_t* src, int32_t val, uint32_t elems)
{
    uint32_t totalRep = (elems + 63u) >> 6;
    if (totalRep <= 255u) {
        vadds(dst, src, val, static_cast<uint8_t>(totalRep), 1, 1, 8, 8);
        return;
    }
    uint32_t off = 0u;
    while (totalRep > 0u) {
        uint32_t rep = (totalRep > 255u) ? 255u : totalRep;
        vadds(dst + off, src + off, val, static_cast<uint8_t>(rep), 1, 1, 8, 8);
        off += rep << 6;
        totalRep -= rep;
    }
}

static __aicore__ __attribute__((always_inline)) inline void VaddsI32Exact(
    __ubuf__ int32_t* dst, __ubuf__ int32_t* src, int32_t val, uint32_t elems)
{
    uint32_t full64 = elems >> 6;
    uint32_t rem = elems & 63u;
    if (full64 > 0u) {
        set_vector_mask(0ULL, ~0ULL);
        uint32_t off = 0u;
        uint32_t left = full64;
        while (left > 0u) {
            uint32_t rep = (left > 255u) ? 255u : left;
            vadds(dst + off, src + off, val, static_cast<uint8_t>(rep), 1, 1, 8, 8);
            off += rep << 6;
            left -= rep;
        }
    }
    if (rem > 0u) {
        uint32_t off = full64 << 6;
        set_vector_mask(0ULL, (1ULL << rem) - 1ULL);
        vadds(dst + off, src + off, val, 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void ZeroTailU32(
    uint32_t ubOff, uint32_t n, uint32_t padN)
{
    if (n >= padN) {
        return;
    }
    if ((n & 7u) == 0u) {
        set_vector_mask(0ULL, (1ULL << (padN - n)) - 1ULL);
        vector_dup(UbPtr<int32_t>(ubOff) + n, 0, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, ~0ULL);
        return;
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
    __ubuf__ uint32_t* p = UbPtr<uint32_t>(ubOff);
    for (uint32_t i = n; i < padN; ++i) {
        p[i] = 0u;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID5);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
}

static __aicore__ __attribute__((always_inline)) inline SwgCoreRange ComputeCorePartition(
    uint32_t base, uint32_t rem)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    SwgCoreRange r;
    r.start = cid * base + ((cid < rem) ? cid : rem);
    r.count = base + ((cid < rem) ? 1u : 0u);
    return r;
}

static __aicore__ __attribute__((always_inline)) inline bool PrepareCoreWindowJob(
    GM_ADDR& x, GM_ADDR& out, GM_ADDR& index,
    uint32_t pBase, uint32_t pRem, uint32_t cacheMode, SwgCoreRange& range)
{
    set_mask_norm();
    range = ComputeCorePartition(pBase, pRem);
    if (range.count == 0u) {
        return false;
    }
    ApplyL2CacheHint(x, out, index, cacheMode);
    return true;
}

static __aicore__ __attribute__((always_inline)) inline SwgCoreRange ComputeClampedUnitRange(
    uint32_t totalPts, uint32_t unitPts, uint32_t uBase, uint32_t uRem)
{
    SwgCoreRange u = ComputeCorePartition(uBase, uRem);
    SwgCoreRange r = {0u, 0u};
    if (u.count == 0u) {
        return r;
    }
    uint32_t pStart = u.start * unitPts;
    if (pStart >= totalPts) {
        return r;
    }
    uint32_t pEnd = pStart + u.count * unitPts;
    if (pEnd > totalPts) {
        pEnd = totalPts;
    }
    r.start = pStart;
    r.count = pEnd - pStart;
    return r;
}

static __aicore__ __attribute__((always_inline)) inline void VgatherChunksAndSync(
    uint32_t ubOut, uint32_t ubMap, uint32_t ubX, uint32_t totalOut)
{
    uint32_t full64 = totalOut >> 6;
    uint32_t rem64 = totalOut & 63u;
    if (full64 > 0u) {
        set_vector_mask(0ULL, ~0ULL);
        vgather(UbPtr<uint32_t>(ubOut), UbPtr<uint32_t>(ubMap), ubX, 8u, static_cast<uint8_t>(full64));
    }
    if (rem64 > 0u) {
        set_vector_mask(0ULL, (1ULL << rem64) - 1ULL);
        vgather(UbPtr<uint32_t>(ubOut) + (full64 << 6), UbPtr<uint32_t>(ubMap) + (full64 << 6), ubX, 8u, 1);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
}

static __aicore__ __attribute__((always_inline)) inline void SetMte2ToMte3(uint32_t ev)
{
    switch (ev) {
        case 0u: set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0); break;
        case 1u: set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1); break;
        case 2u: set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2); break;
        case 3u: set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3); break;
        case 4u: set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4); break;
        default: set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID5); break;
    }
}

static __aicore__ __attribute__((always_inline)) inline void WaitMte2ToMte3(uint32_t ev)
{
    switch (ev) {
        case 0u: wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0); break;
        case 1u: wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1); break;
        case 2u: wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2); break;
        case 3u: wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3); break;
        case 4u: wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4); break;
        default: wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID5); break;
    }
}

static __aicore__ __attribute__((always_inline)) inline void SetMte3ToMte2(uint32_t ev)
{
    switch (ev) {
        case 0u: set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0); break;
        case 1u: set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1); break;
        case 2u: set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2); break;
        case 3u: set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3); break;
        case 4u: set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4); break;
        default: set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5); break;
    }
}

static __aicore__ __attribute__((always_inline)) inline void WaitMte3ToMte2(uint32_t ev)
{
    switch (ev) {
        case 0u: wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0); break;
        case 1u: wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1); break;
        case 2u: wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2); break;
        case 3u: wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3); break;
        case 4u: wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4); break;
        default: wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5); break;
    }
}

#endif

}  // namespace sliding_v2
