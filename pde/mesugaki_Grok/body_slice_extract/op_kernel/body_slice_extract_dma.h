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

#include "body_slice_extract_common.h"

namespace body_v6 {

#if !defined(BODY_CPU_MODE) && !defined(__DAV_C220_CUBE__)

#define BODY_SET_FLAG01(p1, p2, sl) do { if ((sl) == 0u) set_flag(p1, p2, EVENT_ID0); else set_flag(p1, p2, EVENT_ID1); } while (0)
#define BODY_WAIT_FLAG01(p1, p2, sl) do { if ((sl) == 0u) wait_flag(p1, p2, EVENT_ID0); else wait_flag(p1, p2, EVENT_ID1); } while (0)
#define BODY_SET_FLAG_SLOT(p1, p2, S) do { if constexpr ((S) == 0u) set_flag(p1, p2, EVENT_ID0); else set_flag(p1, p2, EVENT_ID1); } while (0)
#define BODY_WAIT_FLAG_SLOT(p1, p2, S) do { if constexpr ((S) == 0u) wait_flag(p1, p2, EVENT_ID0); else wait_flag(p1, p2, EVENT_ID1); } while (0)

static __aicore__ __attribute__((always_inline)) inline void InitV23Flags()
{
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

static __aicore__ __attribute__((always_inline)) inline void DrainV23Flags()
{
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

static __aicore__ __attribute__((always_inline)) inline void InitMte23Flags()
{
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
}

static __aicore__ __attribute__((always_inline)) inline void DrainMte23Flags()
{
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
}

static __aicore__ __attribute__((always_inline)) inline GM_ADDR ApplyOutCacheHint(GM_ADDR y, uint32_t flags)
{
    if (__builtin_expect((flags & 4u) != 0u, 0)) {
        y = AscendC::L2CacheAlter<uint8_t, AscendC::CacheRwMode::WRITE>(
            y, AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
    return y;
}

static __aicore__ __attribute__((always_inline)) inline void LoadMetaFast32(
    uint32_t ubSt, uint32_t ubStep, GM_ADDR starts, GM_ADDR steps, uint32_t B)
{
    uint16_t mBlks = static_cast<uint16_t>((B * 12u + 31u) >> 5);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ int32_t*>(ubSt),
                    reinterpret_cast<__gm__ int32_t*>(starts), 0, 1, mBlks, 0, 0);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ int32_t*>(ubStep),
                    reinterpret_cast<__gm__ int32_t*>(steps), 0, 1, mBlks, 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void LoadMetaNat32(
    uint32_t ubSt, uint32_t ubStep, GM_ADDR starts, GM_ADDR steps, uint32_t B)
{
    uint32_t metaBytes = B * 12u;
    if (__builtin_expect(((reinterpret_cast<uint64_t>(starts) | reinterpret_cast<uint64_t>(steps)) & 31ULL) == 0ULL, 1)) {
        uint16_t mBlks = static_cast<uint16_t>((metaBytes + 31u) >> 5);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ int32_t*>(ubSt),
                        reinterpret_cast<__gm__ int32_t*>(starts), 0, 1, mBlks, 0, 0);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ int32_t*>(ubStep),
                        reinterpret_cast<__gm__ int32_t*>(steps), 0, 1, mBlks, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ int32_t*>(ubSt),
                                  reinterpret_cast<__gm__ int32_t*>(starts), 0, 1, metaBytes, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ int32_t*>(ubStep),
                                  reinterpret_cast<__gm__ int32_t*>(steps), 0, 1, metaBytes, 0, 0, 0, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void CopyGmToUb1D(
    uint32_t ubOff, __gm__ const uint8_t* src, uint32_t bytes, uint32_t elemBytes)
{
    __ubuf__ uint8_t* dst = reinterpret_cast<__ubuf__ uint8_t*>(ubOff);
    __gm__ uint8_t* s = const_cast<__gm__ uint8_t*>(src);
    if (((reinterpret_cast<uint64_t>(s) | static_cast<uint64_t>(bytes)) & 31ULL) == 0ULL) {
        copy_gm_to_ubuf(dst, s, 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else if (elemBytes == 4u) {
        copy_gm_to_ubuf_align_b32(dst, s, 0, 1, bytes, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b16(dst, s, 0, 1, bytes, 0, 0, 0, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void CopyUbToGm1D(
    __gm__ uint8_t* dst, uint32_t ubOff, uint32_t bytes, uint32_t elemBytes)
{
    __ubuf__ uint8_t* s = reinterpret_cast<__ubuf__ uint8_t*>(ubOff);
    if (((reinterpret_cast<uint64_t>(dst) | static_cast<uint64_t>(bytes)) & 31ULL) == 0ULL) {
        copy_ubuf_to_gm(dst, s, 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else if (elemBytes == 4u) {
        copy_ubuf_to_gm_align_b32(dst, s, 0, 1, bytes, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b16(dst, s, 0, 1, bytes, 0, 0, 0, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void CopyGmToUb1DF32(
    uint32_t ubOff, __gm__ const uint8_t* src, uint32_t bytes)
{
    __ubuf__ uint8_t* dst = reinterpret_cast<__ubuf__ uint8_t*>(ubOff);
    __gm__ uint8_t* s = const_cast<__gm__ uint8_t*>(src);
    if (((reinterpret_cast<uint64_t>(s) | static_cast<uint64_t>(bytes)) & 31ULL) == 0ULL) {
        copy_gm_to_ubuf(dst, s, 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(dst, s, 0, 1, bytes, 0, 0, 0, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void CopyUbToGm1DF32(
    __gm__ uint8_t* dst, uint32_t ubOff, uint32_t bytes)
{
    __ubuf__ uint8_t* s = reinterpret_cast<__ubuf__ uint8_t*>(ubOff);
    if (((reinterpret_cast<uint64_t>(dst) | static_cast<uint64_t>(bytes)) & 31ULL) == 0ULL) {
        copy_ubuf_to_gm(dst, s, 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(dst, s, 0, 1, bytes, 0, 0, 0, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void CopyGmToUbAlign2D(
    uint32_t ubOff, __gm__ const uint8_t* src,
    uint16_t nBurst, uint32_t lenBytes, uint32_t srcGapBytes, uint32_t elemBytes)
{
    __ubuf__ uint8_t* dst = reinterpret_cast<__ubuf__ uint8_t*>(ubOff);
    __gm__ uint8_t* s = const_cast<__gm__ uint8_t*>(src);
    if (elemBytes == 4u) {
        copy_gm_to_ubuf_align_b32(dst, s, 0, nBurst, lenBytes, 0, 0, srcGapBytes, 0);
    } else {
        copy_gm_to_ubuf_align_b16(dst, s, 0, nBurst, lenBytes, 0, 0, srcGapBytes, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void CopyUbToGmAlign2D(
    __gm__ uint8_t* dst, uint32_t ubOff,
    uint16_t nBurst, uint32_t lenBytes, uint32_t dstGapBytes, uint32_t elemBytes)
{
    __ubuf__ uint8_t* s = reinterpret_cast<__ubuf__ uint8_t*>(ubOff);
    if (elemBytes == 4u) {
        copy_ubuf_to_gm_align_b32(dst, s, 0, nBurst, lenBytes, 0, 0, 0, dstGapBytes);
    } else {
        copy_ubuf_to_gm_align_b16(dst, s, 0, nBurst, lenBytes, 0, 0, 0, dstGapBytes);
    }
}

static __aicore__ __attribute__((always_inline)) inline void FillUbPadExact(
    uint32_t ubOff, uint32_t alignedBytes, uint32_t padWord)
{
    uint32_t nWords = alignedBytes >> 2;
    int32_t word = static_cast<int32_t>(padWord);
    uint32_t fullReps = nWords >> 6;
    uint32_t remWords = nWords & 63u;
    uint32_t curOff = ubOff;
    if (fullReps > 0u) {
        set_vector_mask(~0ULL, ~0ULL);
        while (fullReps > 0u) {
            uint32_t r = (fullReps > 255u) ? 255u : fullReps;
            vector_dup(reinterpret_cast<__ubuf__ int32_t*>(curOff), word, static_cast<uint8_t>(r), 1, 1, 8, 8);
            curOff += r * 256u;
            fullReps -= r;
        }
    }
    if (remWords > 0u) {
        set_vector_mask(0ULL, (1ULL << remWords) - 1ULL);
        vector_dup(reinterpret_cast<__ubuf__ int32_t*>(curOff), word, 1, 1, 1, 8, 8);
        set_vector_mask(~0ULL, ~0ULL);
    }
}

static __aicore__ __attribute__((always_inline)) inline void GatherRowF32(
    uint32_t dstOff, uint32_t mapOff, uint32_t spanBase, uint32_t width)
{
    uint32_t full = width >> 6;
    uint32_t tail = width & 63u;
    if (full > 0u) {
        set_vector_mask(~0ULL, ~0ULL);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(dstOff),
                reinterpret_cast<__ubuf__ uint32_t*>(mapOff),
                spanBase, 8, static_cast<uint8_t>(full));
    }
    if (tail > 0u) {
        set_vector_mask(0ULL, (1ULL << tail) - 1ULL);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(dstOff + (full << 8)),
                reinterpret_cast<__ubuf__ uint32_t*>(mapOff + (full << 8)),
                spanBase, 8, 1);
        set_vector_mask(~0ULL, ~0ULL);
    }
}

static __aicore__ __attribute__((always_inline)) inline void GatherRowF16(
    uint32_t dstOff, uint32_t mapOff, uint32_t spanBase, uint32_t width)
{
    uint32_t full = width >> 7;
    uint32_t tail = width & 127u;
    if (full > 0u) {
        set_vector_mask(~0ULL, ~0ULL);
        vgather(reinterpret_cast<__ubuf__ uint16_t*>(dstOff),
                reinterpret_cast<__ubuf__ uint32_t*>(mapOff),
                spanBase, 8, static_cast<uint8_t>(full));
    }
    if (tail > 0u) {
        if (tail > 64u) {
            set_vector_mask((1ULL << (tail - 64u)) - 1ULL, ~0ULL);
        } else if (tail == 64u) {
            set_vector_mask(0ULL, ~0ULL);
        } else {
            set_vector_mask(0ULL, (1ULL << tail) - 1ULL);
        }
        vgather(reinterpret_cast<__ubuf__ uint16_t*>(dstOff + (full << 8)),
                reinterpret_cast<__ubuf__ uint32_t*>(mapOff + (full << 9)),
                spanBase, 8, 1);
        set_vector_mask(~0ULL, ~0ULL);
    }
}

static __aicore__ __attribute__((always_inline)) inline void GatherRow(
    uint32_t dstOff, uint32_t mapOff, uint32_t spanBase, uint32_t width, uint32_t elemBytes)
{
    if (elemBytes == 4u) {
        GatherRowF32(dstOff, mapOff, spanBase, width);
    } else {
        GatherRowF16(dstOff, mapOff, spanBase, width);
    }
}

static __aicore__ __attribute__((always_inline)) inline void ComputeVorMask16(
    uint32_t bytes, uint64_t& mHi, uint64_t& mLo)
{
    mHi = 0ULL;
    mLo = ~0ULL;
    uint32_t lanes16 = bytes >> 1;
    if (lanes16 == 128u) {
        mHi = ~0ULL;
    } else if (lanes16 > 64u) {
        mHi = (1ULL << (lanes16 - 64u)) - 1ULL;
    } else if (lanes16 < 64u) {
        mLo = (1ULL << lanes16) - 1ULL;
    }
}

template <bool ResetMask = false>
static __aicore__ __attribute__((always_inline)) inline void RunVreduceV2Count(
    uint32_t ubOut, uint32_t ubIn, uint32_t ubMask, uint64_t inElems, uint32_t elemBytes)
{
    set_mask_count();
    set_vector_mask(0ULL, inElems);
    if (elemBytes == 4u) {
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ubOut),
                  reinterpret_cast<__ubuf__ uint32_t*>(ubIn),
                  reinterpret_cast<__ubuf__ uint32_t*>(ubMask), 1, 1, 0, 8, 0);
    } else {
        vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(ubOut),
                  reinterpret_cast<__ubuf__ uint16_t*>(ubIn),
                  reinterpret_cast<__ubuf__ uint16_t*>(ubMask), 1, 1, 0, 8, 0);
    }
    set_mask_norm();
    if constexpr (ResetMask) {
        set_vector_mask(~0ULL, ~0ULL);
    }
}

static __aicore__ __attribute__((always_inline)) inline void CopyRangePingPongAligned(
    __gm__ uint8_t* dstBase, __gm__ const uint8_t* srcBase,
    uint64_t totalBytes, uint32_t slotBytes, uint32_t& slot)
{
    if (totalBytes == 0ULL) {
        return;
    }
    constexpr uint32_t UB_S0 = 0u;
    constexpr uint32_t UB_S1 = 92160u;
    uint32_t curSlot = slot;
    uint64_t off = 0ULL;
    uint32_t curLen = (totalBytes < slotBytes) ? static_cast<uint32_t>(totalBytes) : slotBytes;

    BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_MTE2, curSlot);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>((curSlot == 0u) ? UB_S0 : UB_S1),
                    const_cast<__gm__ uint8_t*>(srcBase), 0, 1, static_cast<uint16_t>(curLen >> 5), 0, 0);
    BODY_SET_FLAG01(PIPE_MTE2, PIPE_MTE3, curSlot);

#pragma clang loop unroll(disable)
    while (off < totalBytes) {
        uint64_t nextOff = off + curLen;
        uint32_t nextLen = 0u;
        uint32_t nextSlot = curSlot ^ 1u;
        if (nextOff < totalBytes) {
            nextLen = (totalBytes - nextOff < slotBytes) ? static_cast<uint32_t>(totalBytes - nextOff) : slotBytes;
            BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_MTE2, nextSlot);
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>((nextSlot == 0u) ? UB_S0 : UB_S1),
                            const_cast<__gm__ uint8_t*>(srcBase + nextOff), 0, 1, static_cast<uint16_t>(nextLen >> 5), 0, 0);
            BODY_SET_FLAG01(PIPE_MTE2, PIPE_MTE3, nextSlot);
        }
        BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_MTE3, curSlot);
        copy_ubuf_to_gm(dstBase + off, reinterpret_cast<__ubuf__ uint8_t*>((curSlot == 0u) ? UB_S0 : UB_S1),
                        0, 1, static_cast<uint16_t>(curLen >> 5), 0, 0);
        BODY_SET_FLAG01(PIPE_MTE3, PIPE_MTE2, curSlot);
        off = nextOff;
        curLen = nextLen;
        curSlot = nextSlot;
    }
    slot = curSlot;
}

static __aicore__ __attribute__((always_inline)) inline void CopyRangePingPong(
    __gm__ uint8_t* dstBase, __gm__ const uint8_t* srcBase,
    uint64_t totalBytes, uint32_t elemBytes, uint32_t slotBytes, uint32_t& slot)
{
    constexpr uint32_t UB_S0 = 0u;
    constexpr uint32_t UB_S1 = 92160u;
    uint64_t off = 0ULL;
#pragma clang loop unroll(disable)
    while (off < totalBytes) {
        uint32_t len = (totalBytes - off < slotBytes)
            ? static_cast<uint32_t>(totalBytes - off) : slotBytes;
        uint32_t ub = (slot == 0u) ? UB_S0 : UB_S1;
        BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_MTE2, slot);
        CopyGmToUb1D(ub, srcBase + off, len, elemBytes);
        BODY_SET_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
        BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
        CopyUbToGm1D(dstBase + off, ub, len, elemBytes);
        BODY_SET_FLAG01(PIPE_MTE3, PIPE_MTE2, slot);
        slot ^= 1u;
        off += len;
    }
}

#endif // !BODY_CPU_MODE && !__DAV_C220_CUBE__

} // namespace body_v6
