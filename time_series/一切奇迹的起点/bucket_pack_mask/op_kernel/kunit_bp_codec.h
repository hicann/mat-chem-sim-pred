/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef QIJI_BP_KUNIT_CODEC_H
#define QIJI_BP_KUNIT_CODEC_H

#include "kunit_bp_types.h"

namespace qiji_bp_dev {

struct BpMaskCodec {
    __aicore__ __attribute__((always_inline)) static uint64_t ByteExpand(uint64_t v8)
    {
        uint64_t x = (v8 * 0x0101010101010101ULL) & 0x8040201008040201ULL;
        x = (x + 0x7F7F7F7F7F7F7F7FULL) >> 7;
        return x & 0x0101010101010101ULL;
    }

#ifdef __DAV_C220_VEC__
    __aicore__ __attribute__((always_inline)) static void StoreMask32(
        __ubuf__ uint64_t* dst, uint64_t bits)
    {
        dst[0] = ByteExpand(bits & 0xFFu);
        dst[1] = ByteExpand((bits >> 8) & 0xFFu);
        dst[2] = ByteExpand((bits >> 16) & 0xFFu);
        dst[3] = ByteExpand((bits >> 24) & 0xFFu);
    }

    __aicore__ __attribute__((always_inline)) static void StoreMask64(
        __ubuf__ uint64_t* dst, uint64_t bits)
    {
        StoreMask32(dst, bits);
        StoreMask32(dst + 4, bits >> 32);
    }

    __aicore__ __attribute__((always_inline)) static void FillOnesFast(
        __ubuf__ uint64_t* dst, int32_t nbytes)
    {
        constexpr uint64_t kOnes = 0x0101010101010101ULL;
        dst[0] = kOnes;
        dst[1] = kOnes;
        if (nbytes > 16) {
            dst[2] = kOnes;
            dst[3] = kOnes;
            if (nbytes > 32) {
                dst[4] = kOnes;
                dst[5] = kOnes;
                dst[6] = kOnes;
                dst[7] = kOnes;
            }
        }
    }
#endif
};

#ifdef __DAV_C220_VEC__
__aicore__ __attribute__((always_inline)) inline void BpZeroTailTable(
    __ubuf__ uint64_t* tbl, uint32_t startIdx, uint32_t endIdx)
{
    for (uint32_t idx = startIdx; idx < endIdx; ++idx) {
        tbl[idx] = 0ULL;
    }
}

template <bool HalfMode>
struct BpGatherEmitter {
    __aicore__ __attribute__((always_inline)) static void BuildTable(
        __ubuf__ uint64_t* tbl, uint32_t count)
    {
        const uint32_t pairs = (count + 1u) >> 1;
        uint64_t cur = 0x0000000400000000ULL;
        uint32_t idx = 0u;
        while (idx < pairs) {
            tbl[idx] = cur;
            cur += 0x0000000800000008ULL;
            ++idx;
        }
        BpZeroTailTable(tbl, idx, 32u);
    }

    __aicore__ __attribute__((always_inline)) static void GatherSlice(
        __ubuf__ uint32_t* dst, __ubuf__ uint64_t* tbl, __ubuf__ uint8_t* src,
        int32_t srcEl, int32_t dstEl, uint32_t lenEl)
    {
        const uint32_t lo = static_cast<uint32_t>(dstEl);
        const uint32_t hi = lo + lenEl;
        set_mask_norm();
        set_vector_mask(0, (~0ULL >> (64u - hi)) & (~0ULL << lo));
        vgather(dst, reinterpret_cast<__ubuf__ uint32_t*>(tbl),
                reinterpret_cast<uintptr_t>(src + (srcEl - dstEl) * 4), 8, 1);
    }
};

template <>
struct BpGatherEmitter<true> {
    __aicore__ __attribute__((always_inline)) static void BuildTable(
        __ubuf__ uint64_t* tbl, uint32_t count)
    {
        const uint32_t pairs = (count + 1u) >> 1;
        uint64_t v = 0x0000000200000000ULL;
        uint32_t idx = 0u;
        while (idx < pairs) {
            tbl[idx] = v;
            tbl[idx + 1] = v + 0x0000000400000004ULL;
            tbl[idx + 2] = v + 0x0000000800000008ULL;
            tbl[idx + 3] = v + 0x0000000C0000000CULL;
            v += 0x0000001000000010ULL;
            idx += 4u;
        }
        BpZeroTailTable(tbl, idx, 64u);
    }

    __aicore__ __attribute__((always_inline)) static void GatherSlice(
        __ubuf__ uint32_t* dst, __ubuf__ uint64_t* tbl, __ubuf__ uint8_t* src,
        int32_t srcHalf, int32_t dstHalf, uint32_t lenHalf)
    {
        const uint32_t lo = static_cast<uint32_t>(dstHalf);
        const uint32_t hi = lo + lenHalf;
        const uint64_t loHi = (hi < 64u) ? (~0ULL >> (64u - hi)) : ~0ULL;
        const uint64_t loMask = (lo < 64u) ? ((~0ULL << lo) & loHi) : 0ULL;
        const uint64_t hiLo = (lo > 64u) ? (~0ULL << (lo - 64u)) : ~0ULL;
        const uint64_t hiMask = (hi > 64u) ? ((~0ULL >> (128u - hi)) & hiLo) : 0ULL;
        set_mask_norm();
        set_vector_mask(hiMask, loMask);
        vgather(reinterpret_cast<__ubuf__ uint16_t*>(dst),
                reinterpret_cast<__ubuf__ uint32_t*>(tbl),
                reinterpret_cast<uintptr_t>(src + (srcHalf - dstHalf) * 2), 8, 1);
    }
};
#endif

}

#endif
