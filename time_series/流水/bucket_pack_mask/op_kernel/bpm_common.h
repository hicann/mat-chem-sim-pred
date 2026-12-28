/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BUCKET_PACK_MASK_BPM_COMMON_H_
#define BUCKET_PACK_MASK_BPM_COMMON_H_

#include <cstdint>
#include "kernel_operator.h"

namespace ls_pack_v175
{
static constexpr int32_t MAX_EDGES = 64;

struct BucketEdges
{
    int64_t num;
    int64_t lim[MAX_EDGES];
};

__aicore__ __attribute__((always_inline)) inline int64_t SafeDivI64(int64_t num, int64_t den)
{
    if (den == 0 || den < 0) {
        return 0;
    }
    return num / den;
}

__aicore__ __attribute__((always_inline)) inline int64_t SafeModI64(int64_t num, int64_t den)
{
    if (den == 0 || den < 0) {
        return 0;
    }
    return num % den;
}

__aicore__ __attribute__((always_inline)) inline int64_t CeilDivI64(int64_t num, int64_t den)
{
    if (den == 0 || den < 0) {
        return 0;
    }
    return (num + den - 1) / den;
}

__aicore__ __attribute__((always_inline)) inline uint64_t expand8_to_u64(uint64_t bits8)
{
    const uint64_t spread = (bits8 * 0x0101010101010101ULL) & 0x8040201008040201ULL;
    return ((spread + 0x7F7F7F7F7F7F7F7FULL) >> 7) & 0x0101010101010101ULL;
}

__aicore__ __attribute__((always_inline)) inline void write_mask_bytes32(__ubuf__ uint64_t* out, uint64_t mask)
{
    out[0] = expand8_to_u64(mask & 0xFFu);
    out[1] = expand8_to_u64((mask >> 8) & 0xFFu);
    out[2] = expand8_to_u64((mask >> 16) & 0xFFu);
    out[3] = expand8_to_u64((mask >> 24) & 0xFFu);
}

__aicore__ __attribute__((always_inline)) inline void write_mask_bytes64(__ubuf__ uint64_t* out, uint64_t mask)
{
    for (uint32_t i = 0; i < 8u; ++i)
    {
        out[i] = expand8_to_u64((mask >> (i * 8u)) & 0xFFu);
    }
}

__aicore__ __attribute__((always_inline)) inline void build_stride4_offsets(__ubuf__ uint64_t* dst, uint32_t elems)
{
    const uint32_t n2 = (elems + 1u) >> 1;
    uint64_t pair = 0x0000000400000000ULL;
    for (uint32_t i = 0; i < n2; ++i)
    {
        dst[i] = pair;
        pair += 0x0000000800000008ULL;
    }
}

__aicore__ __attribute__((always_inline)) inline void build_stride2_offsets(__ubuf__ uint64_t* dst, uint32_t elems)
{
    const uint32_t n2 = (elems + 1u) >> 1;
    uint64_t pair = 0x0000000200000000ULL;
    for (uint32_t i = 0; i < n2; ++i)
    {
        dst[i] = pair;
        pair += 0x0000000400000004ULL;
    }
}

__aicore__ __attribute__((always_inline)) inline void fill_mask_ones_u64(__ubuf__ uint64_t* ub_m, int32_t count)
{
    ub_m[0] = 0x0101010101010101ULL;
    ub_m[1] = 0x0101010101010101ULL;
    if (count > 16)
    {
        ub_m[2] = 0x0101010101010101ULL;
        ub_m[3] = 0x0101010101010101ULL;
    }
    if (count > 32)
    {
        ub_m[4] = 0x0101010101010101ULL;
        ub_m[5] = 0x0101010101010101ULL;
        ub_m[6] = 0x0101010101010101ULL;
        ub_m[7] = 0x0101010101010101ULL;
    }
}

#ifdef __DAV_C220_VEC__
__aicore__ __attribute__((always_inline)) inline void store_mask_aligned(
    __gm__ uint8_t* mask_out, __ubuf__ uint64_t* ub_m, uint32_t nbytes, bool align32)
{
    if (align32)
    {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(mask_out),
                                  reinterpret_cast<__ubuf__ uint32_t*>(ub_m),
                                  0, 1, nbytes, 0, 0, 0, 0);
    }
    else
    {
        copy_ubuf_to_gm_align_b8(mask_out, reinterpret_cast<__ubuf__ uint8_t*>(ub_m),
                                 0, 1, nbytes, 0, 0, 0, 0);
    }
}
#endif

}  // namespace ls_pack_v175

#endif  // BUCKET_PACK_MASK_BPM_COMMON_H_
