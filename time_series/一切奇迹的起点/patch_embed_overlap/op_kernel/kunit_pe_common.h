/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_PE_COMMON_H
#define QIJI_PE_COMMON_H

#include <cstdint>
#include "kernel_operator.h"

namespace qiji_pe_dev {

constexpr uint32_t kPeRouteCopyTiny = 1u;
constexpr uint32_t kPeRoutePadTiny = 2u;
constexpr uint32_t kPeRouteGatherMicro = 3u;
constexpr uint32_t kPeRouteGatherSmall = 4u;
constexpr uint32_t kPeRouteCopyQuad4 = 5u;
constexpr uint32_t kPeRouteRingCyc = 6u;
constexpr uint32_t kPeRouteBal2w = 7u;
constexpr uint32_t kPeRoutePhaseVred = 8u;
constexpr uint32_t kPeRouteFallback = 9u;

#ifdef __DAV_C220_VEC__

template <typename T>
__aicore__ __attribute__((always_inline)) inline __ubuf__ T *PeUbPtr(uintptr_t off)
{
    return reinterpret_cast<__ubuf__ T *>(off);
}

__aicore__ __attribute__((always_inline)) inline void PeLoadU32(
    __ubuf__ uint32_t *dst, __gm__ const uint32_t *src, int32_t n)
{
    if (((n & 7) == 0) && ((n >> 3) <= 65535)) {
        copy_gm_to_ubuf(dst, src, 0, 1, static_cast<uint16_t>(n >> 3), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(dst, src, 0, 1, static_cast<uint32_t>(n) << 2, 0, 0, 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void PeStoreU32(
    __gm__ uint32_t *dst, __ubuf__ uint32_t *src, int32_t n)
{
    if (((n & 7) == 0) && ((n >> 3) <= 65535)) {
        copy_ubuf_to_gm(dst, src, 0, 1, static_cast<uint16_t>(n >> 3), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(dst, src, 0, 1, static_cast<uint32_t>(n) << 2, 0, 0, 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void PeStoreU8(
    __gm__ uint8_t *dst, __ubuf__ uint8_t *src, int32_t n)
{
    if (((n & 31) == 0) && ((n >> 5) <= 65535)) {
        copy_ubuf_to_gm(dst, src, 0, 1, static_cast<uint16_t>(n >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b8(dst, src, 0, 1, static_cast<uint32_t>(n), 0, 0, 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void PeVaddsVec(
    __ubuf__ int32_t *dst, __ubuf__ int32_t *src, int32_t inc, int32_t n)
{
    set_mask_norm();
    int32_t full = n >> 6;
    int32_t tail = n & 63;
    int32_t incVal = inc;
    if (full > 0) {
        set_vector_mask(0ULL, ~0ULL);
        vadds(dst, src, incVal, static_cast<uint8_t>(full), 1, 1, 8, 8);
    }
    if (tail > 0) {
        int32_t off = full << 6;
        set_vector_mask(0ULL, (1ULL << tail) - 1ULL);
        vadds(dst + off, src + off, incVal, 1, 1, 1, 8, 8);
    }
}

__aicore__ __attribute__((always_inline)) inline void PeUnpackGeom(
    uint64_t geom, int32_t &stepS, int32_t &patchD, int32_t &numP, int32_t &seqL)
{
    stepS = static_cast<int32_t>(geom & 0xFFFFULL);
    patchD = static_cast<int32_t>((geom >> 16) & 0xFFFFULL);
    numP = static_cast<int32_t>((geom >> 32) & 0xFFFFULL);
    seqL = static_cast<int32_t>((geom >> 48) & 0xFFFFULL);
}

#endif

}

#endif
