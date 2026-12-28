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
#include "bucket_pack_mask_tiling.h"

#if !defined(__DAV_C220_CUBE__)
namespace bucket_v4 {

using ::LargeK4Plan;
using ::PlanK16;

template <typename T, uint32_t OFF>
static __aicore__ __attribute__((always_inline)) inline __ubuf__ T* BpmUb() {
    return reinterpret_cast<__ubuf__ T*>(static_cast<uint64_t>(OFF));
}

template <typename T>
static __aicore__ __attribute__((always_inline)) inline __ubuf__ T* BpmUbAt(uint32_t off) {
    return reinterpret_cast<__ubuf__ T*>(static_cast<uint64_t>(off));
}

static __aicore__ __attribute__((always_inline)) inline uint64_t BpmSwar8(uint64_t byte) {
    uint64_t x = ((byte & 0xFFULL) * 0x0101010101010101ULL) & 0x8040201008040201ULL;
    return ((x + 0x00406070787C7E7FULL) & 0x8080808080808080ULL) >> 7;
}

static __aicore__ __attribute__((always_inline)) inline void BpmWriteMaskSwarLoop(
    __ubuf__ uint64_t* m64, uint64_t bm, uint32_t nWords) {
    if (nWords == 0u) {
        return;
    }
    m64[0] = BpmSwar8(bm);
    if (nWords > 1u) {
        bm >>= 8;
        #pragma unroll 1
        for (uint32_t w = 1u; w < nWords; ++w) {
            m64[w] = BpmSwar8(bm);
            bm >>= 8;
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void BpmWriteIota16F32(__ubuf__ uint64_t* i64) {
    i64[0] = 0x0000000400000000ULL;
    i64[1] = 0x0000000C00000008ULL;
    i64[2] = 0x0000001400000010ULL;
    i64[3] = 0x0000001C00000018ULL;
    i64[4] = 0x0000002400000020ULL;
    i64[5] = 0x0000002C00000028ULL;
    i64[6] = 0x0000003400000030ULL;
    i64[7] = 0x0000003C00000038ULL;
}

static __aicore__ __attribute__((always_inline)) inline void BpmWriteIota32F32(__ubuf__ uint64_t* i64) {
    BpmWriteIota16F32(i64);
    i64[8]  = 0x0000004400000040ULL;
    i64[9]  = 0x0000004C00000048ULL;
    i64[10] = 0x0000005400000050ULL;
    i64[11] = 0x0000005C00000058ULL;
    i64[12] = 0x0000006400000060ULL;
    i64[13] = 0x0000006C00000068ULL;
    i64[14] = 0x0000007400000070ULL;
    i64[15] = 0x0000007C00000078ULL;
}

static __aicore__ __attribute__((always_inline)) inline void BpmWriteIota32F16(__ubuf__ uint64_t* i64) {
    i64[0]  = 0x0000000200000000ULL;
    i64[1]  = 0x0000000600000004ULL;
    i64[2]  = 0x0000000A00000008ULL;
    i64[3]  = 0x0000000E0000000CULL;
    i64[4]  = 0x0000001200000010ULL;
    i64[5]  = 0x0000001600000014ULL;
    i64[6]  = 0x0000001A00000018ULL;
    i64[7]  = 0x0000001E0000001CULL;
    i64[8]  = 0x0000002200000020ULL;
    i64[9]  = 0x0000002600000024ULL;
    i64[10] = 0x0000002A00000028ULL;
    i64[11] = 0x0000002E0000002CULL;
    i64[12] = 0x0000003200000030ULL;
    i64[13] = 0x0000003600000034ULL;
    i64[14] = 0x0000003A00000038ULL;
    i64[15] = 0x0000003E0000003CULL;
}

static __aicore__ __attribute__((always_inline)) inline void BpmLoad32B(
    __ubuf__ uint8_t* dst, __gm__ uint8_t* src, uint32_t bytes) {
    copy_gm_to_ubuf(dst, src, 0, 1, static_cast<uint16_t>((bytes + 31u) >> 5), 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t BpmAlign32(uint32_t n) {
    return (n + 31u) & ~31u;
}

static __aicore__ __attribute__((always_inline)) inline void BpmFastDivMod(
    uint32_t n, uint32_t d, uint64_t invD, uint32_t& q, uint32_t& r) {
    q = static_cast<uint32_t>((static_cast<uint64_t>(n) * invD) >> 32);
    r = n - q * d;
    if (r >= d) {
        ++q;
        r -= d;
    }
}

static __aicore__ __attribute__((always_inline)) inline void BpmSlice512(
    uint64_t totalBytes, uint32_t id, uint32_t cores, uint64_t invCores,
    uint64_t& outStart, uint64_t& outEnd) {
    uint32_t chunks = static_cast<uint32_t>((totalBytes + 511ULL) >> 9);
    uint32_t per = 0u;
    uint32_t rem = 0u;
    BpmFastDivMod(chunks, cores, invCores, per, rem);
    uint64_t cStart = static_cast<uint64_t>(id) * per + (id < rem ? id : rem);
    uint64_t cCnt = static_cast<uint64_t>(per) + (id < rem ? 1ULL : 0ULL);
    outStart = cStart << 9;
    outEnd = (cStart + cCnt) << 9;
    if (outEnd > totalBytes) {
        outEnd = totalBytes;
    }
}

static __aicore__ __attribute__((always_inline)) inline void BpmCopyGmToUbB32(
    __ubuf__ void* dst, __gm__ const void* src, uint32_t nbytes) {
    uint64_t saddr = reinterpret_cast<uint64_t>(src);
    if (((saddr | static_cast<uint64_t>(nbytes)) & 31ULL) == 0ULL) {
        copy_gm_to_ubuf(dst, const_cast<__gm__ void*>(src), 0, 1, static_cast<uint16_t>(nbytes >> 5), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(dst, const_cast<__gm__ void*>(src), 0, 1, nbytes, 0, 0, 0, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void BpmCopyUbToGmB32(
    __gm__ void* dst, __ubuf__ const void* src, uint32_t nbytes) {
    uint64_t daddr = reinterpret_cast<uint64_t>(dst);
    if (((daddr | static_cast<uint64_t>(nbytes)) & 31ULL) == 0ULL) {
        copy_ubuf_to_gm(dst, const_cast<__ubuf__ void*>(src), 0, 1, static_cast<uint16_t>(nbytes >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(dst, const_cast<__ubuf__ void*>(src), 0, 1, nbytes, 0, 0, 0, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void BpmCopyUbToGmB8(
    __gm__ void* dst, __ubuf__ const void* src, uint32_t nbytes) {
    uint64_t daddr = reinterpret_cast<uint64_t>(dst);
    if (((daddr | static_cast<uint64_t>(nbytes)) & 31ULL) == 0ULL) {
        copy_ubuf_to_gm(dst, const_cast<__ubuf__ void*>(src), 0, 1, static_cast<uint16_t>(nbytes >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b8(dst, const_cast<__ubuf__ void*>(src), 0, 1, nbytes, 0, 0, 0, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void BpmCopyGmToUb1D(
    __ubuf__ void* dst, __gm__ const void* src, uint32_t nbytes, uint32_t elemBytes) {
    uint64_t saddr = reinterpret_cast<uint64_t>(src);
    if (((saddr | static_cast<uint64_t>(nbytes)) & 31ULL) == 0ULL) {
        copy_gm_to_ubuf(dst, const_cast<__gm__ void*>(src), 0, 1, static_cast<uint16_t>(nbytes >> 5), 0, 0);
    } else if (elemBytes == 4u) {
        copy_gm_to_ubuf_align_b32(dst, const_cast<__gm__ void*>(src), 0, 1, nbytes, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b16(dst, const_cast<__gm__ void*>(src), 0, 1, nbytes, 0, 0, 0, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void BpmCopyUbToGm1D(
    __gm__ void* dst, __ubuf__ const void* src, uint32_t nbytes, uint32_t elemBytes) {
    uint64_t daddr = reinterpret_cast<uint64_t>(dst);
    if (((daddr | static_cast<uint64_t>(nbytes)) & 31ULL) == 0ULL) {
        copy_ubuf_to_gm(dst, const_cast<__ubuf__ void*>(src), 0, 1, static_cast<uint16_t>(nbytes >> 5), 0, 0);
    } else if (elemBytes == 4u) {
        copy_ubuf_to_gm_align_b32(dst, const_cast<__ubuf__ void*>(src), 0, 1, nbytes, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b16(dst, const_cast<__ubuf__ void*>(src), 0, 1, nbytes, 0, 0, 0, 0);
    }
}

template <uint32_t ELEM_BYTES>
static __aicore__ __attribute__((always_inline)) inline void BpmCopyGmToUbFast(
    __ubuf__ void* dst, __gm__ const void* src, uint32_t nbytes) {
    uint64_t saddr = reinterpret_cast<uint64_t>(src);
    if (((saddr | static_cast<uint64_t>(nbytes)) & 31ULL) == 0ULL) {
        copy_gm_to_ubuf(dst, const_cast<__gm__ void*>(src), 0, 1, static_cast<uint16_t>(nbytes >> 5), 0, 0);
    } else if constexpr (ELEM_BYTES == 4u) {
        copy_gm_to_ubuf_align_b32(dst, const_cast<__gm__ void*>(src), 0, 1, nbytes, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b16(dst, const_cast<__gm__ void*>(src), 0, 1, nbytes, 0, 0, 0, 0);
    }
}

template <uint32_t ELEM_BYTES>
static __aicore__ __attribute__((always_inline)) inline void BpmCopyUbToGmFast(
    __gm__ void* dst, __ubuf__ const void* src, uint32_t nbytes) {
    uint64_t daddr = reinterpret_cast<uint64_t>(dst);
    if (((daddr | static_cast<uint64_t>(nbytes)) & 31ULL) == 0ULL) {
        copy_ubuf_to_gm(dst, const_cast<__ubuf__ void*>(src), 0, 1, static_cast<uint16_t>(nbytes >> 5), 0, 0);
    } else if constexpr (ELEM_BYTES == 4u) {
        copy_ubuf_to_gm_align_b32(dst, const_cast<__ubuf__ void*>(src), 0, 1, nbytes, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b16(dst, const_cast<__ubuf__ void*>(src), 0, 1, nbytes, 0, 0, 0, 0);
    }
}

template <uint32_t ELEM_BYTES>
struct BpmTinyElemDma;

template <>
struct BpmTinyElemDma<4u> {
    __aicore__ __attribute__((always_inline)) static inline void GmToUb(
        __ubuf__ void* dst, __gm__ const void* src, uint32_t nbytes) {
        copy_gm_to_ubuf_align_b32(dst, const_cast<__gm__ void*>(src), 0, 1, nbytes, 0, 0, 0, 0);
    }
    __aicore__ __attribute__((always_inline)) static inline void UbToGm(
        __gm__ void* dst, __ubuf__ const void* src, uint32_t nbytes) {
        copy_ubuf_to_gm_align_b32(dst, const_cast<__ubuf__ void*>(src), 0, 1, nbytes, 0, 0, 0, 0);
    }
};

template <>
struct BpmTinyElemDma<2u> {
    __aicore__ __attribute__((always_inline)) static inline void GmToUb(
        __ubuf__ void* dst, __gm__ const void* src, uint32_t nbytes) {
        copy_gm_to_ubuf_align_b16(dst, const_cast<__gm__ void*>(src), 0, 1, nbytes, 0, 0, 0, 0);
    }
    __aicore__ __attribute__((always_inline)) static inline void UbToGm(
        __gm__ void* dst, __ubuf__ const void* src, uint32_t nbytes) {
        copy_ubuf_to_gm_align_b16(dst, const_cast<__ubuf__ void*>(src), 0, 1, nbytes, 0, 0, 0, 0);
    }
};

static __aicore__ __attribute__((always_inline)) inline void BpmFillUbWords(
    __ubuf__ int32_t* dst, uint32_t nWords, int32_t word) {
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    uint32_t fullReps = nWords >> 6;
    uint32_t remWords = nWords & 63u;
    __ubuf__ int32_t* cur = dst;
    while (fullReps > 0u) {
        uint32_t r = (fullReps > 255u) ? 255u : fullReps;
        vector_dup(cur, word, static_cast<uint8_t>(r), 1, 1, 8, 8);
        cur += r << 6;
        fullReps -= r;
    }
    if (remWords > 0u) {
        set_vector_mask(0ULL, (1ULL << remWords) - 1ULL);
        vector_dup(cur, word, 1, 1, 1, 8, 8);
        set_vector_mask(0ULL, ~0ULL);
    }
}

static __aicore__ __attribute__((always_inline)) inline bool BpmAccumK4Cap(
    int32_t len, int32_t b0, int32_t b1, int32_t b2, int32_t b3,
    int32_t& c0, int32_t& c1, int32_t& c2, int32_t& c3) {
    if (len <= 0) {
        return false;
    }
    if (len <= b0) { c0 += len; return true; }
    if (len <= b1) { c1 += len; return true; }
    if (len <= b2) { c2 += len; return true; }
    if (len <= b3) { c3 += len; return true; }
    return false;
}

static __aicore__ __attribute__((always_inline)) inline int32_t BpmSelectK4Row(
    int32_t len, int32_t b0, int32_t b1, int32_t b2, int32_t b3,
    int32_t& w0, int32_t& w1, int32_t& w2, int32_t& w3) {
    if (len <= 0) {
        return -1;
    }
    if (len <= b0) { int32_t r = w0; w0 += len; return r; }
    if (len <= b1) { int32_t r = w1; w1 += len; return r; }
    if (len <= b2) { int32_t r = w2; w2 += len; return r; }
    if (len <= b3) { int32_t r = w3; w3 += len; return r; }
    return -1;
}

static __aicore__ __attribute__((always_inline)) inline int32_t BpmReadNextOff64(
    __ubuf__ const uint64_t* off64, uint32_t b, uint64_t& pw) {
    uint32_t idx = b + 1u;
    if ((idx & 1u) != 0u) {
        return static_cast<int32_t>(pw >> 32);
    }
    pw = off64[idx >> 1];
    return static_cast<int32_t>(pw & 0xFFFFFFFFULL);
}

}  // namespace bucket_v4
#endif
