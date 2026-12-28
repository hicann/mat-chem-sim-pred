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

namespace patch_v3 {

#if !defined(__DAV_C220_CUBE__)

template <typename T, uint32_t OFF>
static __aicore__ __attribute__((always_inline)) inline __ubuf__ T* PeoUb() {
    return reinterpret_cast<__ubuf__ T*>(static_cast<uint64_t>(OFF));
}

static __aicore__ __attribute__((always_inline)) inline float U32ToF32(uint32_t v) {
    return static_cast<float>(static_cast<int32_t>(v));
}

static __aicore__ __attribute__((always_inline)) inline void CopyGmToUbB32(
    __ubuf__ void* dst, __gm__ const void* src, uint32_t nbytes) {
    uint64_t saddr = reinterpret_cast<uint64_t>(src);
    if (__builtin_expect(((saddr | static_cast<uint64_t>(nbytes)) & 31ULL) == 0ULL, 1)) {
        copy_gm_to_ubuf(dst, const_cast<__gm__ void*>(src), 0, 1, static_cast<uint16_t>(nbytes >> 5), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(dst, const_cast<__gm__ void*>(src), 0, 1, nbytes, 0, 0, 0, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void CopyUbToGmB32(
    __gm__ void* dst, __ubuf__ const void* src, uint32_t nbytes) {
    uint64_t daddr = reinterpret_cast<uint64_t>(dst);
    if (__builtin_expect(((daddr | static_cast<uint64_t>(nbytes)) & 31ULL) == 0ULL, 1)) {
        copy_ubuf_to_gm(dst, const_cast<__ubuf__ void*>(src), 0, 1, static_cast<uint16_t>(nbytes >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(dst, const_cast<__ubuf__ void*>(src), 0, 1, nbytes, 0, 0, 0, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void CopyUbToGmB8(
    __gm__ void* dst, __ubuf__ const void* src, uint32_t nbytes) {
    uint64_t daddr = reinterpret_cast<uint64_t>(dst);
    if (__builtin_expect(((daddr | static_cast<uint64_t>(nbytes)) & 31ULL) == 0ULL, 1)) {
        copy_ubuf_to_gm(dst, const_cast<__ubuf__ void*>(src), 0, 1, static_cast<uint16_t>(nbytes >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b8(dst, const_cast<__ubuf__ void*>(src), 0, 1, nbytes, 0, 0, 0, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void SetMaskU32Blocks(uint32_t nblk) {
    if (nblk >= 8u) {
        set_vector_mask(0ULL, ~0ULL);
    } else {
        set_vector_mask(0ULL, (1ULL << (nblk << 3)) - 1ULL);
    }
}

static __aicore__ __attribute__((always_inline)) inline void VaddsI32Disjoint(
    __ubuf__ int32_t* dst, __ubuf__ int32_t* src, int32_t delta, uint32_t elems) {
    uint32_t full64 = elems >> 6;
    uint32_t rem = elems & 63u;
    if (full64 > 0u) {
        set_vector_mask(0ULL, ~0ULL);
        vadds(dst, src, delta, static_cast<uint8_t>(full64), 1, 1, 8, 8);
    }
    if (rem > 0u) {
        uint32_t off = full64 << 6;
        set_vector_mask(0ULL, (1ULL << rem) - 1ULL);
        vadds(dst + off, src + off, delta, 1, 1, 1, 8, 8);
    }
}

static __aicore__ __attribute__((always_inline)) inline void VgatherExact(
    __ubuf__ uint32_t* dst, __ubuf__ uint32_t* idx, uint32_t base_addr, uint32_t elems) {
    uint32_t full64 = elems >> 6;
    uint32_t rem = elems & 63u;
    if (full64 > 0u) {
        set_vector_mask(0ULL, ~0ULL);
        vgather(dst, idx, base_addr, 8u, static_cast<uint8_t>(full64));
    }
    if (rem > 0u) {
        uint32_t off = full64 << 6;
        set_vector_mask(0ULL, (1ULL << rem) - 1ULL);
        vgather(dst + off, idx + off, base_addr, 8u, 1u);
    }
}

static __aicore__ __attribute__((always_inline)) inline void DcciLine(__gm__ void* ptr) {
    dcci(ptr, static_cast<uint64_t>(AscendC::CacheLine::SINGLE_CACHE_LINE),
         static_cast<uint64_t>(AscendC::DcciDst::CACHELINE_OUT));
}

static __aicore__ __attribute__((always_inline)) inline void PeoCoreSliceU64(
    uint32_t cid, uint32_t base, uint32_t rem, uint64_t& start, uint64_t& count) {
    start = static_cast<uint64_t>(cid) * static_cast<uint64_t>(base) +
            static_cast<uint64_t>(cid < rem ? cid : rem);
    count = static_cast<uint64_t>(base) + (cid < rem ? 1ULL : 0ULL);
}

static __aicore__ __attribute__((always_inline)) inline void PeoCoreSliceU32(
    uint32_t cid, uint32_t base, uint32_t rem, uint32_t& start, uint32_t& count) {
    start = cid * base + (cid < rem ? cid : rem);
    count = base + (cid < rem ? 1u : 0u);
}

template <uint32_t UB_MASK, event_t EV>
static __aicore__ __attribute__((always_inline)) inline void PeoFillMaskScalar64(uint64_t w64) {
    __ubuf__ uint64_t* m64 = PeoUb<uint64_t, UB_MASK>();
    m64[0] = w64; m64[1] = w64; m64[2] = w64; m64[3] = w64;
    m64[4] = w64; m64[5] = w64; m64[6] = w64; m64[7] = w64;
    set_flag(PIPE_S, PIPE_MTE3, EV);
    wait_flag(PIPE_S, PIPE_MTE3, EV);
}

template <uint32_t UB_MASK, event_t EV>
static __aicore__ __attribute__((always_inline)) inline void PeoFillMaskVec(
    uint32_t nbytes, int32_t mask_word) {
    set_vector_mask(0ULL, ~0ULL);
    uint8_t reps = static_cast<uint8_t>((nbytes + 255u) >> 8);
    vector_dup(PeoUb<int32_t, UB_MASK>(), mask_word, reps, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EV);
    wait_flag(PIPE_V, PIPE_MTE3, EV);
}

template <uint32_t UB_MASK, uint32_t SLAB_BYTES>
static __aicore__ __attribute__((always_inline)) inline void PeoStoreMaskSlabs(
    __gm__ uint8_t* dst, uint64_t my_bytes) {
    while (my_bytes > 0ULL) {
        uint32_t cur = (my_bytes > SLAB_BYTES) ? SLAB_BYTES : static_cast<uint32_t>(my_bytes);
        CopyUbToGmB8(dst, PeoUb<uint8_t, UB_MASK>(), cur);
        dst += cur;
        my_bytes -= cur;
    }
}

static __aicore__ __attribute__((always_inline)) inline bool PeoComputeMaskCoreRange(
    uint32_t cid, uint32_t mask_base, uint32_t mask_rem, uint64_t total_mask,
    uint64_t& b_start, uint64_t& my_bytes) {
    uint64_t c_start = 0ULL;
    uint64_t c_cnt = 0ULL;
    PeoCoreSliceU64(cid, mask_base, mask_rem, c_start, c_cnt);
    if (c_cnt == 0ULL) {
        return false;
    }
    b_start = c_start << 9;
    uint64_t b_end = (c_start + c_cnt) << 9;
    if (b_end > total_mask) {
        b_end = total_mask;
    }
    my_bytes = b_end - b_start;
    return true;
}

template <uint32_t UB_MASK, uint32_t SLAB_BYTES>
static __aicore__ __attribute__((always_inline)) inline void WritePadMaskMultiOnly(
    __gm__ uint8_t* mask_gm, uint64_t total_mask,
    uint32_t cid, uint32_t mask_base, uint32_t mask_rem) {
    uint64_t b_start = 0ULL;
    uint64_t my_bytes = 0ULL;
    if (!PeoComputeMaskCoreRange(cid, mask_base, mask_rem, total_mask, b_start, my_bytes)) {
        return;
    }
    uint32_t slab = (my_bytes > SLAB_BYTES) ? SLAB_BYTES : static_cast<uint32_t>(my_bytes);
    PeoFillMaskVec<UB_MASK, EVENT_ID4>(slab, 0x01010101);

    __gm__ uint8_t* dst = mask_gm + b_start;
    if (__builtin_expect(my_bytes <= SLAB_BYTES, 1)) {
        CopyUbToGmB8(dst, PeoUb<uint8_t, UB_MASK>(), static_cast<uint32_t>(my_bytes));
    } else {
        PeoStoreMaskSlabs<UB_MASK, SLAB_BYTES>(dst, my_bytes);
    }
}

template <uint32_t UB_MASK>
static __aicore__ __attribute__((always_inline)) inline void PeoWritePadMaskSmall(
    __gm__ uint8_t* mask_gm, uint64_t total_mask, int32_t mask_word, uint32_t cid) {
    if (cid != 0u) {
        return;
    }
    uint32_t n = static_cast<uint32_t>(total_mask);
    if (n <= 64u) {
        uint64_t w64 = (mask_word != 0) ? 0x0101010101010101ULL : 0ULL;
        PeoFillMaskScalar64<UB_MASK, EVENT_ID4>(w64);
    } else {
        PeoFillMaskVec<UB_MASK, EVENT_ID4>(n, mask_word);
    }
    CopyUbToGmB8(mask_gm, PeoUb<uint8_t, UB_MASK>(), n);
}

template <uint32_t UB_MASK, uint32_t SLAB_BYTES>
static __aicore__ __attribute__((always_inline)) inline void PeoWritePadMaskWide(
    __gm__ uint8_t* mask_gm, uint64_t total_mask, int32_t mask_word,
    uint32_t cid, uint32_t mask_base, uint32_t mask_rem) {
    uint64_t b_start = 0ULL;
    uint64_t my_bytes = 0ULL;
    if (!PeoComputeMaskCoreRange(cid, mask_base, mask_rem, total_mask, b_start, my_bytes)) {
        return;
    }
    uint32_t slab = (my_bytes > SLAB_BYTES) ? SLAB_BYTES : static_cast<uint32_t>(my_bytes);
    uint32_t rleft = (slab + 255u) >> 8;
    set_vector_mask(0ULL, ~0ULL);
    __ubuf__ int32_t* mp = PeoUb<int32_t, UB_MASK>();
    while (rleft > 0u) {
        uint32_t r = (rleft > 255u) ? 255u : rleft;
        vector_dup(mp, mask_word, static_cast<uint8_t>(r), 1, 1, 8, 8);
        mp += r << 6;
        rleft -= r;
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    PeoStoreMaskSlabs<UB_MASK, SLAB_BYTES>(mask_gm + b_start, my_bytes);
}

template <uint32_t UB_MASK, uint32_t SLAB_BYTES>
static __aicore__ __attribute__((always_inline)) inline void WritePadMaskFast(
    __gm__ uint8_t* mask_gm, uint64_t total_mask, int32_t mask_word,
    uint32_t cid, uint32_t mask_base, uint32_t mask_rem) {
    if (total_mask <= 1024ULL) {
        PeoWritePadMaskSmall<UB_MASK>(mask_gm, total_mask, mask_word, cid);
    } else {
        PeoWritePadMaskWide<UB_MASK, SLAB_BYTES>(mask_gm, total_mask, mask_word, cid, mask_base, mask_rem);
    }
}

static __aicore__ __attribute__((always_inline)) inline void PeoInitDbPipeEvents() {
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
}

static __aicore__ __attribute__((always_inline)) inline void PeoDrainDbPipeEvents() {
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    pipe_barrier(PIPE_MTE3);
}

template <uint32_t UB_OUT_CUR, event_t EV_IN_CUR, event_t EV_OUT_CUR>
static __aicore__ __attribute__((always_inline)) inline void PeoStoreSlotAndRelease(
    __gm__ uint8_t* dst, uint32_t nbytes) {
    set_flag(PIPE_V, PIPE_MTE2, EV_IN_CUR);
    set_flag(PIPE_V, PIPE_MTE3, EV_OUT_CUR);
    wait_flag(PIPE_V, PIPE_MTE3, EV_OUT_CUR);
    CopyUbToGmB32(dst, PeoUb<uint8_t, UB_OUT_CUR>(), nbytes);
    set_flag(PIPE_MTE3, PIPE_V, EV_OUT_CUR);
}

template <uint32_t UB_IN_CUR, uint32_t UB_IN_NXT, uint32_t UB_IDX, uint32_t UB_OUT_CUR,
          event_t EV_IN_CUR, event_t EV_IN_NXT, event_t EV_OUT_CUR>
static __aicore__ __attribute__((always_inline)) inline void PeoDbVgatherSlotStep(
    __gm__ const uint8_t* x_cur, __gm__ uint8_t* z_cur,
    uint32_t K, uint32_t L, uint32_t cur_n, uint32_t rem_nxt) {
    if (rem_nxt > 0u) {
        wait_flag(PIPE_V, PIPE_MTE2, EV_IN_NXT);
        uint32_t nxt_k = (rem_nxt > K) ? K : rem_nxt;
        CopyGmToUbB32(PeoUb<uint8_t, UB_IN_NXT>(), x_cur, nxt_k * L * 4u);
        set_flag(PIPE_MTE2, PIPE_V, EV_IN_NXT);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EV_IN_CUR);
    wait_flag(PIPE_MTE3, PIPE_V, EV_OUT_CUR);
    VgatherExact(PeoUb<uint32_t, UB_OUT_CUR>(), PeoUb<uint32_t, UB_IDX>(), UB_IN_CUR, cur_n);
    PeoStoreSlotAndRelease<UB_OUT_CUR, EV_IN_CUR, EV_OUT_CUR>(z_cur, cur_n << 2);
}

template <uint32_t UB_IN0, uint32_t UB_IN1, uint32_t UB_IDX, uint32_t UB_OUT0, uint32_t UB_OUT1>
static __aicore__ __attribute__((always_inline)) inline void PeoRunDbVgatherMultirowLoop(
    __gm__ const uint8_t* x_cur, __gm__ uint8_t* z_cur,
    uint32_t my_rows, uint32_t K, uint32_t L, uint32_t out_stride) {
    PeoInitDbPipeEvents();
    uint64_t in_row_b = static_cast<uint64_t>(L) << 2;
    uint32_t slot = 0u;
    uint32_t rem = my_rows;
    while (rem > 0u) {
        uint32_t cur_k = (rem > K) ? K : rem;
        uint32_t rem_nxt = rem - cur_k;
        x_cur += static_cast<uint64_t>(cur_k) * in_row_b;
        uint32_t cur_n = cur_k * out_stride;
        if (slot == 0u) {
            PeoDbVgatherSlotStep<UB_IN0, UB_IN1, UB_IDX, UB_OUT0, EVENT_ID0, EVENT_ID1, EVENT_ID2>(
                x_cur, z_cur, K, L, cur_n, rem_nxt);
        } else {
            PeoDbVgatherSlotStep<UB_IN1, UB_IN0, UB_IDX, UB_OUT1, EVENT_ID1, EVENT_ID0, EVENT_ID3>(
                x_cur, z_cur, K, L, cur_n, rem_nxt);
        }
        z_cur += static_cast<uint64_t>(cur_n) << 2;
        rem = rem_nxt;
        slot ^= 1u;
    }
    PeoDrainDbPipeEvents();
}

#endif  // !defined(__DAV_C220_CUBE__)

}  // namespace patch_v3
