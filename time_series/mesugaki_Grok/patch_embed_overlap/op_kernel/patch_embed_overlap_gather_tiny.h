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

#include "patch_embed_overlap_idx.h"

namespace patch_v3 {

#if !defined(__DAV_C220_CUBE__)

template <uint32_t UB_IN, uint32_t UB_MASK, bool DEFER_MASK_STORE>
static __aicore__ __attribute__((always_inline)) inline uint32_t PeoTinyGatherStartLoadAndMask(
    GM_ADDR x, GM_ADDR mask, uint32_t R, uint32_t L, uint32_t P) {
    CopyGmToUbB32(PeoUb<uint8_t, UB_IN>(), x, (R * L) << 2);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    uint32_t rp = R * P;
    set_vector_mask(0ULL, ~0ULL);
    uint8_t mreps = static_cast<uint8_t>((rp + 255u) >> 8);
    vector_dup(PeoUb<int32_t, UB_MASK>(), 0x01010101, mreps, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    if constexpr (!DEFER_MASK_STORE) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        CopyUbToGmB8(mask, PeoUb<uint8_t, UB_MASK>(), rp);
    }
    return rp;
}

template <uint32_t UB_IN, uint32_t UB_IDX, uint32_t UB_OUT>
static __aicore__ __attribute__((always_inline)) inline void PeoGatherRowsFullAndRem(
    uint32_t R, uint32_t PD, uint32_t l4) {
    uint32_t full64 = PD >> 6;
    uint32_t rem = PD & 63u;
    if (full64 > 0u) {
        set_vector_mask(0ULL, ~0ULL);
        __ubuf__ uint32_t* out_r = PeoUb<uint32_t, UB_OUT>();
        uint32_t base_r = UB_IN;
        uint8_t f64 = static_cast<uint8_t>(full64);
        for (uint32_t r = 0u; r < R; ++r, out_r += PD, base_r += l4) {
            vgather(out_r, PeoUb<uint32_t, UB_IDX>(), base_r, 8u, f64);
        }
    }
    if (rem > 0u) {
        uint32_t off = full64 << 6;
        set_vector_mask(0ULL, (1ULL << rem) - 1ULL);
        __ubuf__ uint32_t* out_r = PeoUb<uint32_t, UB_OUT>() + off;
        __ubuf__ uint32_t* idx_t = PeoUb<uint32_t, UB_IDX>() + off;
        uint32_t base_r = UB_IN;
        for (uint32_t r = 0u; r < R; ++r, out_r += PD, base_r += l4) {
            vgather(out_r, idx_t, base_r, 8u, 1u);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunGatherTinyMicro(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask,
    uint32_t R, uint32_t L, uint32_t P, uint32_t D, uint32_t S) {
    constexpr uint32_t UB_IN = 0u;
    constexpr uint32_t UB_IDX = 4864u;
    constexpr uint32_t UB_OUT = 5120u;
    constexpr uint32_t UB_MASK = 8192u;

    copy_gm_to_ubuf_align_b32(PeoUb<uint8_t, UB_IN>(), x, 0, 1, (R * L) << 2, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    uint64_t w = 0x0101010101010101ULL;
    __ubuf__ uint64_t* m64 = PeoUb<uint64_t, UB_MASK>();
    m64[0] = w;
    uint32_t rp = R * P;
    if (rp > 8u) {
        m64[1] = w; m64[2] = w; m64[3] = w;
        m64[4] = w; m64[5] = w; m64[6] = w; m64[7] = w;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b8(mask, PeoUb<uint8_t, UB_MASK>(), 0, 1, rp, 0, 0, 0, 0);

    uint32_t N = rp * D;
    PeoFillTinyMicroIdx<UB_IDX>(R, L, P, D, S);
    set_flag(PIPE_S, PIPE_V, EVENT_ID5);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    uint64_t mlo = (N >= 64u) ? ~0ULL : ((1ULL << N) - 1ULL);
    set_vector_mask(0ULL, mlo);
    vgather(PeoUb<uint32_t, UB_OUT>(), PeoUb<uint32_t, UB_IDX>(), UB_IN, 8u, 1u);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    CopyUbToGmB32(z, PeoUb<uint8_t, UB_OUT>(), N << 2);
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunGatherTinyD8P64(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t cfg) {
    uint32_t R = static_cast<uint32_t>(cfg & 0xFFFULL);
    uint32_t L = static_cast<uint32_t>((cfg >> 12) & 0x1FFFULL);
    uint32_t P = static_cast<uint32_t>((cfg >> 25) & 0xFFULL);
    uint32_t S = static_cast<uint32_t>((cfg >> 33) & 0x3FFULL);
    constexpr uint32_t UB_IN = 0u;
    constexpr uint32_t UB_IDX = 33536u;
    constexpr uint32_t UB_OUT = 66560u;
    constexpr uint32_t UB_MASK = 100352u;

    uint32_t rp = PeoTinyGatherStartLoadAndMask<UB_IN, UB_MASK, false>(x, mask, R, L, P);
    BuildIdxD8P64Row0Vadds<UB_IDX>(P, S);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    PeoGatherRowsFullAndRem<UB_IN, UB_IDX, UB_OUT>(R, P << 3, L << 2);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    CopyUbToGmB32(z, PeoUb<uint8_t, UB_OUT>(), (rp << 3) << 2);
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunGatherTinyD8(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t cfg) {
    uint32_t R = static_cast<uint32_t>(cfg & 0xFFFULL);
    uint32_t L = static_cast<uint32_t>((cfg >> 12) & 0x1FFFULL);
    uint32_t P = static_cast<uint32_t>((cfg >> 25) & 0xFFFULL);
    uint32_t D = static_cast<uint32_t>((cfg >> 37) & 0x7FULL) << 3;
    uint32_t S = static_cast<uint32_t>((cfg >> 44) & 0x3FFULL);
    constexpr uint32_t UB_IN = 0u;
    constexpr uint32_t UB_IDX = 33536u;
    constexpr uint32_t UB_OUT = 66560u;
    constexpr uint32_t UB_MASK = 100352u;

    uint32_t rp = PeoTinyGatherStartLoadAndMask<UB_IN, UB_MASK, false>(x, mask, R, L, P);
    BuildIdxD8Vadds<UB_IDX>(R, L, P, D, S);
    uint32_t N = rp * D;
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    VgatherExact(PeoUb<uint32_t, UB_OUT>(), PeoUb<uint32_t, UB_IDX>(), UB_IN, N);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    CopyUbToGmB32(z, PeoUb<uint8_t, UB_OUT>(), N << 2);
    pipe_barrier(PIPE_MTE3);
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunGatherTinyPd8(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t cfg) {
    uint32_t R = static_cast<uint32_t>(cfg & 0xFFFULL);
    uint32_t L = static_cast<uint32_t>((cfg >> 12) & 0x1FFFULL);
    uint32_t P = static_cast<uint32_t>((cfg >> 25) & 0x3FFULL);
    uint32_t D = static_cast<uint32_t>((cfg >> 35) & 0x3FFULL);
    uint32_t S = static_cast<uint32_t>((cfg >> 45) & 0x3FFULL);
    constexpr uint32_t UB_IN = 0u;
    constexpr uint32_t UB_IDX = 33536u;
    constexpr uint32_t UB_OUT = 66560u;
    constexpr uint32_t UB_MASK = 100352u;

    uint32_t rp = PeoTinyGatherStartLoadAndMask<UB_IN, UB_MASK, true>(x, mask, R, L, P);
    PeoFillTinyRowIdx<UB_IDX>(P, D, S);
    set_flag(PIPE_S, PIPE_V, EVENT_ID5);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    CopyUbToGmB8(mask, PeoUb<uint8_t, UB_MASK>(), rp);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    uint32_t PD = P * D;
    uint32_t l4 = L << 2;
    if (__builtin_expect(PD <= 64u, 1)) {
        uint64_t mlo = (PD == 64u) ? ~0ULL : ((1ULL << PD) - 1ULL);
        set_vector_mask(0ULL, mlo);
        __ubuf__ uint32_t* out_r = PeoUb<uint32_t, UB_OUT>();
        uint32_t base_r = UB_IN;
        for (uint32_t r = 0u; r < R; ++r, out_r += PD, base_r += l4) {
            vgather(out_r, PeoUb<uint32_t, UB_IDX>(), base_r, 8u, 1u);
        }
    } else {
        PeoGatherRowsFullAndRem<UB_IN, UB_IDX, UB_OUT>(R, PD, l4);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (__builtin_expect((reinterpret_cast<uint64_t>(z) & 31ULL) == 0ULL, 1)) {
        copy_ubuf_to_gm(z, PeoUb<uint8_t, UB_OUT>(), 0, 1, static_cast<uint16_t>((R * PD) >> 3), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(z, PeoUb<uint8_t, UB_OUT>(), 0, 1, (R * PD) << 2, 0, 0, 0, 0);
    }
}

#endif  // !defined(__DAV_C220_CUBE__)

}  // namespace patch_v3
