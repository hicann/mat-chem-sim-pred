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

template <uint32_t UB_MASK>
static __aicore__ __attribute__((always_inline)) inline uint32_t PeoPadTinyEmitMaskAndFill(
    GM_ADDR mask, uint32_t L, uint32_t is_last) {
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    PeoUb<uint32_t, UB_MASK>()[0] = 0u;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b8(mask, PeoUb<uint8_t, UB_MASK>(), 0, 1, 1u, 0, 0, 0, 0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    __ubuf__ uint32_t* data = PeoUb<uint32_t, 0u>();
    return is_last ? data[L - 1u] : 0u;
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunPadTinySmall(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint32_t L, uint32_t D, uint32_t is_last) {
    constexpr uint32_t UB_MASK = 512u;
    copy_gm_to_ubuf_align_b32(PeoUb<uint8_t, 0u>(), x, 0, 1, L << 2, 0, 0, 0, 0);
    uint32_t fill = PeoPadTinyEmitMaskAndFill<UB_MASK>(mask, L, is_last);
    __ubuf__ uint32_t* data = PeoUb<uint32_t, 0u>();
    for (uint32_t i = L; i < D; ++i) {
        data[i] = fill;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(z, PeoUb<uint8_t, 0u>(), 0, 1, D << 2, 0, 0, 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunPadTinyWide(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t cfg) {
    uint32_t L = static_cast<uint32_t>(cfg & 0xFFFFULL);
    uint32_t D = static_cast<uint32_t>((cfg >> 16) & 0xFFFFULL);
    uint32_t is_last = static_cast<uint32_t>((cfg >> 32) & 1ULL);
    constexpr uint32_t UB_MASK = 16640u;
    CopyGmToUbB32(PeoUb<uint8_t, 0u>(), x, L << 2);
    uint32_t fill = PeoPadTinyEmitMaskAndFill<UB_MASK>(mask, L, is_last);
    __ubuf__ uint32_t* data = PeoUb<uint32_t, 0u>();
    uint32_t next8 = (L + 7u) & ~7u;
    if (next8 > D) {
        next8 = D;
    }
    for (uint32_t i = L; i < next8; ++i) {
        data[i] = fill;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    if (next8 < D) {
        uint32_t reps = ((D - next8) + 63u) >> 6;
        set_vector_mask(0ULL, ~0ULL);
        vector_dup(PeoUb<int32_t, 0u>() + next8, static_cast<int32_t>(fill),
                   static_cast<uint8_t>(reps), 1, 1, 8, 8);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    CopyUbToGmB32(z, PeoUb<uint8_t, 0u>(), D << 2);
    pipe_barrier(PIPE_MTE3);
}

template <uint32_t UB_IDX, uint32_t UB_OUT0, uint32_t UB_OUT1>
static __aicore__ __attribute__((always_inline)) inline void PeoBuildPadIdxBase(
    uint32_t padN, uint32_t D, float invD, uint8_t reps) {
    BuildIotaVadds<UB_OUT0>(padN);
    set_vector_mask(0ULL, ~0ULL);
    vconv_s322f32r(PeoUb<float, UB_OUT1>(), PeoUb<int32_t, UB_OUT0>(), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    PeoIdxDivFloorF32<UB_IDX, UB_OUT0>(PeoUb<float, UB_OUT1>(), invD, reps);
    vmuls(PeoUb<float, UB_IDX>(), PeoUb<float, UB_OUT0>(), -U32ToF32(D), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(PeoUb<float, UB_OUT1>(), PeoUb<float, UB_OUT1>(), PeoUb<float, UB_IDX>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <uint32_t UB_OUT0, uint32_t UB_OUT1, uint32_t UB_CONST>
static __aicore__ __attribute__((always_inline)) inline void PeoFinalizePadIdxLast(
    uint32_t L, uint8_t reps) {
    vector_dup(PeoUb<float, UB_CONST>(), U32ToF32(L - 1u), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmin(PeoUb<float, UB_OUT1>(), PeoUb<float, UB_OUT1>(), PeoUb<float, UB_CONST>(), reps, 1, 1, 1, 8, 8, 0);
    vmuls(PeoUb<float, UB_OUT0>(), PeoUb<float, UB_OUT0>(), U32ToF32(L), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(PeoUb<float, UB_OUT1>(), PeoUb<float, UB_OUT0>(), PeoUb<float, UB_OUT1>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <uint32_t UB_IDX, uint32_t UB_OUT0, uint32_t UB_OUT1, uint32_t UB_CONST, uint32_t UB_C1>
static __aicore__ __attribute__((always_inline)) inline void PeoFinalizePadIdxZero(
    uint32_t L, uint32_t zero_elem, uint8_t reps) {
    vector_dup(PeoUb<float, UB_CONST>(), 1.0f, 1, 1, 1, 8, 8);
    vector_dup(PeoUb<float, UB_C1>(), 0.0f, 1, 1, 1, 8, 8);
    vmuls(PeoUb<float, UB_IDX>(), PeoUb<float, UB_OUT1>(), -1.0f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(PeoUb<float, UB_IDX>(), PeoUb<float, UB_IDX>(), U32ToF32(L), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmin(PeoUb<float, UB_IDX>(), PeoUb<float, UB_IDX>(), PeoUb<float, UB_CONST>(), reps, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vmax(PeoUb<float, UB_IDX>(), PeoUb<float, UB_IDX>(), PeoUb<float, UB_C1>(), reps, 1, 1, 1, 8, 8, 0);
    vmuls(PeoUb<float, UB_OUT0>(), PeoUb<float, UB_OUT0>(), U32ToF32(L), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(PeoUb<float, UB_OUT1>(), PeoUb<float, UB_OUT0>(), PeoUb<float, UB_OUT1>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    float fz = U32ToF32(zero_elem);
    vadds(PeoUb<float, UB_OUT1>(), PeoUb<float, UB_OUT1>(), -fz, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(PeoUb<float, UB_OUT1>(), PeoUb<float, UB_OUT1>(), PeoUb<float, UB_IDX>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(PeoUb<float, UB_OUT1>(), PeoUb<float, UB_OUT1>(), fz, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

template <uint32_t UB_IDX, uint32_t UB_OUT0, uint32_t UB_OUT1, uint32_t UB_CONST, uint32_t UB_C1>
static __aicore__ __attribute__((always_inline)) inline void PeoBuildPadGatherIdx(
    uint32_t K, uint32_t L, uint32_t D, uint32_t is_last, uint32_t zero_elem, float invD) {
    uint32_t padN = (K * D + 63u) & ~63u;
    uint8_t reps = static_cast<uint8_t>(padN >> 6);
    PeoBuildPadIdxBase<UB_IDX, UB_OUT0, UB_OUT1>(padN, D, invD, reps);
    if (is_last != 0u) {
        PeoFinalizePadIdxLast<UB_OUT0, UB_OUT1, UB_CONST>(L, reps);
    } else {
        PeoFinalizePadIdxZero<UB_IDX, UB_OUT0, UB_OUT1, UB_CONST, UB_C1>(L, zero_elem, reps);
    }
    vconv_f322s32r(PeoUb<int32_t, UB_OUT0>(), PeoUb<float, UB_OUT1>(), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vshl(PeoUb<uint32_t, UB_IDX>(), PeoUb<uint32_t, UB_OUT0>(), 2u, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunPadGeneral(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask,
    uint32_t R, uint32_t L, uint32_t D, uint32_t is_last, uint32_t K,
    uint32_t r_base, uint32_t r_rem, uint32_t m_base, uint32_t m_rem, float invD) {
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    constexpr uint32_t UB_IN0 = 0u;
    constexpr uint32_t UB_IN1 = 32768u;
    constexpr uint32_t UB_IDX = 66304u;
    constexpr uint32_t UB_OUT0 = 99328u;
    constexpr uint32_t UB_OUT1 = 132096u;
    constexpr uint32_t UB_MASK = 165888u;
    constexpr uint32_t UB_CONST = 182272u;
    constexpr uint32_t UB_C1 = 182784u;

    uint32_t r_start = 0u;
    uint32_t my_rows = 0u;
    PeoCoreSliceU32(cid, r_base, r_rem, r_start, my_rows);
    if (my_rows == 0u) {
        WritePadMaskFast<UB_MASK, 16384u>(mask, R, 0, cid, m_base, m_rem);
        pipe_barrier(PIPE_MTE3);
        return;
    }
    if (K > my_rows) {
        K = my_rows;
    }
    __gm__ const uint8_t* x_cur = x + static_cast<uint64_t>(r_start) * (static_cast<uint64_t>(L) << 2);
    __gm__ uint8_t* z_cur = z + static_cast<uint64_t>(r_start) * (static_cast<uint64_t>(D) << 2);

    uint32_t zero_elem = (K * L + 7u) & ~7u;
    if (is_last == 0u) {
        PeoUb<uint32_t, UB_IN0>()[zero_elem] = 0u;
        PeoUb<uint32_t, UB_IN1>()[zero_elem] = 0u;
        set_flag(PIPE_S, PIPE_V, EVENT_ID5);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
    }

    CopyGmToUbB32(PeoUb<uint8_t, UB_IN0>(), x_cur, K * L * 4u);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    WritePadMaskFast<UB_MASK, 16384u>(mask, R, 0, cid, m_base, m_rem);
    PeoBuildPadGatherIdx<UB_IDX, UB_OUT0, UB_OUT1, UB_CONST, UB_C1>(K, L, D, is_last, zero_elem, invD);
    PeoRunDbVgatherMultirowLoop<UB_IN0, UB_IN1, UB_IDX, UB_OUT0, UB_OUT1>(x_cur, z_cur, my_rows, K, L, D);
}

#endif  // !defined(__DAV_C220_CUBE__)

}  // namespace patch_v3
