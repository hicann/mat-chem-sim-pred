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

#include "patch_embed_overlap_vcopy_expand.h"

namespace patch_v3 {

#if !defined(__DAV_C220_CUBE__)

static __aicore__ __attribute__((always_inline)) inline void PeoVcopyRowsDb48(
    __ubuf__ uint32_t*& out_k, __ubuf__ uint32_t*& in_k,
    uint32_t count, uint32_t L, uint32_t PD, uint8_t rep8, uint8_t d_rep, uint8_t s_rep) {
    for (uint32_t k = 0u; k < count; ++k) {
        vcopy(out_k, in_k, rep8, 1, 1, d_rep, s_rep);
        in_k += L;
        out_k += PD;
    }
}

template <uint32_t UB_IN, uint32_t UB_OUT, uint32_t UB_MASK>
static __aicore__ __attribute__((always_inline)) inline void PeoVcopyOneshotDb48TwoHalf(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t in_off, uint64_t out_off,
    uint32_t my_rows, uint32_t L, uint32_t PD, uint32_t db,
    uint8_t rep8, uint8_t d_rep, uint8_t s_rep,
    uint64_t total_mask, uint32_t cid, uint32_t m_base, uint32_t m_rem) {
    uint32_t k0 = my_rows >> 1;
    uint32_t k1 = my_rows - k0;
    uint32_t in0_elems = k0 * L;
    uint32_t out0_elems = k0 * PD;
    uint32_t in0_bytes = in0_elems << 2;
    uint32_t out0_bytes = out0_elems << 2;

    copy_gm_to_ubuf(PeoUb<uint8_t, UB_IN>(), x + in_off, 0, 1, static_cast<uint16_t>(in0_elems >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(PeoUb<uint8_t, UB_IN>() + in0_bytes, x + in_off + in0_bytes,
                    0, 1, static_cast<uint16_t>((k1 * L) >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    WritePadMaskMultiOnly<UB_MASK, 16384u>(mask, total_mask, cid, m_base, m_rem);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    SetMaskU32Blocks(db);
    __ubuf__ uint32_t* in_k = PeoUb<uint32_t, UB_IN>();
    __ubuf__ uint32_t* out_k = PeoUb<uint32_t, UB_OUT>();
    PeoVcopyRowsDb48(out_k, in_k, k0, L, PD, rep8, d_rep, s_rep);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(z + out_off, PeoUb<uint8_t, UB_OUT>(), 0, 1, static_cast<uint16_t>(out0_elems >> 3), 0, 0);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    PeoVcopyRowsDb48(out_k, in_k, k1, L, PD, rep8, d_rep, s_rep);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(z + out_off + out0_bytes, PeoUb<uint8_t, UB_OUT>() + out0_bytes,
                    0, 1, static_cast<uint16_t>((k1 * PD) >> 3), 0, 0);
    pipe_barrier(PIPE_MTE3);
}

template <uint32_t UB_IN, uint32_t UB_OUT, uint32_t UB_MASK>
static __aicore__ __attribute__((always_inline)) inline void PeoVcopyOneshotDb48Single(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t in_off, uint64_t out_off,
    uint32_t L, uint32_t PD, uint32_t db, uint8_t rep8, uint8_t d_rep, uint8_t s_rep,
    uint64_t total_mask, uint32_t cid, uint32_t m_base, uint32_t m_rem) {
    copy_gm_to_ubuf(PeoUb<uint8_t, UB_IN>(), x + in_off, 0, 1, static_cast<uint16_t>(L >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    WritePadMaskMultiOnly<UB_MASK, 16384u>(mask, total_mask, cid, m_base, m_rem);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    SetMaskU32Blocks(db);
    vcopy(PeoUb<uint32_t, UB_OUT>(), PeoUb<uint32_t, UB_IN>(), rep8, 1, 1, d_rep, s_rep);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(z + out_off, PeoUb<uint8_t, UB_OUT>(), 0, 1, static_cast<uint16_t>(PD >> 3), 0, 0);
    pipe_barrier(PIPE_MTE3);
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunAlignedVcopyOneshotDb48(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t cfg0, uint64_t cfg1) {
    uint32_t L = static_cast<uint32_t>(cfg0 & 0x1FFFULL);
    uint32_t P = static_cast<uint32_t>((cfg0 >> 13) & 0x1FFFULL);
    uint32_t db = static_cast<uint32_t>((cfg0 >> 26) & 0x7FULL);
    uint32_t sb = static_cast<uint32_t>((cfg0 >> 33) & 0x7FULL);
    uint32_t r_base = static_cast<uint32_t>((cfg0 >> 40) & 0xFFFFULL);
    uint32_t r_rem = static_cast<uint32_t>((cfg0 >> 56) & 0xFFULL);
    uint64_t total_mask = cfg1 & 0x0FFFFFFFULL;
    uint32_t m_base = static_cast<uint32_t>((cfg1 >> 28) & 0xFFFFFULL);
    uint32_t m_rem = static_cast<uint32_t>((cfg1 >> 48) & 0xFFULL);
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    constexpr uint32_t UB_IN = 0u;
    constexpr uint32_t UB_OUT = 66304u;
    constexpr uint32_t UB_MASK = 175104u;

    uint32_t r_start = 0u;
    uint32_t my_rows = 0u;
    PeoCoreSliceU32(cid, r_base, r_rem, r_start, my_rows);
    if (my_rows == 0u) {
        WritePadMaskMultiOnly<UB_MASK, 16384u>(mask, total_mask, cid, m_base, m_rem);
        pipe_barrier(PIPE_MTE3);
        return;
    }

    uint32_t PD = P * (db << 3);
    uint64_t in_off = (static_cast<uint64_t>(r_start) * static_cast<uint64_t>(L)) << 2;
    uint64_t out_off = (static_cast<uint64_t>(r_start) * static_cast<uint64_t>(PD)) << 2;
    uint8_t rep8 = static_cast<uint8_t>(P);
    uint8_t d_rep = static_cast<uint8_t>(db);
    uint8_t s_rep = static_cast<uint8_t>(sb);
    if (my_rows >= 2u) {
        PeoVcopyOneshotDb48TwoHalf<UB_IN, UB_OUT, UB_MASK>(
            x, z, mask, in_off, out_off, my_rows, L, PD, db, rep8, d_rep, s_rep,
            total_mask, cid, m_base, m_rem);
        return;
    }
    PeoVcopyOneshotDb48Single<UB_IN, UB_OUT, UB_MASK>(
        x, z, mask, in_off, out_off, L, PD, db, rep8, d_rep, s_rep, total_mask, cid, m_base, m_rem);
}

template <uint32_t UB_IN_CUR, uint32_t UB_IN_NXT, uint32_t UB_OUT_CUR,
          event_t EV_IN_CUR, event_t EV_IN_NXT, event_t EV_OUT_CUR>
static __aicore__ __attribute__((always_inline)) inline void PeoVcopyStreamDb2SlotStep(
    __gm__ const uint8_t* x_cur, __gm__ uint8_t* z_cur,
    uint32_t cur_k, uint32_t nxt_k, uint32_t rem_nxt,
    uint32_t row_in_b, uint16_t out_blks, uint32_t L, uint32_t P, uint32_t S) {
    if (rem_nxt > 0u) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EV_IN_NXT);
        copy_gm_to_ubuf(PeoUb<uint8_t, UB_IN_NXT>(), const_cast<__gm__ uint8_t*>(x_cur),
                        0, 1, static_cast<uint16_t>((nxt_k * row_in_b) >> 5), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV_IN_NXT);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EV_IN_CUR);
    wait_flag(PIPE_MTE3, PIPE_V, EV_OUT_CUR);
    ExpandDb2Transposed(PeoUb<uint32_t, UB_OUT_CUR>(), PeoUb<uint32_t, UB_IN_CUR>(), cur_k, L, P, S);
    set_flag(PIPE_V, PIPE_MTE3, EV_OUT_CUR);
    wait_flag(PIPE_V, PIPE_MTE3, EV_OUT_CUR);
    copy_ubuf_to_gm(z_cur, PeoUb<uint8_t, UB_OUT_CUR>(), 0, 1, out_blks, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, EV_OUT_CUR);
    set_flag(PIPE_MTE3, PIPE_MTE2, EV_IN_CUR);
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunVcopyStreamDb2Loop(
    __gm__ const uint8_t* x_cur, __gm__ uint8_t* z_cur,
    uint32_t my_rows, uint32_t k_first, uint32_t K,
    uint32_t row_in_b, uint32_t row_out_b, uint32_t L, uint32_t P, uint32_t S) {
    constexpr uint32_t UB_IN0 = 0u;
    constexpr uint32_t UB_OUT0 = 32512u;
    constexpr uint32_t UB_IN1 = 96256u;
    constexpr uint32_t UB_OUT1 = 128768u;
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);

    uint32_t slot = 0u;
    uint32_t rem = my_rows;
    uint32_t cur_k = k_first;
    while (rem > 0u) {
        uint32_t rem_nxt = rem - cur_k;
        x_cur += static_cast<uint64_t>(cur_k) * static_cast<uint64_t>(row_in_b);
        uint32_t out_b = cur_k * row_out_b;
        uint16_t out_blks = static_cast<uint16_t>(out_b >> 5);
        uint32_t nxt_k = (rem_nxt > K) ? K : rem_nxt;
        if (slot == 0u) {
            PeoVcopyStreamDb2SlotStep<UB_IN0, UB_IN1, UB_OUT0, EVENT_ID0, EVENT_ID1, EVENT_ID2>(
                x_cur, z_cur, cur_k, nxt_k, rem_nxt, row_in_b, out_blks, L, P, S);
        } else {
            PeoVcopyStreamDb2SlotStep<UB_IN1, UB_IN0, UB_OUT1, EVENT_ID1, EVENT_ID0, EVENT_ID3>(
                x_cur, z_cur, cur_k, nxt_k, rem_nxt, row_in_b, out_blks, L, P, S);
        }
        z_cur += out_b;
        rem = rem_nxt;
        cur_k = nxt_k;
        slot ^= 1u;
    }
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    pipe_barrier(PIPE_MTE3);
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunAlignedVcopyStreamDb2(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t cfg0, uint64_t cfg1) {
    uint32_t L = static_cast<uint32_t>(cfg0 & 0x1FFFULL);
    uint32_t P = static_cast<uint32_t>((cfg0 >> 13) & 0x3FFULL);
    uint32_t S = static_cast<uint32_t>((cfg0 >> 23) & 0x1FULL) << 3;
    uint32_t K = static_cast<uint32_t>((cfg0 >> 28) & 0xFFULL);
    uint32_t r_base = static_cast<uint32_t>((cfg0 >> 36) & 0xFFFFULL);
    uint32_t r_rem = static_cast<uint32_t>((cfg0 >> 52) & 0xFFULL);
    uint32_t k_first_cfg = static_cast<uint32_t>((cfg0 >> 60) & 0xFULL);
    uint64_t total_mask = cfg1 & 0x0FFFFFFFULL;
    uint32_t m_base = static_cast<uint32_t>((cfg1 >> 28) & 0xFFFFFULL);
    uint32_t m_rem = static_cast<uint32_t>((cfg1 >> 48) & 0xFFULL);
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    constexpr uint32_t UB_IN0 = 0u;
    constexpr uint32_t UB_MASK = 192000u;

    uint32_t r_start = 0u;
    uint32_t my_rows = 0u;
    PeoCoreSliceU32(cid, r_base, r_rem, r_start, my_rows);
    if (my_rows == 0u) {
        WritePadMaskMultiOnly<UB_MASK, 4096u>(mask, total_mask, cid, m_base, m_rem);
        pipe_barrier(PIPE_MTE3);
        return;
    }

    uint32_t row_in_b = L << 2;
    uint32_t row_out_b = P << 6;
    __gm__ const uint8_t* x_cur = x + static_cast<uint64_t>(r_start) * static_cast<uint64_t>(row_in_b);
    __gm__ uint8_t* z_cur = z + static_cast<uint64_t>(r_start) * static_cast<uint64_t>(row_out_b);
    uint32_t k_first = (my_rows > K && k_first_cfg > 0u) ? k_first_cfg : ((my_rows > K) ? K : my_rows);
    if (k_first > my_rows) {
        k_first = my_rows;
    }
    copy_gm_to_ubuf(PeoUb<uint8_t, UB_IN0>(), const_cast<__gm__ uint8_t*>(x_cur),
                    0, 1, static_cast<uint16_t>((k_first * row_in_b) >> 5), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    WritePadMaskMultiOnly<UB_MASK, 4096u>(mask, total_mask, cid, m_base, m_rem);
    PeoRunVcopyStreamDb2Loop(x_cur, z_cur, my_rows, k_first, K, row_in_b, row_out_b, L, P, S);
}

struct PeoVcopyDbLayout {
    static constexpr uint32_t kIn0 = 0u;
    static constexpr uint32_t kOut0 = 31488u;
    static constexpr uint32_t kIn1 = 95232u;
    static constexpr uint32_t kOut1 = 126720u;
    static constexpr uint32_t kMask = 191488u;
};

template <uint32_t UB_IN_CUR, uint32_t UB_IN_NXT, uint32_t UB_OUT_CUR,
          event_t EV_IN_CUR, event_t EV_IN_NXT, event_t EV_OUT_CUR>
static __aicore__ __attribute__((always_inline)) inline void PeoVcopyMultirowSlotStep(
    __gm__ const uint8_t* x_cur, __gm__ uint8_t* z_cur,
    uint32_t cur_k, uint32_t rem_nxt, uint32_t K, uint32_t row_in_b, uint32_t out_b,
    uint32_t L, uint32_t P, uint32_t D, uint32_t S) {
    if (rem_nxt > 0u) {
        wait_flag(PIPE_V, PIPE_MTE2, EV_IN_NXT);
        uint32_t nxt_k = (rem_nxt > K) ? K : rem_nxt;
        CopyGmToUbB32(PeoUb<uint8_t, UB_IN_NXT>(), x_cur, nxt_k * row_in_b);
        set_flag(PIPE_MTE2, PIPE_V, EV_IN_NXT);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EV_IN_CUR);
    wait_flag(PIPE_MTE3, PIPE_V, EV_OUT_CUR);
    ExpandAlignedVcopyFast(PeoUb<uint32_t, UB_OUT_CUR>(), PeoUb<uint32_t, UB_IN_CUR>(), cur_k, L, P, D, S);
    PeoStoreSlotAndRelease<UB_OUT_CUR, EV_IN_CUR, EV_OUT_CUR>(z_cur, out_b);
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunVcopyMultirowLoop(
    __gm__ const uint8_t* x_cur, __gm__ uint8_t* z_cur,
    uint32_t my_rows, uint32_t K, uint32_t row_in_b, uint32_t row_out_b,
    uint32_t L, uint32_t P, uint32_t D, uint32_t S) {
    PeoInitDbPipeEvents();
    uint32_t slot = 0u;
    uint32_t rem = my_rows;
    while (rem > 0u) {
        uint32_t cur_k = (rem > K) ? K : rem;
        uint32_t rem_nxt = rem - cur_k;
        x_cur += static_cast<uint64_t>(cur_k) * static_cast<uint64_t>(row_in_b);
        uint32_t out_b = cur_k * row_out_b;
        if (slot == 0u) {
            PeoVcopyMultirowSlotStep<PeoVcopyDbLayout::kIn0, PeoVcopyDbLayout::kIn1, PeoVcopyDbLayout::kOut0,
                                     EVENT_ID0, EVENT_ID1, EVENT_ID2>(
                x_cur, z_cur, cur_k, rem_nxt, K, row_in_b, out_b, L, P, D, S);
        } else {
            PeoVcopyMultirowSlotStep<PeoVcopyDbLayout::kIn1, PeoVcopyDbLayout::kIn0, PeoVcopyDbLayout::kOut1,
                                     EVENT_ID1, EVENT_ID0, EVENT_ID3>(
                x_cur, z_cur, cur_k, rem_nxt, K, row_in_b, out_b, L, P, D, S);
        }
        z_cur += out_b;
        rem = rem_nxt;
        slot ^= 1u;
    }
    PeoDrainDbPipeEvents();
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunAlignedVcopyMultirow(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask,
    uint32_t R, uint32_t L, uint32_t P, uint32_t D, uint32_t S, uint32_t K,
    uint32_t r_base, uint32_t r_rem, uint32_t m_base, uint32_t m_rem) {
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    uint32_t r_start = 0u;
    uint32_t my_rows = 0u;
    PeoCoreSliceU32(cid, r_base, r_rem, r_start, my_rows);
    uint64_t total_mask = static_cast<uint64_t>(R) * static_cast<uint64_t>(P);
    if (my_rows == 0u) {
        WritePadMaskFast<PeoVcopyDbLayout::kMask, 4096u>(mask, total_mask, 0x01010101, cid, m_base, m_rem);
        pipe_barrier(PIPE_MTE3);
        return;
    }

    uint32_t row_in_b = L << 2;
    uint32_t row_out_b = (P * D) << 2;
    __gm__ const uint8_t* x_cur = x + static_cast<uint64_t>(r_start) * static_cast<uint64_t>(row_in_b);
    __gm__ uint8_t* z_cur = z + static_cast<uint64_t>(r_start) * static_cast<uint64_t>(row_out_b);
    uint32_t k0 = (my_rows > K) ? K : my_rows;
    CopyGmToUbB32(PeoUb<uint8_t, PeoVcopyDbLayout::kIn0>(), x_cur, k0 * row_in_b);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    WritePadMaskFast<PeoVcopyDbLayout::kMask, 4096u>(mask, total_mask, 0x01010101, cid, m_base, m_rem);
    PeoRunVcopyMultirowLoop(x_cur, z_cur, my_rows, K, row_in_b, row_out_b, L, P, D, S);
}

template <uint32_t UB_IN_CUR, uint32_t UB_IN_NXT, uint32_t UB_OUT_CUR,
          event_t EV_IN_CUR, event_t EV_IN_NXT, event_t EV_OUT_CUR>
static __aicore__ __attribute__((always_inline)) inline void PeoVcopySubrowSlotStep(
    GM_ADDR x, GM_ADDR z, uint64_t out_off, uint32_t out_b, uint32_t take,
    bool has_nxt, uint32_t nxt_row, uint32_t nxt_part,
    uint32_t tileP, uint32_t L, uint32_t P, uint32_t D, uint32_t S) {
    PeoSubrowPrefetchAndWait<UB_IN_NXT, EV_IN_CUR, EV_IN_NXT, EV_OUT_CUR>(
        x, has_nxt, nxt_row, nxt_part, tileP, L, P, D, S);
    ExpandAlignedVcopyFast(PeoUb<uint32_t, UB_OUT_CUR>(), PeoUb<uint32_t, UB_IN_CUR>(), 1u, 0u, take, D, S);
    PeoStoreSlotAndRelease<UB_OUT_CUR, EV_IN_CUR, EV_OUT_CUR>(z + out_off, out_b);
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunVcopySubrowLoop(
    GM_ADDR x, GM_ADDR z, uint32_t cur_row, uint32_t cur_part, uint64_t my_tasks,
    uint32_t tileP, uint32_t chunks, uint32_t L, uint32_t P, uint32_t D, uint32_t S) {
    PeoInitDbPipeEvents();
    uint32_t slot = 0u;
    for (uint64_t ti = 0ULL; ti < my_tasks; ++ti) {
        uint32_t first = cur_part * tileP;
        uint32_t take = (P - first < tileP) ? (P - first) : tileP;
        uint64_t out_off = ((static_cast<uint64_t>(cur_row) * P + first) * D) << 2;
        uint32_t out_b = (take * D) << 2;
        uint32_t nxt_row = 0u;
        uint32_t nxt_part = 0u;
        PeoNextSubrowCoords(cur_row, cur_part, chunks, nxt_row, nxt_part);
        bool has_nxt = (ti + 1ULL < my_tasks);
        if (slot == 0u) {
            PeoVcopySubrowSlotStep<PeoVcopyDbLayout::kIn0, PeoVcopyDbLayout::kIn1, PeoVcopyDbLayout::kOut0,
                                   EVENT_ID0, EVENT_ID1, EVENT_ID2>(
                x, z, out_off, out_b, take, has_nxt, nxt_row, nxt_part, tileP, L, P, D, S);
        } else {
            PeoVcopySubrowSlotStep<PeoVcopyDbLayout::kIn1, PeoVcopyDbLayout::kIn0, PeoVcopyDbLayout::kOut1,
                                   EVENT_ID1, EVENT_ID0, EVENT_ID3>(
                x, z, out_off, out_b, take, has_nxt, nxt_row, nxt_part, tileP, L, P, D, S);
        }
        cur_row = nxt_row;
        cur_part = nxt_part;
        slot ^= 1u;
    }
    PeoDrainDbPipeEvents();
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunAlignedVcopySubrow(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask,
    uint32_t R, uint32_t L, uint32_t P, uint32_t D, uint32_t S,
    uint32_t tileP, uint32_t chunks,
    uint32_t t_base, uint32_t t_rem, uint32_t m_base, uint32_t m_rem) {
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    uint64_t t_start = 0ULL;
    uint64_t my_tasks = 0ULL;
    PeoCoreSliceU64(cid, t_base, t_rem, t_start, my_tasks);
    uint64_t total_mask = static_cast<uint64_t>(R) * static_cast<uint64_t>(P);
    if (my_tasks == 0ULL) {
        WritePadMaskFast<PeoVcopyDbLayout::kMask, 4096u>(mask, total_mask, 0x01010101, cid, m_base, m_rem);
        pipe_barrier(PIPE_MTE3);
        return;
    }

    uint32_t cur_row = static_cast<uint32_t>(t_start / chunks);
    uint32_t cur_part = static_cast<uint32_t>(t_start % chunks);
    PeoSubrowLoadTile<PeoVcopyDbLayout::kIn0>(x, cur_row, cur_part, tileP, L, P, D, S);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    WritePadMaskFast<PeoVcopyDbLayout::kMask, 4096u>(mask, total_mask, 0x01010101, cid, m_base, m_rem);
    PeoRunVcopySubrowLoop(x, z, cur_row, cur_part, my_tasks, tileP, chunks, L, P, D, S);
}

#endif  // !defined(__DAV_C220_CUBE__)

}  // namespace patch_v3
