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
#include "patch_embed_overlap_vcopy_expand.h"

namespace patch_v3 {

#if !defined(__DAV_C220_CUBE__)

static __aicore__ __attribute__((always_inline)) inline void PeoUnpackD8P64Cfg(
    uint64_t cfg0, uint64_t cfg1,
    uint32_t& L, uint32_t& P, uint32_t& S, uint32_t& r_base, uint32_t& r_rem,
    uint64_t& total_mask, uint32_t& m_base, uint32_t& m_rem) {
    L = static_cast<uint32_t>(cfg0 & 0x1FFFULL);
    P = static_cast<uint32_t>((cfg0 >> 13) & 0xFFULL);
    S = static_cast<uint32_t>((cfg0 >> 21) & 0x3FFULL);
    r_base = static_cast<uint32_t>((cfg0 >> 31) & 0x1FFFULL);
    r_rem = static_cast<uint32_t>((cfg0 >> 44) & 0xFFULL);
    total_mask = cfg1 & 0x0FFFFFFFULL;
    m_base = static_cast<uint32_t>((cfg1 >> 28) & 0xFFFFFULL);
    m_rem = static_cast<uint32_t>((cfg1 >> 48) & 0xFFULL);
}

static __aicore__ __attribute__((always_inline)) inline void PeoGatherD8P64StageBody(
    __ubuf__ uint32_t* op, __ubuf__ uint32_t* idx_u32, uint32_t br,
    uint32_t ks, uint32_t PD, uint32_t l4, uint32_t pd4, uint32_t l4x4,
    uint32_t f64_4, uint32_t rem_4, uint8_t rep4) {
    if (ks < 4u) {
        VgatherExact(op, idx_u32, br, ks * PD);
        return;
    }
    if (f64_4 > 0u) {
        set_vector_mask(0ULL, ~0ULL);
        __ubuf__ uint32_t* op_c = op;
        uint32_t br_c = br;
        for (uint32_t k = 0u; k + 4u <= ks; k += 4u, op_c += pd4, br_c += l4x4) {
            vgather(op_c, idx_u32, br_c, 8u, rep4);
        }
    }
    if (rem_4 > 0u) {
        uint32_t off = f64_4 << 6;
        set_vector_mask(0ULL, (1ULL << rem_4) - 1ULL);
        __ubuf__ uint32_t* op_c = op + off;
        __ubuf__ uint32_t* ip_c = idx_u32 + off;
        uint32_t br_c = br;
        for (uint32_t k = 0u; k + 4u <= ks; k += 4u, op_c += pd4, br_c += l4x4) {
            vgather(op_c, ip_c, br_c, 8u, 1u);
        }
    }
    uint32_t done_s = ks & ~3u;
    if (done_s < ks) {
        VgatherExact(op + done_s * PD, idx_u32, br + done_s * l4, (ks - done_s) * PD);
    }
}

template <uint32_t UB_IDX>
static __aicore__ __attribute__((always_inline)) inline void PeoBuild4RowIdxD8P64(
    uint32_t P, uint32_t S, uint32_t PD, uint32_t l4) {
    BuildIdxD8P64Row0Vadds<UB_IDX>(P, S);
    __ubuf__ int32_t* idst = PeoUb<int32_t, UB_IDX>();
    int32_t l4s = static_cast<int32_t>(l4);
    VaddsI32Disjoint(idst + PD, idst, l4s, PD);
    VaddsI32Disjoint(idst + (PD << 1), idst, l4s << 1, PD);
    VaddsI32Disjoint(idst + PD * 3u, idst, l4s * 3, PD);
    pipe_barrier(PIPE_V);
}

template <uint32_t UB_IN, uint32_t UB_IDX, uint32_t UB_OUT, uint32_t UB_MASK>
static __aicore__ __attribute__((always_inline)) inline void PeoGatherD8P64Overlapped4Plus(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t in_off, uint64_t out_off,
    uint32_t my_rows, uint32_t P, uint32_t S, uint32_t PD, uint32_t l4,
    uint64_t total_mask, uint32_t cid, uint32_t m_base, uint32_t m_rem) {
    uint32_t k0 = (my_rows >= 8u) ? ((my_rows >> 1) & ~3u) : (my_rows >> 1);
    uint32_t k1 = my_rows - k0;
    uint32_t in0_b = k0 * l4;
    uint32_t out0_e = k0 * PD;
    uint32_t out0_b = out0_e << 2;
    uint32_t in1_ub = (in0_b + 31u) & ~31u;

    CopyGmToUbB32(PeoUb<uint8_t, UB_IN>(), x + in_off, in0_b);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    CopyGmToUbB32(PeoUb<uint8_t, UB_IN>() + in1_ub, x + in_off + in0_b, k1 * l4);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    WritePadMaskMultiOnly<UB_MASK, 16384u>(mask, total_mask, cid, m_base, m_rem);
    PeoBuild4RowIdxD8P64<UB_IDX>(P, S, PD, l4);

    uint32_t pd4 = PD << 2;
    uint32_t l4x4 = l4 << 2;
    uint32_t f64_4 = pd4 >> 6;
    uint32_t rem_4 = pd4 & 63u;
    uint8_t rep4 = static_cast<uint8_t>(f64_4);
    __ubuf__ uint32_t* idx_u32 = PeoUb<uint32_t, UB_IDX>();

    for (uint32_t stage = 0u; stage < 2u; ++stage) {
        uint32_t ks = (stage == 0u) ? k0 : k1;
        __ubuf__ uint32_t* op = (stage == 0u) ? PeoUb<uint32_t, UB_OUT>() : (PeoUb<uint32_t, UB_OUT>() + out0_e);
        uint32_t br = (stage == 0u) ? UB_IN : (UB_IN + in1_ub);
        if (stage == 0u) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        } else {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }
        PeoGatherD8P64StageBody(op, idx_u32, br, ks, PD, l4, pd4, l4x4, f64_4, rem_4, rep4);
        if (stage == 0u) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            CopyUbToGmB32(z + out_off, PeoUb<uint8_t, UB_OUT>(), out0_b);
        } else {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            CopyUbToGmB32(z + out_off + out0_b, PeoUb<uint8_t, UB_OUT>() + out0_b, (k1 * PD) << 2);
        }
    }
}

template <uint32_t UB_IN, uint32_t UB_IDX, uint32_t UB_OUT, uint32_t UB_MASK>
static __aicore__ __attribute__((always_inline)) inline void PeoGatherD8P64SmallRows(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t in_off, uint64_t out_off,
    uint32_t my_rows, uint32_t P, uint32_t S, uint32_t PD, uint32_t l4,
    uint64_t total_mask, uint32_t cid, uint32_t m_base, uint32_t m_rem) {
    uint32_t cur_n = my_rows * PD;
    CopyGmToUbB32(PeoUb<uint8_t, UB_IN>(), x + in_off, my_rows * l4);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    WritePadMaskMultiOnly<UB_MASK, 16384u>(mask, total_mask, cid, m_base, m_rem);
    BuildIdxD8P64Row0Vadds<UB_IDX>(P, S);
    if (my_rows > 1u) {
        __ubuf__ int32_t* idst = PeoUb<int32_t, UB_IDX>();
        int32_t l4s = static_cast<int32_t>(l4);
        for (uint32_t m = 1u; m < my_rows; ++m) {
            VaddsI32Disjoint(idst + m * PD, idst, l4s * static_cast<int32_t>(m), PD);
        }
        pipe_barrier(PIPE_V);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    VgatherExact(PeoUb<uint32_t, UB_OUT>(), PeoUb<uint32_t, UB_IDX>(), UB_IN, cur_n);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    CopyUbToGmB32(z + out_off, PeoUb<uint8_t, UB_OUT>(), cur_n << 2);
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunGatherD8OneshotCore(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask,
    uint32_t L, uint32_t P, uint32_t S, uint32_t r_start, uint32_t my_rows,
    uint64_t total_mask, uint32_t cid, uint32_t m_base, uint32_t m_rem) {
    constexpr uint32_t UB_IN = 0u;
    constexpr uint32_t UB_IDX = 66304u;
    constexpr uint32_t UB_OUT = 74752u;
    constexpr uint32_t UB_MASK = 164864u;
    if (my_rows == 0u) {
        WritePadMaskMultiOnly<UB_MASK, 16384u>(mask, total_mask, cid, m_base, m_rem);
        pipe_barrier(PIPE_MTE3);
        return;
    }
    uint32_t PD = P << 3;
    uint32_t l4 = L << 2;
    uint64_t in_off = static_cast<uint64_t>(r_start) * static_cast<uint64_t>(l4);
    uint64_t out_off = (static_cast<uint64_t>(r_start) * static_cast<uint64_t>(PD)) << 2;
    if (my_rows >= 4u) {
        PeoGatherD8P64Overlapped4Plus<UB_IN, UB_IDX, UB_OUT, UB_MASK>(
            x, z, mask, in_off, out_off, my_rows, P, S, PD, l4, total_mask, cid, m_base, m_rem);
        return;
    }
    PeoGatherD8P64SmallRows<UB_IN, UB_IDX, UB_OUT, UB_MASK>(
        x, z, mask, in_off, out_off, my_rows, P, S, PD, l4, total_mask, cid, m_base, m_rem);
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunGatherD8OneshotP64(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t cfg0, uint64_t cfg1) {
    uint32_t L = 0u, P = 0u, S = 0u, r_base = 0u, r_rem = 0u, m_base = 0u, m_rem = 0u;
    uint64_t total_mask = 0ULL;
    PeoUnpackD8P64Cfg(cfg0, cfg1, L, P, S, r_base, r_rem, total_mask, m_base, m_rem);
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    uint32_t r_start = 0u;
    uint32_t my_rows = 0u;
    PeoCoreSliceU32(cid, r_base, r_rem, r_start, my_rows);
    PeoRunGatherD8OneshotCore(x, z, mask, L, P, S, r_start, my_rows, total_mask, cid, m_base, m_rem);
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunGatherD8GroupedP64(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t cfg0, uint64_t cfg1) {
    uint32_t L = 0u, P = 0u, S = 0u, r_base = 0u, r_rem = 0u, m_base = 0u, m_rem = 0u;
    uint64_t total_mask = 0ULL;
    PeoUnpackD8P64Cfg(cfg0, cfg1, L, P, S, r_base, r_rem, total_mask, m_base, m_rem);
    uint32_t padding_rows = static_cast<uint32_t>((cfg0 >> 52) & 7ULL);
    uint32_t last_core = static_cast<uint32_t>(cfg0 >> 56);
    uint32_t group_shift = 2u + (P & 1u);
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    uint32_t g_start = 0u;
    uint32_t g_cnt = 0u;
    PeoCoreSliceU32(cid, r_base, r_rem, g_start, g_cnt);
    uint32_t r_start = g_start << group_shift;
    uint32_t my_rows = g_cnt << group_shift;
    if (cid == last_core) {
        my_rows -= padding_rows;
    }
    PeoRunGatherD8OneshotCore(x, z, mask, L, P, S, r_start, my_rows, total_mask, cid, m_base, m_rem);
}

struct PeoGatherDbLayout {
    static constexpr uint32_t kIn0 = 0u;
    static constexpr uint32_t kIn1 = 32768u;
    static constexpr uint32_t kIdx = 66304u;
    static constexpr uint32_t kOut0 = 99328u;
    static constexpr uint32_t kOut1 = 132096u;
    static constexpr uint32_t kMask = 165888u;
};

template <bool USE_GENERAL_IDX>
static __aicore__ __attribute__((always_inline)) inline void PeoRunGatherMultirowImpl(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask,
    uint32_t R, uint32_t L, uint32_t P, uint32_t D, uint32_t S, uint32_t K,
    uint32_t r_base, uint32_t r_rem, uint32_t m_base, uint32_t m_rem,
    float invPD, float invD) {
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    uint32_t r_start = 0u;
    uint32_t my_rows = 0u;
    PeoCoreSliceU32(cid, r_base, r_rem, r_start, my_rows);
    uint64_t total_mask = static_cast<uint64_t>(R) * static_cast<uint64_t>(P);
    if (my_rows == 0u) {
        WritePadMaskFast<PeoGatherDbLayout::kMask, 16384u>(mask, total_mask, 0x01010101, cid, m_base, m_rem);
        pipe_barrier(PIPE_MTE3);
        return;
    }
    if (K > my_rows) {
        K = my_rows;
    }
    uint32_t PD = P * D;
    __gm__ const uint8_t* x_cur = x + static_cast<uint64_t>(r_start) * (static_cast<uint64_t>(L) << 2);
    __gm__ uint8_t* z_cur = z + static_cast<uint64_t>(r_start) * (static_cast<uint64_t>(PD) << 2);

    CopyGmToUbB32(PeoUb<uint8_t, PeoGatherDbLayout::kIn0>(), x_cur, K * L * 4u);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    WritePadMaskFast<PeoGatherDbLayout::kMask, 16384u>(mask, total_mask, 0x01010101, cid, m_base, m_rem);
    if constexpr (USE_GENERAL_IDX) {
        BuildIdxGeneralPipeV<PeoGatherDbLayout::kIdx, PeoGatherDbLayout::kOut0, PeoGatherDbLayout::kOut1>(
            K, L, P, D, S, invPD, invD);
    } else {
        BuildIdxD8Vadds<PeoGatherDbLayout::kIdx>(K, L, P, D, S);
    }
    PeoRunDbVgatherMultirowLoop<PeoGatherDbLayout::kIn0, PeoGatherDbLayout::kIn1, PeoGatherDbLayout::kIdx,
                                PeoGatherDbLayout::kOut0, PeoGatherDbLayout::kOut1>(
        x_cur, z_cur, my_rows, K, L, PD);
}

template <uint32_t UB_IN_CUR, uint32_t UB_IN_NXT, uint32_t UB_IDX, uint32_t UB_OUT_CUR,
          event_t EV_IN_CUR, event_t EV_IN_NXT, event_t EV_OUT_CUR>
static __aicore__ __attribute__((always_inline)) inline void PeoGatherSubrowSlotStep(
    GM_ADDR x, GM_ADDR z, uint64_t out_off, uint32_t cur_n,
    bool has_nxt, uint32_t nxt_row, uint32_t nxt_part,
    uint32_t tileP, uint32_t L, uint32_t P, uint32_t D, uint32_t S) {
    PeoSubrowPrefetchAndWait<UB_IN_NXT, EV_IN_CUR, EV_IN_NXT, EV_OUT_CUR>(
        x, has_nxt, nxt_row, nxt_part, tileP, L, P, D, S);
    VgatherExact(PeoUb<uint32_t, UB_OUT_CUR>(), PeoUb<uint32_t, UB_IDX>(), UB_IN_CUR, cur_n);
    PeoStoreSlotAndRelease<UB_OUT_CUR, EV_IN_CUR, EV_OUT_CUR>(z + out_off, cur_n << 2);
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunGatherSubrowLoop(
    GM_ADDR x, GM_ADDR z, uint32_t cur_row, uint32_t cur_part, uint64_t my_tasks,
    uint32_t tileP, uint32_t chunks, uint32_t L, uint32_t P, uint32_t D, uint32_t S) {
    PeoInitDbPipeEvents();
    uint32_t slot = 0u;
    for (uint64_t ti = 0ULL; ti < my_tasks; ++ti) {
        uint32_t first = cur_part * tileP;
        uint32_t take = (P - first < tileP) ? (P - first) : tileP;
        uint32_t cur_n = take * D;
        uint64_t out_off = ((static_cast<uint64_t>(cur_row) * P + first) * D) << 2;
        uint32_t nxt_row = 0u;
        uint32_t nxt_part = 0u;
        PeoNextSubrowCoords(cur_row, cur_part, chunks, nxt_row, nxt_part);
        bool has_nxt = (ti + 1ULL < my_tasks);
        if (slot == 0u) {
            PeoGatherSubrowSlotStep<PeoGatherDbLayout::kIn0, PeoGatherDbLayout::kIn1, PeoGatherDbLayout::kIdx,
                                    PeoGatherDbLayout::kOut0, EVENT_ID0, EVENT_ID1, EVENT_ID2>(
                x, z, out_off, cur_n, has_nxt, nxt_row, nxt_part, tileP, L, P, D, S);
        } else {
            PeoGatherSubrowSlotStep<PeoGatherDbLayout::kIn1, PeoGatherDbLayout::kIn0, PeoGatherDbLayout::kIdx,
                                    PeoGatherDbLayout::kOut1, EVENT_ID1, EVENT_ID0, EVENT_ID3>(
                x, z, out_off, cur_n, has_nxt, nxt_row, nxt_part, tileP, L, P, D, S);
        }
        cur_row = nxt_row;
        cur_part = nxt_part;
        slot ^= 1u;
    }
    PeoDrainDbPipeEvents();
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunGatherGeneralSubrow(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask,
    uint32_t R, uint32_t L, uint32_t P, uint32_t D, uint32_t S,
    uint32_t tileP, uint32_t chunks,
    uint32_t t_base, uint32_t t_rem, uint32_t m_base, uint32_t m_rem,
    float invPD, float invD) {
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    uint64_t t_start = 0ULL;
    uint64_t my_tasks = 0ULL;
    PeoCoreSliceU64(cid, t_base, t_rem, t_start, my_tasks);
    uint64_t total_mask = static_cast<uint64_t>(R) * static_cast<uint64_t>(P);
    if (my_tasks == 0ULL) {
        WritePadMaskFast<PeoGatherDbLayout::kMask, 16384u>(mask, total_mask, 0x01010101, cid, m_base, m_rem);
        pipe_barrier(PIPE_MTE3);
        return;
    }
    uint32_t cur_row = static_cast<uint32_t>(t_start / chunks);
    uint32_t cur_part = static_cast<uint32_t>(t_start % chunks);
    PeoSubrowLoadTile<PeoGatherDbLayout::kIn0>(x, cur_row, cur_part, tileP, L, P, D, S);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    WritePadMaskFast<PeoGatherDbLayout::kMask, 16384u>(mask, total_mask, 0x01010101, cid, m_base, m_rem);
    BuildIdxGeneralPipeV<PeoGatherDbLayout::kIdx, PeoGatherDbLayout::kOut0, PeoGatherDbLayout::kOut1>(
        1u, L, tileP, D, S, invPD, invD);
    PeoRunGatherSubrowLoop(x, z, cur_row, cur_part, my_tasks, tileP, chunks, L, P, D, S);
}

#endif  // !defined(__DAV_C220_CUBE__)

}  // namespace patch_v3
