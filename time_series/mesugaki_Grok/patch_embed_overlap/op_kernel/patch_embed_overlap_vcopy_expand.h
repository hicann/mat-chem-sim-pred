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

#include "patch_embed_overlap_common.h"

namespace patch_v3 {

#if !defined(__DAV_C220_CUBE__)

static __aicore__ __attribute__((always_inline)) inline void ExpandDb2Transposed(
    __ubuf__ uint32_t* out_u32, __ubuf__ uint32_t* in_u32,
    uint32_t cur_k, uint32_t L, uint32_t P, uint32_t S) {
    uint32_t n_full = P >> 3;
    uint32_t rem_p = P & 7u;
    uint8_t rep_k = static_cast<uint8_t>(cur_k);
    uint8_t d_rep = static_cast<uint8_t>(P << 1);
    uint8_t s_rep = static_cast<uint8_t>(L >> 3);
    uint8_t s_blk = static_cast<uint8_t>(S >> 3);
    if (n_full > 0u) {
        set_vector_mask(0ULL, ~0ULL);
        uint32_t in_step = S << 3;
        uint32_t out_g = 0u;
        uint32_t in_g = 0u;
        for (uint32_t g = 0u; g < n_full; ++g, out_g += 128u, in_g += in_step) {
            vcopy(out_u32 + out_g, in_u32 + in_g, rep_k, 2, s_blk, d_rep, s_rep);
            vcopy(out_u32 + out_g + 8u, in_u32 + in_g + 8u, rep_k, 2, s_blk, d_rep, s_rep);
        }
    }
    if (rem_p > 0u) {
        uint32_t out_t = n_full << 7;
        uint32_t in_t = (n_full << 3) * S;
        if (rem_p == 1u) {
            set_vector_mask(0ULL, 0xFFFFULL);
            vcopy(out_u32 + out_t, in_u32 + in_t, rep_k, 1, 1, d_rep, s_rep);
        } else {
            SetMaskU32Blocks(rem_p);
            vcopy(out_u32 + out_t, in_u32 + in_t, rep_k, 2, s_blk, d_rep, s_rep);
            vcopy(out_u32 + out_t + 8u, in_u32 + in_t + 8u, rep_k, 2, s_blk, d_rep, s_rep);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void PeoVcopyCols(
    __ubuf__ uint32_t* out_u32, __ubuf__ uint32_t* in_u32,
    uint32_t db, uint8_t rep, uint8_t d_blk, uint8_t s_blk, uint8_t d_rep, uint8_t s_rep) {
    for (uint32_t j = 0u; j < db; ++j) {
        uint32_t j8 = j << 3;
        vcopy(out_u32 + j8, in_u32 + j8, rep, d_blk, s_blk, d_rep, s_rep);
    }
}

static __aicore__ __attribute__((always_inline)) inline bool PeoCanUseTransposedVcopy(
    uint32_t cur_k, uint32_t db, uint32_t sb, uint32_t l_blk, uint32_t pd_blk, uint32_t P) {
    return cur_k > 1u && cur_k <= 255u && db <= 8u && sb <= 31u &&
           l_blk <= 255u && pd_blk <= 255u &&
           (db < 4u || P > 255u) && cur_k > (P >> 3);
}

static __aicore__ __attribute__((always_inline)) inline void PeoExpandVcopyTransposed(
    __ubuf__ uint32_t* out_u32, __ubuf__ uint32_t* in_u32,
    uint32_t cur_k, uint32_t P, uint32_t D, uint32_t S,
    uint32_t db, uint32_t sb, uint32_t l_blk, uint32_t pd_blk) {
    uint32_t n_full = P >> 3;
    uint32_t rem_p = P & 7u;
    uint8_t rep_k = static_cast<uint8_t>(cur_k);
    uint8_t d_rep = static_cast<uint8_t>(pd_blk);
    uint8_t s_rep = static_cast<uint8_t>(l_blk);
    uint8_t d_blk = static_cast<uint8_t>(db);
    uint8_t s_blk = static_cast<uint8_t>(sb);
    if (n_full > 0u) {
        set_vector_mask(0ULL, ~0ULL);
        uint32_t out_step = D << 3;
        uint32_t in_step = S << 3;
        uint32_t out_g = 0u;
        uint32_t in_g = 0u;
        for (uint32_t g = 0u; g < n_full; ++g, out_g += out_step, in_g += in_step) {
            PeoVcopyCols(out_u32 + out_g, in_u32 + in_g, db, rep_k, d_blk, s_blk, d_rep, s_rep);
        }
    }
    if (rem_p > 0u) {
        uint32_t out_t = (n_full << 3) * D;
        uint32_t in_t = (n_full << 3) * S;
        if (rem_p == 1u) {
            SetMaskU32Blocks(db);
            vcopy(out_u32 + out_t, in_u32 + in_t, rep_k, 1, 1, d_rep, s_rep);
        } else {
            SetMaskU32Blocks(rem_p);
            PeoVcopyCols(out_u32 + out_t, in_u32 + in_t, db, rep_k, d_blk, s_blk, d_rep, s_rep);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void PeoExpandVcopyDb48(
    __ubuf__ uint32_t* out_u32, __ubuf__ uint32_t* in_u32,
    uint32_t cur_k, uint32_t L, uint32_t P, uint32_t PD, uint32_t db, uint32_t sb) {
    SetMaskU32Blocks(db);
    uint8_t rep8 = static_cast<uint8_t>(P);
    uint8_t d_rep = static_cast<uint8_t>(db);
    uint8_t s_rep = static_cast<uint8_t>(sb);
    __ubuf__ uint32_t* in_k = in_u32;
    __ubuf__ uint32_t* out_k = out_u32;
    for (uint32_t k = 0u; k < cur_k; ++k) {
        vcopy(out_k, in_k, rep8, 1, 1, d_rep, s_rep);
        in_k += L;
        out_k += PD;
    }
}

static __aicore__ __attribute__((always_inline)) inline void PeoExpandVcopySmallDbFull(
    __ubuf__ uint32_t* out_u32, __ubuf__ uint32_t* in_u32,
    uint32_t cur_k, uint32_t L, uint32_t PD, uint32_t db, uint32_t sb, uint32_t n_full) {
    set_vector_mask(0ULL, ~0ULL);
    uint8_t d_blk = static_cast<uint8_t>(db);
    uint8_t s_blk = static_cast<uint8_t>(sb);
    uint8_t d_rep = static_cast<uint8_t>(db << 3);
    uint8_t s_rep = static_cast<uint8_t>(sb << 3);
    uint8_t rep8 = static_cast<uint8_t>(n_full);
    __ubuf__ uint32_t* in_k = in_u32;
    __ubuf__ uint32_t* out_k = out_u32;
    for (uint32_t k = 0u; k < cur_k; ++k) {
        PeoVcopyCols(out_k, in_k, db, rep8, d_blk, s_blk, d_rep, s_rep);
        in_k += L;
        out_k += PD;
    }
}

static __aicore__ __attribute__((always_inline)) inline void PeoExpandVcopySmallDbTail(
    __ubuf__ uint32_t* out_u32, __ubuf__ uint32_t* in_u32,
    uint32_t cur_k, uint32_t L, uint32_t D, uint32_t S, uint32_t PD,
    uint32_t db, uint32_t sb, uint32_t n_full, uint32_t rem_p) {
    uint32_t tail_in = (n_full << 3) * S;
    uint32_t tail_out = (n_full << 3) * D;
    __ubuf__ uint32_t* in_k = in_u32 + tail_in;
    __ubuf__ uint32_t* out_k = out_u32 + tail_out;
    if (rem_p == 1u && db <= 8u) {
        SetMaskU32Blocks(db);
        for (uint32_t k = 0u; k < cur_k; ++k) {
            vcopy(out_k, in_k, 1, 1, 1, 8, 8);
            in_k += L;
            out_k += PD;
        }
        return;
    }
    SetMaskU32Blocks(rem_p);
    uint8_t d_blk = static_cast<uint8_t>(db);
    uint8_t s_blk = static_cast<uint8_t>(sb);
    for (uint32_t k = 0u; k < cur_k; ++k) {
        PeoVcopyCols(out_k, in_k, db, 1, d_blk, s_blk, 0, 0);
        in_k += L;
        out_k += PD;
    }
}

static __aicore__ __attribute__((always_inline)) inline void PeoExpandVcopyWideRow(
    __ubuf__ uint32_t* outp, __ubuf__ uint32_t* inp,
    uint32_t P, uint32_t D, uint32_t S, uint8_t rep, uint8_t rep_stride) {
    for (uint32_t p = 0u; p < P; ++p) {
        vcopy(outp, inp, rep, 1, 1, rep_stride, rep_stride);
        inp += S;
        outp += D;
    }
}

static __aicore__ __attribute__((always_inline)) inline void PeoExpandVcopyWideDb(
    __ubuf__ uint32_t* out_u32, __ubuf__ uint32_t* in_u32,
    uint32_t cur_k, uint32_t L, uint32_t P, uint32_t D, uint32_t S, uint32_t PD, uint32_t db) {
    uint32_t full_d = db >> 3;
    uint32_t rem_d = db & 7u;
    if (full_d > 0u) {
        set_vector_mask(0ULL, ~0ULL);
        uint8_t fd8 = static_cast<uint8_t>(full_d);
        __ubuf__ uint32_t* in_k = in_u32;
        __ubuf__ uint32_t* out_k = out_u32;
        for (uint32_t k = 0u; k < cur_k; ++k) {
            PeoExpandVcopyWideRow(out_k, in_k, P, D, S, fd8, 8);
            in_k += L;
            out_k += PD;
        }
    }
    if (rem_d > 0u) {
        SetMaskU32Blocks(rem_d);
        uint32_t tail_u32 = full_d << 6;
        __ubuf__ uint32_t* in_k = in_u32 + tail_u32;
        __ubuf__ uint32_t* out_k = out_u32 + tail_u32;
        for (uint32_t k = 0u; k < cur_k; ++k) {
            PeoExpandVcopyWideRow(out_k, in_k, P, D, S, 1, 0);
            in_k += L;
            out_k += PD;
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void ExpandAlignedVcopyFast(
    __ubuf__ uint32_t* out_u32, __ubuf__ uint32_t* in_u32,
    uint32_t cur_k, uint32_t L, uint32_t P, uint32_t D, uint32_t S) {
    uint32_t db = D >> 3;
    uint32_t sb = S >> 3;
    uint32_t PD = P * D;
    uint32_t l_blk = L >> 3;
    uint32_t pd_blk = PD >> 3;

    if (PeoCanUseTransposedVcopy(cur_k, db, sb, l_blk, pd_blk, P)) {
        PeoExpandVcopyTransposed(out_u32, in_u32, cur_k, P, D, S, db, sb, l_blk, pd_blk);
        return;
    }
    if (db >= 4u && db <= 8u && P <= 255u && sb <= 255u) {
        PeoExpandVcopyDb48(out_u32, in_u32, cur_k, L, P, PD, db, sb);
        return;
    }
    if (db < 32u && sb < 32u && P <= 2040u) {
        uint32_t n_full = P >> 3;
        uint32_t rem_p = P & 7u;
        if (n_full > 0u) {
            PeoExpandVcopySmallDbFull(out_u32, in_u32, cur_k, L, PD, db, sb, n_full);
        }
        if (rem_p > 0u) {
            PeoExpandVcopySmallDbTail(out_u32, in_u32, cur_k, L, D, S, PD, db, sb, n_full, rem_p);
        }
        return;
    }
    PeoExpandVcopyWideDb(out_u32, in_u32, cur_k, L, P, D, S, PD, db);
}

template <uint32_t UB_IN>
static __aicore__ __attribute__((always_inline)) inline void PeoSubrowLoadTile(
    GM_ADDR x, uint32_t row, uint32_t part, uint32_t tileP,
    uint32_t L, uint32_t P, uint32_t D, uint32_t S) {
    uint32_t first = part * tileP;
    uint32_t take = (P - first < tileP) ? (P - first) : tileP;
    uint32_t span = (take - 1u) * S + D;
    uint64_t in_off = (static_cast<uint64_t>(row) * L + static_cast<uint64_t>(first) * S) << 2;
    CopyGmToUbB32(PeoUb<uint8_t, UB_IN>(), x + in_off, span << 2);
}

static __aicore__ __attribute__((always_inline)) inline void PeoNextSubrowCoords(
    uint32_t cur_row, uint32_t cur_part, uint32_t chunks,
    uint32_t& nxt_row, uint32_t& nxt_part) {
    nxt_row = cur_row;
    nxt_part = cur_part + 1u;
    if (nxt_part >= chunks) {
        nxt_part = 0u;
        ++nxt_row;
    }
}

template <uint32_t UB_IN_NXT, event_t EV_IN_CUR, event_t EV_IN_NXT, event_t EV_OUT_CUR>
static __aicore__ __attribute__((always_inline)) inline void PeoSubrowPrefetchAndWait(
    GM_ADDR x, bool has_nxt, uint32_t nxt_row, uint32_t nxt_part,
    uint32_t tileP, uint32_t L, uint32_t P, uint32_t D, uint32_t S) {
    if (has_nxt) {
        wait_flag(PIPE_V, PIPE_MTE2, EV_IN_NXT);
        PeoSubrowLoadTile<UB_IN_NXT>(x, nxt_row, nxt_part, tileP, L, P, D, S);
        set_flag(PIPE_MTE2, PIPE_V, EV_IN_NXT);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EV_IN_CUR);
    wait_flag(PIPE_MTE3, PIPE_V, EV_OUT_CUR);
}

#endif  // !defined(__DAV_C220_CUBE__)

}  // namespace patch_v3
