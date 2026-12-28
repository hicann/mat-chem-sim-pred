/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BUCKET_PACK_MASK_BPM_IDENT_CYC_H_
#define BUCKET_PACK_MASK_BPM_IDENT_CYC_H_

#include "bpm_common.h"

namespace ls_pack_v175
{
static constexpr int64_t CYC_CHUNK = 31232LL;  // 61 * 512B (prime anti-bank-aliasing, 4 slots = 124,928B UB)
static constexpr uint16_t CYC_CH32 = static_cast<uint16_t>(CYC_CHUNK >> 5);
static constexpr uintptr_t CYC_UM_ADR = 124928u;
static constexpr int64_t CYC_UM_CAP = 32768LL;
static constexpr uintptr_t CYC_UO_ADR = 157696u;
static constexpr uintptr_t CYC_UI_ADR = 174080u;
static constexpr uintptr_t CYC_UC_ADR = 190464u;

struct IdentCycPlan
{
    int64_t tid;
    int64_t ntd;
    int64_t bsz;
    int64_t cap;
    int64_t wave_bytes;
    int64_t nwaves;
    int64_t t_pos;
    int64_t t_len;
    int64_t m_pos;
    int64_t m_len;
    bool is_inv_core;
};

__aicore__ __attribute__((always_inline)) inline void write_mask_burst(
    __gm__ uint8_t* __restrict__ mask_out, int64_t pos, int64_t len, uintptr_t ub_addr, int64_t cap_bytes)
{
    if (len <= 0)
    {
        return;
    }
    __ubuf__ uint32_t* um = reinterpret_cast<__ubuf__ uint32_t*>(ub_addr);
    const int64_t lim = (cap_bytes > 65024LL) ? 65024LL : (cap_bytes & ~255LL);
    const int64_t burst = (len < lim) ? len : lim;
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(um, 0x01010101u, static_cast<uint8_t>((burst + 255) >> 8), 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    for (int64_t off = 0; off < len; off += burst)
    {
        const int64_t seg = (len - off < burst) ? (len - off) : burst;
        const int64_t blk32 = seg >> 5;
        const int64_t rem32 = seg & 31;
        if (blk32 > 0)
        {
            copy_ubuf_to_gm(mask_out + pos + off, reinterpret_cast<__ubuf__ uint8_t*>(um),
                            0, 1, static_cast<uint16_t>(blk32), 0, 0);
        }
        if (rem32 > 0)
        {
            copy_ubuf_to_gm_align_b8(mask_out + pos + off + (blk32 << 5),
                                     reinterpret_cast<__ubuf__ uint8_t*>(um),
                                     0, 1, static_cast<uint32_t>(rem32), 0, 0, 0, 0);
        }
    }
}

__aicore__ __attribute__((always_inline)) inline void flush_inv_and_cap(
    __gm__ int32_t* __restrict__ inv_out, __gm__ int32_t* __restrict__ caps_out,
    int64_t bsz, int64_t cap, uintptr_t uo_addr, uintptr_t ui_addr, uintptr_t uc_addr)
{
    __ubuf__ int32_t* uo = reinterpret_cast<__ubuf__ int32_t*>(uo_addr);
    __ubuf__ int32_t* ui = reinterpret_cast<__ubuf__ int32_t*>(ui_addr);
    __ubuf__ int32_t* uc = reinterpret_cast<__ubuf__ int32_t*>(uc_addr);
    uc[0] = static_cast<int32_t>(cap);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    int32_t prev = uo[0];
    for (int64_t b = 0; b < bsz; ++b)
    {
        const int32_t next = uo[b + 1];
        ui[b] = (next > prev) ? prev : -1;
        prev = next;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
    copy_ubuf_to_gm_align_b32(inv_out, ui, 0, 1, static_cast<uint32_t>(bsz * 4), 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(caps_out, uc, 0, 1, 4, 0, 0, 0, 0);
}

#ifdef __DAV_C220_VEC__
__aicore__ __attribute__((always_inline)) inline IdentCycPlan build_ident_cyc_plan(
    uint64_t bsz_cap, uint64_t payload_bytes)
{
    IdentCycPlan pl{};
    pl.tid = static_cast<int64_t>(get_block_idx()) * 2 + static_cast<int64_t>(get_subblockid());
    pl.ntd = static_cast<int64_t>(get_block_num()) * 2;
    pl.bsz = static_cast<int64_t>(bsz_cap & 0xFFFFULL);
    pl.cap = static_cast<int64_t>((bsz_cap >> 16) & 0xFFFFFFULL);
    const int64_t tot = static_cast<int64_t>(payload_bytes);

    pl.wave_bytes = pl.ntd * CYC_CHUNK;
    pl.nwaves = SafeDivI64(tot, pl.wave_bytes);
    const int64_t full_bytes = pl.nwaves * pl.wave_bytes;
    const int64_t tail_rem = tot - full_bytes;

    const int64_t t_span = (CeilDivI64(tail_rem, pl.ntd) + 31) & ~31LL;
    pl.t_pos = full_bytes + pl.tid * t_span;
    int64_t t_end = pl.t_pos + t_span;
    if (t_end > tot)
    {
        t_end = tot;
    }
    pl.t_len = (pl.t_pos < t_end) ? (t_end - pl.t_pos) : 0;

    const int64_t m_span = (CeilDivI64(pl.cap, pl.ntd) + 1023) & ~1023LL;
    pl.m_pos = pl.tid * m_span;
    int64_t m_end = pl.m_pos + m_span;
    if (m_end > pl.cap)
    {
        m_end = pl.cap;
    }
    pl.m_len = (pl.m_pos < m_end) ? (m_end - pl.m_pos) : 0;
    pl.is_inv_core = (pl.tid == pl.ntd - 1);
    return pl;
}

__aicore__ __attribute__((always_inline)) inline void cyc_prefetch_offsets(
    __gm__ const int32_t* off_in, int64_t bsz)
{
    copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ int32_t*>(CYC_UO_ADR),
                              const_cast<__gm__ int32_t*>(off_in),
                              0, 1, static_cast<uint32_t>((bsz + 1) * 4), 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
}

template <event_t LdEv, event_t StEv>
__aicore__ __attribute__((always_inline)) inline void cyc_step_slot(
    __gm__ const uint8_t* seqs_in, __gm__ uint8_t* packed_out,
    __ubuf__ uint8_t* ld_buf, __ubuf__ uint8_t* st_buf, int64_t ld_pos, int64_t st_pos)
{
    wait_flag(PIPE_MTE3, PIPE_MTE2, LdEv);
    copy_gm_to_ubuf(ld_buf, const_cast<__gm__ uint8_t*>(seqs_in + ld_pos), 0, 1, CYC_CH32, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, LdEv);
    wait_flag(PIPE_MTE2, PIPE_MTE3, StEv);
    copy_ubuf_to_gm(packed_out + st_pos, st_buf, 0, 1, CYC_CH32, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, StEv);
}

__aicore__ __attribute__((always_inline)) inline void cyc_run_4slot_prologue(
    __gm__ const uint8_t* seqs_in, __gm__ const int32_t* off_in, __gm__ uint8_t* packed_out,
    __gm__ uint8_t* mask_out, __gm__ int32_t* inv_out, __gm__ int32_t* caps_out,
    const IdentCycPlan& pl, __ubuf__ uint8_t* slots[4])
{
    const int64_t base0 = pl.tid * CYC_CHUNK;
    const int64_t wb = pl.wave_bytes;
    if (pl.is_inv_core)
    {
        cyc_prefetch_offsets(off_in, pl.bsz);
    }
    copy_gm_to_ubuf(slots[0], const_cast<__gm__ uint8_t*>(seqs_in + base0), 0, 1, CYC_CH32, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_gm_to_ubuf(slots[1], const_cast<__gm__ uint8_t*>(seqs_in + base0 + wb), 0, 1, CYC_CH32, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    copy_gm_to_ubuf(slots[2], const_cast<__gm__ uint8_t*>(seqs_in + base0 + 2 * wb), 0, 1, CYC_CH32, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);

    write_mask_burst(mask_out, pl.m_pos, pl.m_len, CYC_UM_ADR, CYC_UM_CAP);
    if (pl.is_inv_core)
    {
        flush_inv_and_cap(inv_out, caps_out, pl.bsz, pl.cap, CYC_UO_ADR, CYC_UI_ADR, CYC_UC_ADR);
    }

    copy_gm_to_ubuf(slots[3], const_cast<__gm__ uint8_t*>(seqs_in + base0 + 3 * wb), 0, 1, CYC_CH32, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);

    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(packed_out + base0, slots[0], 0, 1, CYC_CH32, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(packed_out + base0 + wb, slots[1], 0, 1, CYC_CH32, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(packed_out + base0 + 2 * wb, slots[2], 0, 1, CYC_CH32, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
}

__aicore__ __attribute__((always_inline)) inline void cyc_run_4slot_steady(
    __gm__ const uint8_t* seqs_in, __gm__ uint8_t* packed_out,
    const IdentCycPlan& pl, __ubuf__ uint8_t* slots[4], int64_t& w, int64_t& p)
{
    const int64_t wb = pl.wave_bytes;
    while (w + 4 < pl.nwaves)
    {
        const int64_t p0 = p + wb;
        const int64_t p1 = p + 2 * wb;
        const int64_t p2 = p + 3 * wb;
        const int64_t p3 = p + 4 * wb;
        cyc_step_slot<EVENT_ID0, EVENT_ID3>(seqs_in, packed_out, slots[0], slots[3], p0, p);
        cyc_step_slot<EVENT_ID1, EVENT_ID0>(seqs_in, packed_out, slots[1], slots[0], p1, p0);
        cyc_step_slot<EVENT_ID2, EVENT_ID1>(seqs_in, packed_out, slots[2], slots[1], p2, p1);
        cyc_step_slot<EVENT_ID3, EVENT_ID2>(seqs_in, packed_out, slots[3], slots[2], p3, p2);
        p = p3;
        w += 4;
    }
}

__aicore__ __attribute__((always_inline)) inline void cyc_run_4slot_epilogue_rem0(
    __gm__ const uint8_t* seqs_in, __gm__ uint8_t* packed_out,
    const IdentCycPlan& pl, __ubuf__ uint8_t* slots[4], int64_t p)
{
    const uint16_t t_blk = static_cast<uint16_t>(pl.t_len >> 5);
    if (pl.t_len > 0)
    {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        copy_gm_to_ubuf(slots[0], const_cast<__gm__ uint8_t*>(seqs_in + pl.t_pos), 0, 1, t_blk, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    }
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
    copy_ubuf_to_gm(packed_out + p, slots[3], 0, 1, CYC_CH32, 0, 0);
    if (pl.t_len > 0)
    {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(packed_out + pl.t_pos, slots[0], 0, 1, t_blk, 0, 0);
    }
    else
    {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
}

__aicore__ __attribute__((always_inline)) inline void cyc_run_4slot_epilogue_remn(
    __gm__ const uint8_t* seqs_in, __gm__ uint8_t* packed_out,
    const IdentCycPlan& pl, __ubuf__ uint8_t* slots[4], int64_t p, int64_t rem_w)
{
    const int64_t wb = pl.wave_bytes;
    const uint16_t t_blk = static_cast<uint16_t>(pl.t_len >> 5);
    cyc_step_slot<EVENT_ID0, EVENT_ID3>(seqs_in, packed_out, slots[0], slots[3], p + wb, p);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    if (rem_w >= 2)
    {
        copy_gm_to_ubuf(slots[1], const_cast<__gm__ uint8_t*>(seqs_in + p + 2 * wb), 0, 1, CYC_CH32, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    }
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(packed_out + p + wb, slots[0], 0, 1, CYC_CH32, 0, 0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    if (rem_w >= 3)
    {
        copy_gm_to_ubuf(slots[2], const_cast<__gm__ uint8_t*>(seqs_in + p + 3 * wb), 0, 1, CYC_CH32, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    }
    if (rem_w >= 2)
    {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm(packed_out + p + 2 * wb, slots[1], 0, 1, CYC_CH32, 0, 0);
    }
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
    if (pl.t_len > 0)
    {
        copy_gm_to_ubuf(slots[3], const_cast<__gm__ uint8_t*>(seqs_in + pl.t_pos), 0, 1, t_blk, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
    }
    if (rem_w >= 3)
    {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(packed_out + p + 3 * wb, slots[2], 0, 1, CYC_CH32, 0, 0);
    }
    if (pl.t_len > 0)
    {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
        copy_ubuf_to_gm(packed_out + pl.t_pos, slots[3], 0, 1, t_blk, 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void cyc_run_short_waves(
    __gm__ const uint8_t* seqs_in, __gm__ const int32_t* off_in, __gm__ uint8_t* packed_out,
    __gm__ uint8_t* mask_out, __gm__ int32_t* inv_out, __gm__ int32_t* caps_out,
    const IdentCycPlan& pl, __ubuf__ uint8_t* s0)
{
    if (pl.is_inv_core)
    {
        cyc_prefetch_offsets(off_in, pl.bsz);
    }
    write_mask_burst(mask_out, pl.m_pos, pl.m_len, CYC_UM_ADR, CYC_UM_CAP);
    for (int64_t w = 0; w < pl.nwaves; ++w)
    {
        const int64_t pos = w * pl.wave_bytes + pl.tid * CYC_CHUNK;
        copy_gm_to_ubuf(s0, const_cast<__gm__ uint8_t*>(seqs_in + pos), 0, 1, CYC_CH32, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(packed_out + pos, s0, 0, 1, CYC_CH32, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
    if (pl.t_len > 0)
    {
        const uint16_t t_blk = static_cast<uint16_t>(pl.t_len >> 5);
        copy_gm_to_ubuf(s0, const_cast<__gm__ uint8_t*>(seqs_in + pl.t_pos), 0, 1, t_blk, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(packed_out + pl.t_pos, s0, 0, 1, t_blk, 0, 0);
    }
    if (pl.is_inv_core)
    {
        flush_inv_and_cap(inv_out, caps_out, pl.bsz, pl.cap, CYC_UO_ADR, CYC_UI_ADR, CYC_UC_ADR);
    }
}
#endif

__aicore__ inline void pack_ident_cyc61x512(
    __gm__ const uint8_t* __restrict__ seqs_in, __gm__ const int32_t* __restrict__ off_in,
    __gm__ uint8_t* __restrict__ packed_out, __gm__ uint8_t* __restrict__ mask_out,
    __gm__ int32_t* __restrict__ inv_out, __gm__ int32_t* __restrict__ caps_out,
    uint64_t bsz_cap, uint64_t payload_bytes)
{
#ifdef __DAV_C220_VEC__
    const IdentCycPlan pl = build_ident_cyc_plan(bsz_cap, payload_bytes);
    __ubuf__ uint8_t* slots[4] = {
        reinterpret_cast<__ubuf__ uint8_t*>(0),
        reinterpret_cast<__ubuf__ uint8_t*>(CYC_CHUNK),
        reinterpret_cast<__ubuf__ uint8_t*>(2 * CYC_CHUNK),
        reinterpret_cast<__ubuf__ uint8_t*>(3 * CYC_CHUNK),
    };
    if (pl.nwaves >= 4)
    {
        cyc_run_4slot_prologue(seqs_in, off_in, packed_out, mask_out, inv_out, caps_out, pl, slots);
        int64_t w = 3;
        int64_t p = pl.tid * CYC_CHUNK + 3 * pl.wave_bytes;
        cyc_run_4slot_steady(seqs_in, packed_out, pl, slots, w, p);
        const int64_t rem_w = pl.nwaves - 1 - w;
        if (rem_w == 0)
        {
            cyc_run_4slot_epilogue_rem0(seqs_in, packed_out, pl, slots, p);
        }
        else
        {
            cyc_run_4slot_epilogue_remn(seqs_in, packed_out, pl, slots, p, rem_w);
        }
    }
    else
    {
        cyc_run_short_waves(seqs_in, off_in, packed_out, mask_out, inv_out, caps_out, pl, slots[0]);
    }
#endif
}

}  // namespace ls_pack_v175

#endif  // BUCKET_PACK_MASK_BPM_IDENT_CYC_H_
