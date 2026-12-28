/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BUCKET_PACK_MASK_BPM_FALLBACK_H_
#define BUCKET_PACK_MASK_BPM_FALLBACK_H_

#include "bpm_common.h"

namespace ls_pack_v175
{
static constexpr int64_t FALLBACK_OFF_BLK = 4096LL;
static constexpr int64_t FALLBACK_COPY_CH = 61440LL;

struct FallbackDesc
{
    int64_t bsz;
    int64_t cols;
    int64_t ngrp;
    int64_t cap;
    int64_t workers;
    int64_t wid;
    int32_t elem_sz;
    uint32_t pad32;
    BucketEdges ed;
};

struct FallbackMap
{
    int32_t totals[MAX_EDGES];
    int32_t bkt_to_grp[MAX_EDGES];
    int32_t grp_to_bkt[MAX_EDGES];
    int32_t cursors[MAX_EDGES];
};

__aicore__ __attribute__((noinline, minsize)) static int32_t locate_bucket(int64_t slen, const BucketEdges& ed)
{
    if (slen <= 0)
    {
        return -1;
    }
    for (int64_t k = 0; k < ed.num; ++k)
    {
        if (slen <= ed.lim[k])
        {
            return static_cast<int32_t>(k);
        }
    }
    return -1;
}

__aicore__ __attribute__((noinline, minsize)) static void dma_load_any(
    __ubuf__ uint8_t* ub, __gm__ const uint8_t* gm, uint32_t nbytes, int32_t elem_sz)
{
    if (nbytes == 0u)
    {
        return;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(gm);
    if (((nbytes & 31u) == 0u) && ((addr & 31u) == 0u))
    {
        copy_gm_to_ubuf(ub, const_cast<__gm__ uint8_t*>(gm), 0, 1, static_cast<uint16_t>(nbytes >> 5), 0, 0);
    }
    else if (elem_sz == 4 && ((nbytes & 3u) == 0u) && ((addr & 3u) == 0u))
    {
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(ub),
                                  const_cast<__gm__ uint32_t*>(reinterpret_cast<__gm__ const uint32_t*>(gm)),
                                  0, 1, nbytes, 0, 0, 0, 0);
    }
    else if (elem_sz == 2 && ((nbytes & 1u) == 0u) && ((addr & 1u) == 0u))
    {
        copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t*>(ub),
                                  const_cast<__gm__ uint16_t*>(reinterpret_cast<__gm__ const uint16_t*>(gm)),
                                  0, 1, nbytes, 0, 0, 0, 0);
    }
    else
    {
        copy_gm_to_ubuf_align_b8(ub, const_cast<__gm__ uint8_t*>(gm), 0, 1, nbytes, 0, 0, 0, 0);
    }
}

__aicore__ __attribute__((noinline, minsize)) static void dma_store_any(
    __gm__ uint8_t* gm, __ubuf__ uint8_t* ub, uint32_t nbytes, int32_t elem_sz)
{
    if (nbytes == 0u)
    {
        return;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(gm);
    if (((nbytes & 31u) == 0u) && ((addr & 31u) == 0u))
    {
        copy_ubuf_to_gm(gm, ub, 0, 1, static_cast<uint16_t>(nbytes >> 5), 0, 0);
    }
    else if (elem_sz == 4 && ((nbytes & 3u) == 0u) && ((addr & 3u) == 0u))
    {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(gm),
                                  reinterpret_cast<__ubuf__ uint32_t*>(ub), 0, 1, nbytes, 0, 0, 0, 0);
    }
    else if (elem_sz == 2 && ((nbytes & 1u) == 0u) && ((addr & 1u) == 0u))
    {
        copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ uint16_t*>(gm),
                                  reinterpret_cast<__ubuf__ uint16_t*>(ub), 0, 1, nbytes, 0, 0, 0, 0);
    }
    else
    {
        copy_ubuf_to_gm_align_b8(gm, ub, 0, 1, nbytes, 0, 0, 0, 0);
    }
}

__aicore__ __attribute__((noinline, minsize)) static void dma_fill_gm(
    __gm__ uint8_t* gm, int64_t nbytes, __ubuf__ uint8_t* ub,
    int64_t tile, uint32_t pat, int32_t elem_sz, bool byte_mode)
{
    if (nbytes <= 0)
    {
        return;
    }
    const int64_t f = (nbytes < tile) ? nbytes : tile;
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(ub), pat, static_cast<uint8_t>((f + 255) >> 8), 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    for (int64_t pos = 0; pos < nbytes; pos += tile)
    {
        const uint32_t seg = static_cast<uint32_t>((nbytes - pos < tile) ? (nbytes - pos) : tile);
        if (byte_mode)
        {
            const bool aligned32 = ((seg & 31u) == 0u) && ((reinterpret_cast<uintptr_t>(gm + pos) & 31u) == 0u);
            if (aligned32)
            {
                copy_ubuf_to_gm(gm + pos, ub, 0, 1, static_cast<uint16_t>(seg >> 5), 0, 0);
            }
            else
            {
                copy_ubuf_to_gm_align_b8(gm + pos, ub, 0, 1, seg, 0, 0, 0, 0);
            }
        }
        else
        {
            dma_store_any(gm + pos, ub, seg, elem_sz);
        }
    }
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

#ifdef __DAV_C220_VEC__
__aicore__ inline void fallback_count_totals(
    __gm__ const int32_t* off_in, __ubuf__ int32_t* ub_off, const FallbackDesc& d, FallbackMap& m)
{
    for (int32_t k = 0; k < MAX_EDGES; ++k)
    {
        m.totals[k] = 0;
        m.bkt_to_grp[k] = -1;
        m.grp_to_bkt[k] = -1;
        m.cursors[k] = 0;
    }
    for (int64_t b0 = 0; b0 < d.bsz; b0 += FALLBACK_OFF_BLK)
    {
        const int64_t n = (d.bsz - b0 < FALLBACK_OFF_BLK) ? (d.bsz - b0) : FALLBACK_OFF_BLK;
        copy_gm_to_ubuf_align_b32(ub_off, const_cast<__gm__ int32_t*>(off_in + b0),
                                  0, 1, static_cast<uint32_t>((n + 1) * 4), 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (int64_t i = 0; i < n; ++i)
        {
            const int64_t sl = static_cast<int64_t>(ub_off[i + 1]) - static_cast<int64_t>(ub_off[i]);
            const int32_t bk = locate_bucket(sl, d.ed);
            if (bk >= 0)
            {
                m.totals[bk] += static_cast<int32_t>(sl);
            }
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
    int32_t active = 0;
    for (int64_t k = 0; k < d.ed.num; ++k)
    {
        if (m.totals[k] > 0)
        {
            m.bkt_to_grp[k] = active;
            m.grp_to_bkt[active] = static_cast<int32_t>(k);
            ++active;
        }
    }
}

__aicore__ inline void fallback_write_caps_and_pads(
    __gm__ uint8_t* packed_out, __gm__ uint8_t* mask_out, __gm__ int32_t* caps_out,
    __ubuf__ int32_t* ub_cap, __ubuf__ uint8_t* ub_tmp, const FallbackDesc& d, const FallbackMap& m)
{
    if (d.wid == 0 && d.ngrp > 0)
    {
        for (int64_t g = 0; g < d.ngrp; ++g)
        {
            ub_cap[g] = m.totals[m.grp_to_bkt[g]];
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm_align_b32(caps_out, ub_cap, 0, 1, static_cast<uint32_t>(d.ngrp * 4), 0, 0, 0, 0);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
    }
    const int64_t row_bytes = d.cols * d.elem_sz;
    for (int64_t g = d.wid; g < d.ngrp; g += d.workers)
    {
        const int64_t used = m.totals[m.grp_to_bkt[g]];
        const int64_t pad_rows = d.cap - used;
        dma_fill_gm(mask_out + g * d.cap, used, ub_tmp, FALLBACK_COPY_CH, 0x01010101u, d.elem_sz, true);
        dma_fill_gm(mask_out + g * d.cap + used, pad_rows, ub_tmp, FALLBACK_COPY_CH, 0u, d.elem_sz, true);
        dma_fill_gm(packed_out + (g * d.cap + used) * row_bytes, pad_rows * row_bytes,
                    ub_tmp, FALLBACK_COPY_CH, d.pad32, d.elem_sz, false);
    }
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
}

__aicore__ inline void fallback_copy_seq(
    __gm__ const uint8_t* seqs_in, __gm__ uint8_t* packed_out, __ubuf__ uint8_t* ub_tmp,
    int64_t src_b, int64_t dst_b, int64_t len_b, int32_t elem_sz)
{
    for (int64_t p = 0; p < len_b; p += FALLBACK_COPY_CH)
    {
        const uint32_t seg = static_cast<uint32_t>(
            (len_b - p < FALLBACK_COPY_CH) ? (len_b - p) : FALLBACK_COPY_CH);
        dma_load_any(ub_tmp, seqs_in + src_b + p, seg, elem_sz);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        dma_store_any(packed_out + dst_b + p, ub_tmp, seg, elem_sz);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
}

__aicore__ inline void fallback_scatter_block(
    __gm__ const uint8_t* seqs_in, __gm__ uint8_t* packed_out,
    __ubuf__ int32_t* ub_off, __ubuf__ int32_t* ub_inv, __ubuf__ uint8_t* ub_tmp,
    int64_t n, const FallbackDesc& d, FallbackMap& m)
{
    const int64_t row_bytes = d.cols * d.elem_sz;
    for (int64_t i = 0; i < n; ++i)
    {
        const int64_t r0 = static_cast<int64_t>(ub_off[i]);
        const int64_t sl = static_cast<int64_t>(ub_off[i + 1]) - r0;
        const int32_t bk = locate_bucket(sl, d.ed);
        int32_t slot = -1;
        if (bk >= 0)
        {
            const int32_t g = m.bkt_to_grp[bk];
            const int32_t c = m.cursors[g];
            m.cursors[g] = c + static_cast<int32_t>(sl);
            slot = g * static_cast<int32_t>(d.cap) + c;
            if (SafeModI64(static_cast<int64_t>(g), d.workers) == d.wid)
            {
                const int64_t dst_b = (static_cast<int64_t>(g) * d.cap + static_cast<int64_t>(c)) * row_bytes;
                fallback_copy_seq(seqs_in, packed_out, ub_tmp, r0 * row_bytes, dst_b, sl * row_bytes, d.elem_sz);
            }
        }
        if (d.wid == 0)
        {
            ub_inv[i] = slot;
        }
    }
}
__aicore__ inline void fallback_run_scatter_pass(
    __gm__ const uint8_t* seqs_in, __gm__ const int32_t* off_in,
    __gm__ uint8_t* packed_out, __gm__ int32_t* inv_out,
    __ubuf__ int32_t* ub_off, __ubuf__ int32_t* ub_inv, __ubuf__ uint8_t* ub_tmp,
    const FallbackDesc& d, FallbackMap& m)
{
    for (int64_t b0 = 0; b0 < d.bsz; b0 += FALLBACK_OFF_BLK)
    {
        const int64_t n = (d.bsz - b0 < FALLBACK_OFF_BLK) ? (d.bsz - b0) : FALLBACK_OFF_BLK;
        copy_gm_to_ubuf_align_b32(ub_off, const_cast<__gm__ int32_t*>(off_in + b0),
                                  0, 1, static_cast<uint32_t>((n + 1) * 4), 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
        fallback_scatter_block(seqs_in, packed_out, ub_off, ub_inv, ub_tmp, n, d, m);
        if (d.wid == 0)
        {
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
            copy_ubuf_to_gm_align_b32(inv_out + b0, ub_inv, 0, 1, static_cast<uint32_t>(n * 4), 0, 0, 0, 0);
        }
        if (b0 + n < d.bsz)
        {
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID3);
            wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID3);
            if (d.wid == 0)
            {
                set_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
                wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
            }
        }
    }
}
#endif

__aicore__ inline void pack_generic_fallback(
    __gm__ const uint8_t* __restrict__ seqs_in, __gm__ const int32_t* __restrict__ off_in,
    __gm__ uint8_t* __restrict__ packed_out, __gm__ uint8_t* __restrict__ mask_out,
    __gm__ int32_t* __restrict__ inv_out, __gm__ int32_t* __restrict__ caps_out,
    int64_t bsz, int64_t cols, int64_t ngrp, int64_t cap, int64_t workers,
    BucketEdges ed, uint32_t pad32, int32_t elem_sz)
{
#ifdef __DAV_C220_VEC__
    const int64_t wid = static_cast<int64_t>(get_block_idx()) * 2 + static_cast<int64_t>(get_subblockid());
    if (wid >= workers)
    {
        return;
    }
    const FallbackDesc d = {bsz, cols, ngrp, cap, workers, wid, elem_sz, pad32, ed};
    __ubuf__ int32_t* ub_off = reinterpret_cast<__ubuf__ int32_t*>(0);
    __ubuf__ int32_t* ub_inv = reinterpret_cast<__ubuf__ int32_t*>(16896);
    __ubuf__ int32_t* ub_cap = reinterpret_cast<__ubuf__ int32_t*>(33280);
    __ubuf__ uint8_t* ub_tmp = reinterpret_cast<__ubuf__ uint8_t*>(33792);

    FallbackMap m{};
    fallback_count_totals(off_in, ub_off, d, m);
    fallback_write_caps_and_pads(packed_out, mask_out, caps_out, ub_cap, ub_tmp, d, m);
    fallback_run_scatter_pass(seqs_in, off_in, packed_out, inv_out, ub_off, ub_inv, ub_tmp, d, m);
#endif
}

}  // namespace ls_pack_v175

#endif  // BUCKET_PACK_MASK_BPM_FALLBACK_H_
