/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BUCKET_PACK_MASK_BPM_MULTI_KERNELS_H_
#define BUCKET_PACK_MASK_BPM_MULTI_KERNELS_H_

#include "bpm_small_kernels.h"

namespace ls_pack_v175
{
#ifdef __DAV_C220_VEC__
__aicore__ __attribute__((always_inline)) inline void one_drop_gather_clamped(
    __ubuf__ uint32_t* ub_d, __ubuf__ uint64_t* ub_t, __ubuf__ uint8_t* ub_s,
    int32_t src_el, int32_t dst_el, int32_t delta, uint32_t out_n)
{
    const uint32_t lo = static_cast<uint32_t>(dst_el);
    uint32_t hi = lo + static_cast<uint32_t>(delta);
    if (hi > out_n)
    {
        hi = out_n;
    }
    if (lo < hi)
    {
        TwoBktTraits<false>::Gather(ub_d, ub_t, ub_s, src_el, dst_el, hi - lo);
    }
}

__aicore__ __attribute__((always_inline)) inline void pack_one_drop_u32_sb0(
    __gm__ const uint8_t* __restrict__ seqs_in, __gm__ const int32_t* __restrict__ off_in,
    __gm__ uint8_t* __restrict__ packed_out, uint64_t meta, uint32_t max_len)
{
    const TwoBktParams pr = decode_two_bkt_params(meta, 0ULL);
    const uint32_t in_b = static_cast<uint32_t>(pr.nr * pr.nc * 4);
    const uint32_t out_n = static_cast<uint32_t>(pr.cap * pr.nc);
    const uint32_t out_b = out_n * 4u;

    __ubuf__ uint32_t* ub_d = reinterpret_cast<__ubuf__ uint32_t*>(0);
    __ubuf__ uint64_t* ub_t = reinterpret_cast<__ubuf__ uint64_t*>(256);
    __ubuf__ uint8_t* ub_s = reinterpret_cast<__ubuf__ uint8_t*>(768);

    TwoBktTraits<false>::LoadSrc(ub_s, seqs_in, in_b);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    int32_t prev = off_in[0];
    build_stride4_offsets(ub_t, out_n);
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    int32_t dst_el = 0;
    int32_t src_el = prev * pr.nc;
    for (int32_t b = 0; b < pr.bsz; ++b)
    {
        const int32_t next = off_in[b + 1];
        const int32_t slen = next - prev;
        const int32_t next_el = next * pr.nc;
        if (slen > 0 && static_cast<uint32_t>(slen) <= max_len)
        {
            const int32_t delta = next_el - src_el;
            one_drop_gather_clamped(ub_d, ub_t, ub_s, src_el, dst_el, delta, out_n);
            dst_el += delta;
        }
        prev = next;
        src_el = next_el;
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(packed_out),
                              ub_d, 0, 1, out_b, 0, 0, 0, 0);
}

__aicore__ __attribute__((always_inline)) inline void pack_one_drop_u32_sb1(
    __gm__ const int32_t* __restrict__ off_in, __gm__ uint8_t* __restrict__ mask_out,
    __gm__ int32_t* __restrict__ inv_out, __gm__ int32_t* __restrict__ caps_out,
    uint64_t meta, uint32_t max_len)
{
    const TwoBktParams pr = decode_two_bkt_params(meta, 0ULL);
    __ubuf__ int32_t* ub_i = reinterpret_cast<__ubuf__ int32_t*>(0);
    __ubuf__ uint64_t* ub_m = reinterpret_cast<__ubuf__ uint64_t*>(256);
    __ubuf__ int32_t* ub_c = reinterpret_cast<__ubuf__ int32_t*>(512);
    fill_mask_ones_u64(ub_m, pr.cap);
    int32_t prev = off_in[0];
    int32_t acc = 0;
    for (int32_t b = 0; b < pr.bsz; ++b)
    {
        const int32_t next = off_in[b + 1];
        const int32_t slen = next - prev;
        int32_t slot = -1;
        if (slen > 0 && static_cast<uint32_t>(slen) <= max_len)
        {
            slot = acc;
            acc += slen;
        }
        ub_i[b] = slot;
        prev = next;
    }
    ub_c[0] = acc;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b8(mask_out, reinterpret_cast<__ubuf__ uint8_t*>(ub_m),
                             0, 1, static_cast<uint32_t>(pr.cap), 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(inv_out, ub_i, 0, 1, static_cast<uint32_t>(pr.bsz * 4), 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(caps_out, ub_c, 0, 1, 4, 0, 0, 0, 0);
}
#endif

__aicore__ inline void pack_one_drop_u32(
    __gm__ const uint8_t* __restrict__ seqs_in, __gm__ const int32_t* __restrict__ off_in,
    __gm__ uint8_t* __restrict__ packed_out, __gm__ uint8_t* __restrict__ mask_out,
    __gm__ int32_t* __restrict__ inv_out, __gm__ int32_t* __restrict__ caps_out,
    uint64_t meta, uint32_t max_len)
{
#ifdef __DAV_C220_VEC__
    if (get_subblockid() == 0)
    {
        pack_one_drop_u32_sb0(seqs_in, off_in, packed_out, meta, max_len);
    }
    else
    {
        pack_one_drop_u32_sb1(off_in, mask_out, inv_out, caps_out, meta, max_len);
    }
#endif
}

__aicore__ __attribute__((always_inline)) inline int32_t select_four_bkt_row(
    int32_t slen, int32_t cap, const int32_t edges[4], int32_t cur[4])
{
    if (slen <= 0)
    {
        return -1;
    }
    for (int32_t k = 0; k < 4; ++k)
    {
        if (slen <= edges[k])
        {
            const int32_t row = k * cap + cur[k];
            cur[k] += slen;
            return row;
        }
    }
    return -1;
}

__aicore__ __attribute__((always_inline)) inline uint64_t build_multi_mask_bits(
    int32_t ng, int32_t cap, const int32_t cur[4])
{
    uint64_t bits = (cur[0] >= 64) ? ~0ULL : ((1ULL << cur[0]) - 1ULL);
    for (int32_t k = 1; k < ng; ++k)
    {
        if (cur[k] > 0)
        {
            const uint64_t seg = (cur[k] >= 64) ? ~0ULL : ((1ULL << cur[k]) - 1ULL);
            bits |= (seg << (k * cap));
        }
    }
    return bits;
}

#ifdef __DAV_C220_VEC__
__aicore__ __attribute__((always_inline)) inline void vgather_span_u32(
    __ubuf__ uint32_t* ub_d, __ubuf__ uint64_t* ub_t, __ubuf__ uint8_t* ub_s,
    uint32_t src_e, uint32_t dst_e, uint32_t rem_e)
{
    uint32_t base_a = dst_e & ~7u;
    const uint32_t lead = dst_e & 7u;
    uint32_t first_end = lead + rem_e;
    if (first_end > 64u)
    {
        first_end = 64u;
    }
    set_vector_mask(0, (~0ULL >> (64u - first_end)) & (~0ULL << lead));
    vgather(ub_d + base_a, reinterpret_cast<__ubuf__ uint32_t*>(ub_t),
            reinterpret_cast<uintptr_t>(ub_s + static_cast<int32_t>(src_e - lead) * 4), 8, 1);
    const uint32_t done = first_end - lead;
    base_a += 64u;
    src_e += done;
    rem_e -= done;
    if (rem_e >= 64u)
    {
        set_vector_mask(0, ~0ULL);
        while (rem_e >= 64u)
        {
            vgather(ub_d + base_a, reinterpret_cast<__ubuf__ uint32_t*>(ub_t),
                    reinterpret_cast<uintptr_t>(ub_s + src_e * 4), 8, 1);
            base_a += 64u;
            src_e += 64u;
            rem_e -= 64u;
        }
    }
    if (rem_e > 0u)
    {
        set_vector_mask(0, (~0ULL >> (64u - rem_e)));
        vgather(ub_d + base_a, reinterpret_cast<__ubuf__ uint32_t*>(ub_t),
                reinterpret_cast<uintptr_t>(ub_s + src_e * 4), 8, 1);
    }
}

__aicore__ __attribute__((always_inline)) inline void pack_multi_bkt_u32_sb0(
    __gm__ const uint8_t* __restrict__ seqs_in, __gm__ const int32_t* __restrict__ off_in,
    __gm__ uint8_t* __restrict__ packed_out, uint64_t pack_w, const int32_t edges[4])
{
    const int32_t bsz = static_cast<int32_t>(pack_w & 0x3Fu);
    const int32_t cap = static_cast<int32_t>((pack_w >> 6) & 0x3Fu);
    const int32_t ng = static_cast<int32_t>((pack_w >> 12) & 0x3u) + 1;
    const int32_t nr = static_cast<int32_t>((pack_w >> 16) & 0xFFu);
    const int32_t nc = static_cast<int32_t>((pack_w >> 24) & 0xFFu);
    const uint32_t pad = static_cast<uint32_t>(pack_w >> 32);
    const uint32_t in_b = static_cast<uint32_t>(nr * nc * 4);
    const uint32_t out_b = static_cast<uint32_t>(ng * cap * nc * 4);

    __ubuf__ uint64_t* ub_t = reinterpret_cast<__ubuf__ uint64_t*>(0);
    __ubuf__ uint8_t* ub_s = reinterpret_cast<__ubuf__ uint8_t*>(512);
    __ubuf__ uint32_t* ub_d = reinterpret_cast<__ubuf__ uint32_t*>(16896);

    TwoBktTraits<false>::LoadSrc(ub_s, seqs_in, in_b);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    int32_t prev = off_in[0];
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(ub_d, pad, static_cast<uint8_t>((out_b + 255u) >> 8), 1, 1, 8, 8);
    build_stride4_offsets(ub_t, 64u);
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    int32_t cur[4] = {0, 0, 0, 0};
    for (int32_t b = 0; b < bsz; ++b)
    {
        const int32_t next = off_in[b + 1];
        const int32_t slen = next - prev;
        const int32_t row_dst = select_four_bkt_row(slen, cap, edges, cur);
        if (row_dst >= 0)
        {
            vgather_span_u32(ub_d, ub_t, ub_s, static_cast<uint32_t>(prev * nc),
                             static_cast<uint32_t>(row_dst * nc), static_cast<uint32_t>(slen * nc));
        }
        prev = next;
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(packed_out),
                              ub_d, 0, 1, out_b, 0, 0, 0, 0);
}

__aicore__ __attribute__((always_inline)) inline void pack_multi_bkt_u32_sb1(
    __gm__ const int32_t* __restrict__ off_in, __gm__ uint8_t* __restrict__ mask_out,
    __gm__ int32_t* __restrict__ inv_out, __gm__ int32_t* __restrict__ caps_out,
    uint64_t pack_w, const int32_t edges[4])
{
    const int32_t bsz = static_cast<int32_t>(pack_w & 0x3Fu);
    const int32_t cap = static_cast<int32_t>((pack_w >> 6) & 0x3Fu);
    const int32_t ng = static_cast<int32_t>((pack_w >> 12) & 0x3u) + 1;
    const int32_t tot_m = ng * cap;

    __ubuf__ int32_t* ub_i = reinterpret_cast<__ubuf__ int32_t*>(0);
    __ubuf__ int32_t* ub_c = reinterpret_cast<__ubuf__ int32_t*>(256);
    __ubuf__ uint64_t* ub_m = reinterpret_cast<__ubuf__ uint64_t*>(512);
    int32_t prev = off_in[0];
    int32_t cur[4] = {0, 0, 0, 0};
    for (int32_t b = 0; b < bsz; ++b)
    {
        const int32_t next = off_in[b + 1];
        ub_i[b] = select_four_bkt_row(next - prev, cap, edges, cur);
        prev = next;
    }
    for (int32_t k = 0; k < 4; ++k)
    {
        ub_c[k] = cur[k];
    }
    write_mask_bytes64(ub_m, build_multi_mask_bits(ng, cap, cur));
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b8(mask_out, reinterpret_cast<__ubuf__ uint8_t*>(ub_m),
                             0, 1, static_cast<uint32_t>(tot_m), 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(inv_out, ub_i, 0, 1, static_cast<uint32_t>(bsz * 4), 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(caps_out, ub_c, 0, 1, static_cast<uint32_t>(ng * 4), 0, 0, 0, 0);
}
#endif

__aicore__ inline void pack_multi_bkt_u32(
    __gm__ const uint8_t* __restrict__ seqs_in, __gm__ const int32_t* __restrict__ off_in,
    __gm__ uint8_t* __restrict__ packed_out, __gm__ uint8_t* __restrict__ mask_out,
    __gm__ int32_t* __restrict__ inv_out, __gm__ int32_t* __restrict__ caps_out,
    uint64_t pack_w, uint64_t edges_w)
{
#ifdef __DAV_C220_VEC__
    const int32_t edges[4] = {
        static_cast<int32_t>(edges_w & 0xFFFFu),
        static_cast<int32_t>((edges_w >> 16) & 0xFFFFu),
        static_cast<int32_t>((edges_w >> 32) & 0xFFFFu),
        static_cast<int32_t>((edges_w >> 48) & 0xFFFFu),
    };
    if (get_subblockid() == 0)
    {
        pack_multi_bkt_u32_sb0(seqs_in, off_in, packed_out, pack_w, edges);
    }
    else
    {
        pack_multi_bkt_u32_sb1(off_in, mask_out, inv_out, caps_out, pack_w, edges);
    }
#endif
}

}  // namespace ls_pack_v175

#endif  // BUCKET_PACK_MASK_BPM_MULTI_KERNELS_H_
