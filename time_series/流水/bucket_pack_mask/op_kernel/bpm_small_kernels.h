/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BUCKET_PACK_MASK_BPM_SMALL_KERNELS_H_
#define BUCKET_PACK_MASK_BPM_SMALL_KERNELS_H_

#include "bpm_common.h"

namespace ls_pack_v175
{
struct TwoBktParams
{
    int32_t cap;
    uint32_t flg;
    int32_t nc;
    int32_t nr;
    int32_t bsz;
    int32_t e0;
    int32_t e1;
    uint32_t pad;
};

__aicore__ __attribute__((always_inline)) inline TwoBktParams decode_two_bkt_params(uint64_t meta, uint64_t bnd_pad)
{
    TwoBktParams p{};
    p.cap = static_cast<int32_t>(meta & 0xFFFFu);
    p.flg = static_cast<uint32_t>((meta >> 16) & 0xFFu);
    p.nc = static_cast<int32_t>((meta >> 24) & 0xFFFFu);
    p.nr = static_cast<int32_t>((meta >> 40) & 0xFFFFu);
    p.bsz = static_cast<int32_t>((meta >> 56) & 0xFFu);
    p.e0 = static_cast<int32_t>(bnd_pad & 0xFFFFu);
    p.e1 = static_cast<int32_t>((bnd_pad >> 16) & 0xFFFFu);
    p.pad = static_cast<uint32_t>(bnd_pad >> 32);
    return p;
}

__aicore__ inline void pack_empty_small(__gm__ int32_t* __restrict__ inv_out, uint32_t nbytes)
{
#ifdef __DAV_C220_VEC__
    if (get_subblockid() != 0)
    {
        return;
    }
    __ubuf__ uint32_t* scratch = reinterpret_cast<__ubuf__ uint32_t*>(0);
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(scratch, 0xFFFFFFFFu, 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(inv_out, reinterpret_cast<__ubuf__ int32_t*>(scratch),
                              0, 1, nbytes, 0, 0, 0, 0);
#endif
}

__aicore__ inline void pack_empty_large(__gm__ int32_t* __restrict__ inv_out, int64_t bsz, int64_t workers)
{
#ifdef __DAV_C220_VEC__
    const int64_t wid = static_cast<int64_t>(get_block_idx()) * 2 + static_cast<int64_t>(get_subblockid());
    if (wid >= workers)
    {
        return;
    }
    constexpr int64_t OFF_BLK = 4096LL;
    __ubuf__ int32_t* ub_inv = reinterpret_cast<__ubuf__ int32_t*>(0);
    const int64_t span = (CeilDivI64(bsz, workers) + 15) & ~15LL;
    const int64_t s0 = wid * span;
    const int64_t s1 = (s0 + span < bsz) ? (s0 + span) : bsz;
    if (s0 >= s1)
    {
        return;
    }
    const int64_t fl = (s1 - s0 < OFF_BLK) ? (s1 - s0) : OFF_BLK;
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(ub_inv), 0xFFFFFFFFu,
               static_cast<uint8_t>((fl + 63) >> 6), 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    for (int64_t p = s0; p < s1; p += OFF_BLK)
    {
        const int64_t n = (s1 - p < OFF_BLK) ? (s1 - p) : OFF_BLK;
        copy_ubuf_to_gm_align_b32(inv_out + p, ub_inv, 0, 1, static_cast<uint32_t>(n * 4), 0, 0, 0, 0);
    }
#endif
}

#ifdef __DAV_C220_VEC__
__aicore__ __attribute__((always_inline)) inline void pack_ident_small_sb0(
    __gm__ const uint8_t* __restrict__ seqs_in, __gm__ uint8_t* __restrict__ packed_out,
    __gm__ uint8_t* __restrict__ mask_out, __gm__ int32_t* __restrict__ caps_out, uint64_t desc)
{
    const uint32_t nbytes = static_cast<uint32_t>(desc & 0xFFFFFFFFULL);
    const int32_t nrows = static_cast<int32_t>((desc >> 32) & 0xFFFFu);
    const uint32_t flg = static_cast<uint32_t>((desc >> 48) & 0xFFu);
    __ubuf__ uint64_t* ub_m = reinterpret_cast<__ubuf__ uint64_t*>(0);
    __ubuf__ int32_t* ub_c = reinterpret_cast<__ubuf__ int32_t*>(128);
    __ubuf__ uint8_t* ub_p = reinterpret_cast<__ubuf__ uint8_t*>(256);

    if ((flg & 4u) != 0u)
    {
        copy_gm_to_ubuf(ub_p, const_cast<__gm__ uint8_t*>(seqs_in),
                        0, 1, static_cast<uint16_t>((nbytes + 31u) >> 5), 0, 0);
    }
    else
    {
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(ub_p),
                                  const_cast<__gm__ uint32_t*>(reinterpret_cast<__gm__ const uint32_t*>(seqs_in)),
                                  0, 1, nbytes, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);

    fill_mask_ones_u64(ub_m, nrows);
    ub_c[0] = nrows;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    store_mask_aligned(mask_out, ub_m, static_cast<uint32_t>(nrows), (flg & 2u) != 0u);
    copy_ubuf_to_gm_align_b32(caps_out, ub_c, 0, 1, 4, 0, 0, 0, 0);

    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    if ((flg & 1u) != 0u)
    {
        copy_ubuf_to_gm(packed_out, ub_p, 0, 1, static_cast<uint16_t>(nbytes >> 5), 0, 0);
    }
    else
    {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(packed_out),
                                  reinterpret_cast<__ubuf__ uint32_t*>(ub_p),
                                  0, 1, nbytes, 0, 0, 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void pack_ident_small_sb1(
    __gm__ const int32_t* __restrict__ off_in, __gm__ int32_t* __restrict__ inv_out, uint64_t desc)
{
    const int32_t bsz = static_cast<int32_t>((desc >> 56) & 0xFFu);
    __ubuf__ int32_t* ub_i = reinterpret_cast<__ubuf__ int32_t*>(0);
    int32_t prev = off_in[0];
    for (int32_t b = 0; b < bsz; ++b)
    {
        const int32_t next = off_in[b + 1];
        ub_i[b] = (next > prev) ? prev : -1;
        prev = next;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(inv_out, ub_i, 0, 1, static_cast<uint32_t>(bsz * 4), 0, 0, 0, 0);
}
#endif

__aicore__ inline void pack_ident_small(
    __gm__ const uint8_t* __restrict__ seqs_in, __gm__ const int32_t* __restrict__ off_in,
    __gm__ uint8_t* __restrict__ packed_out, __gm__ uint8_t* __restrict__ mask_out,
    __gm__ int32_t* __restrict__ inv_out, __gm__ int32_t* __restrict__ caps_out, uint64_t desc)
{
#ifdef __DAV_C220_VEC__
    if (get_subblockid() == 0)
    {
        pack_ident_small_sb0(seqs_in, packed_out, mask_out, caps_out, desc);
    }
    else
    {
        pack_ident_small_sb1(off_in, inv_out, desc);
    }
#endif
}

__aicore__ __attribute__((always_inline)) inline int32_t select_two_bkt_slot(
    int32_t slen, int32_t e0, int32_t e1, int32_t delta, int32_t& p0, int32_t& p1)
{
    if (slen <= 0)
    {
        return -1;
    }
    if (slen <= e0)
    {
        const int32_t dst = p0;
        p0 += delta;
        return dst;
    }
    if (slen <= e1)
    {
        const int32_t dst = p1;
        p1 += delta;
        return dst;
    }
    return -1;
}

#ifdef __DAV_C220_VEC__
template <bool IsF16>
struct TwoBktTraits;

template <>
struct TwoBktTraits<false>
{
    static constexpr uint32_t kElemBytes = 4u;

    __aicore__ __attribute__((always_inline)) static inline void LoadSrc(
        __ubuf__ uint8_t* ub_s, __gm__ const uint8_t* seqs_in, uint32_t in_b)
    {
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(ub_s),
                                  const_cast<__gm__ uint32_t*>(reinterpret_cast<__gm__ const uint32_t*>(seqs_in)),
                                  0, 1, in_b, 0, 0, 0, 0);
    }

    __aicore__ __attribute__((always_inline)) static inline void BuildOffsets(__ubuf__ uint64_t* ub_t, uint32_t out_n)
    {
        build_stride4_offsets(ub_t, out_n);
    }

    __aicore__ __attribute__((always_inline)) static inline void Gather(
        __ubuf__ uint32_t* ub_d, __ubuf__ uint64_t* ub_t, __ubuf__ uint8_t* ub_s,
        int32_t src_el, int32_t dst_el, uint32_t cnt)
    {
        const uint32_t lo = static_cast<uint32_t>(dst_el);
        const uint32_t hi = lo + cnt;
        set_vector_mask(0, (~0ULL >> (64u - hi)) & (~0ULL << lo));
        vgather(ub_d, reinterpret_cast<__ubuf__ uint32_t*>(ub_t),
                reinterpret_cast<uintptr_t>(ub_s + (src_el - dst_el) * 4), 8, 1);
    }

    __aicore__ __attribute__((always_inline)) static inline void StoreDst(
        __gm__ uint8_t* packed_out, __ubuf__ uint32_t* ub_d, uint32_t out_b, uint32_t flg)
    {
        if ((flg & 2u) != 0u)
        {
            copy_ubuf_to_gm(packed_out, reinterpret_cast<__ubuf__ uint8_t*>(ub_d),
                            0, 1, static_cast<uint16_t>(out_b >> 5), 0, 0);
        }
        else
        {
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(packed_out),
                                      ub_d, 0, 1, out_b, 0, 0, 0, 0);
        }
    }
};

template <>
struct TwoBktTraits<true>
{
    static constexpr uint32_t kElemBytes = 2u;

    __aicore__ __attribute__((always_inline)) static inline void LoadSrc(
        __ubuf__ uint8_t* ub_s, __gm__ const uint8_t* seqs_in, uint32_t in_b)
    {
        copy_gm_to_ubuf(ub_s, const_cast<__gm__ uint8_t*>(seqs_in),
                        0, 1, static_cast<uint16_t>((in_b + 31u) >> 5), 0, 0);
    }

    __aicore__ __attribute__((always_inline)) static inline void BuildOffsets(__ubuf__ uint64_t* ub_t, uint32_t out_n)
    {
        build_stride2_offsets(ub_t, out_n);
    }

    __aicore__ __attribute__((always_inline)) static inline void Gather(
        __ubuf__ uint32_t* ub_d, __ubuf__ uint64_t* ub_t, __ubuf__ uint8_t* ub_s,
        int32_t src_el, int32_t dst_el, uint32_t cnt)
    {
        const uint32_t lo = static_cast<uint32_t>(dst_el);
        const uint32_t hi = lo + cnt;
        const uint64_t lo_hi = (hi < 64u) ? (~0ULL >> (64u - hi)) : ~0ULL;
        const uint64_t m_lo = (lo < 64u) ? ((~0ULL << lo) & lo_hi) : 0ULL;
        const uint64_t hi_lo = (lo > 64u) ? (~0ULL << (lo - 64u)) : ~0ULL;
        const uint64_t m_hi = (hi > 64u) ? ((~0ULL >> (128u - hi)) & hi_lo) : 0ULL;
        set_vector_mask(m_hi, m_lo);
        vgather(reinterpret_cast<__ubuf__ uint16_t*>(ub_d),
                reinterpret_cast<__ubuf__ uint32_t*>(ub_t),
                reinterpret_cast<uintptr_t>(ub_s + (src_el - dst_el) * 2), 8, 1);
    }

    __aicore__ __attribute__((always_inline)) static inline void StoreDst(
        __gm__ uint8_t* packed_out, __ubuf__ uint32_t* ub_d, uint32_t out_b, uint32_t flg)
    {
        (void)flg;
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(packed_out),
                                  ub_d, 0, 1, out_b, 0, 0, 0, 0);
    }
};

template <bool IsF16>
__aicore__ __attribute__((always_inline)) inline void pack_two_bkt_data_sb0(
    __gm__ const uint8_t* __restrict__ seqs_in, __gm__ const int32_t* __restrict__ off_in,
    __gm__ uint8_t* __restrict__ packed_out, uint64_t meta, uint64_t bnd_pad)
{
    using Traits = TwoBktTraits<IsF16>;
    const TwoBktParams pr = decode_two_bkt_params(meta, bnd_pad);
    const uint32_t in_b = static_cast<uint32_t>(pr.nr * pr.nc) * Traits::kElemBytes;
    const uint32_t out_n = static_cast<uint32_t>(2 * pr.cap * pr.nc);
    const uint32_t out_b = out_n * Traits::kElemBytes;

    __ubuf__ uint32_t* ub_d = reinterpret_cast<__ubuf__ uint32_t*>(0);
    __ubuf__ uint64_t* ub_t = reinterpret_cast<__ubuf__ uint64_t*>(256);
    __ubuf__ uint8_t* ub_s = reinterpret_cast<__ubuf__ uint8_t*>(768);

    Traits::LoadSrc(ub_s, seqs_in, in_b);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    int32_t prev = off_in[0];
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(ub_d, pr.pad, 1, 1, 1, 8, 8);
    Traits::BuildOffsets(ub_t, out_n);
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    int32_t p0 = 0;
    int32_t p1 = pr.cap * pr.nc;
    int32_t src_el = prev * pr.nc;
    for (int32_t b = 0; b < pr.bsz; ++b)
    {
        const int32_t next = off_in[b + 1];
        const int32_t next_el = next * pr.nc;
        const int32_t delta = next_el - src_el;
        const int32_t dst_el = select_two_bkt_slot(next - prev, pr.e0, pr.e1, delta, p0, p1);
        if (dst_el >= 0)
        {
            Traits::Gather(ub_d, ub_t, ub_s, src_el, dst_el, static_cast<uint32_t>(delta));
        }
        prev = next;
        src_el = next_el;
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    Traits::StoreDst(packed_out, ub_d, out_b, pr.flg);
}

__aicore__ __attribute__((always_inline)) inline void pack_two_bkt_meta_sb1(
    __gm__ const int32_t* __restrict__ off_in, __gm__ uint8_t* __restrict__ mask_out,
    __gm__ int32_t* __restrict__ inv_out, __gm__ int32_t* __restrict__ caps_out,
    uint64_t meta, uint64_t bnd_pad)
{
    const TwoBktParams pr = decode_two_bkt_params(meta, bnd_pad);
    __ubuf__ int32_t* ub_i = reinterpret_cast<__ubuf__ int32_t*>(0);
    __ubuf__ uint64_t* ub_m = reinterpret_cast<__ubuf__ uint64_t*>(256);
    __ubuf__ int32_t* ub_c = reinterpret_cast<__ubuf__ int32_t*>(512);
    int32_t prev = off_in[0];
    int32_t n0 = 0;
    int32_t p1 = pr.cap;
    for (int32_t b = 0; b < pr.bsz; ++b)
    {
        const int32_t next = off_in[b + 1];
        const int32_t slen = next - prev;
        ub_i[b] = select_two_bkt_slot(slen, pr.e0, pr.e1, slen, n0, p1);
        prev = next;
    }
    const int32_t n1 = p1 - pr.cap;
    *reinterpret_cast<__ubuf__ uint64_t*>(ub_c) =
        static_cast<uint64_t>(static_cast<uint32_t>(n0)) |
        (static_cast<uint64_t>(static_cast<uint32_t>(n1)) << 32);
    const uint64_t bits = static_cast<uint64_t>(((1u << n0) - 1u) | (((1u << n1) - 1u) << pr.cap));
    write_mask_bytes32(ub_m, bits);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    store_mask_aligned(mask_out, ub_m, static_cast<uint32_t>(2 * pr.cap), (pr.flg & 4u) != 0u);
    copy_ubuf_to_gm_align_b32(inv_out, ub_i, 0, 1, static_cast<uint32_t>(pr.bsz * 4), 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(caps_out, ub_c, 0, 1, 8, 0, 0, 0, 0);
}
#endif

__aicore__ inline void pack_two_bkt_u32(
    __gm__ const uint8_t* __restrict__ seqs_in, __gm__ const int32_t* __restrict__ off_in,
    __gm__ uint8_t* __restrict__ packed_out, __gm__ uint8_t* __restrict__ mask_out,
    __gm__ int32_t* __restrict__ inv_out, __gm__ int32_t* __restrict__ caps_out,
    uint64_t meta, uint64_t bnd_pad)
{
#ifdef __DAV_C220_VEC__
    if (get_subblockid() == 0)
    {
        pack_two_bkt_data_sb0<false>(seqs_in, off_in, packed_out, meta, bnd_pad);
    }
    else
    {
        pack_two_bkt_meta_sb1(off_in, mask_out, inv_out, caps_out, meta, bnd_pad);
    }
#endif
}

__aicore__ inline void pack_two_bkt_f16(
    __gm__ const uint8_t* __restrict__ seqs_in, __gm__ const int32_t* __restrict__ off_in,
    __gm__ uint8_t* __restrict__ packed_out, __gm__ uint8_t* __restrict__ mask_out,
    __gm__ int32_t* __restrict__ inv_out, __gm__ int32_t* __restrict__ caps_out,
    uint64_t meta, uint64_t bnd_pad)
{
#ifdef __DAV_C220_VEC__
    if (get_subblockid() == 0)
    {
        pack_two_bkt_data_sb0<true>(seqs_in, off_in, packed_out, meta, bnd_pad);
    }
    else
    {
        pack_two_bkt_meta_sb1(off_in, mask_out, inv_out, caps_out, meta, bnd_pad);
    }
#endif
}

}  // namespace ls_pack_v175

#endif  // BUCKET_PACK_MASK_BPM_SMALL_KERNELS_H_
