/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BODY_SLICE_COLD_RING_H_
#define BODY_SLICE_COLD_RING_H_

#include "body_slice_common.h"

namespace body_slice_detail
{
__aicore__ inline void SelectVcopyRingParams(uint32_t pair_b, uint32_t out_pl_b, uint32_t S2u,
                                             uint32_t& nbuf, uint32_t& mp)
{
    nbuf = 2U;
    mp = 1U;
    uint32_t max_mp_v = SafeDivU32(255U, S2u);
    if (4U * 2U * pair_b <= kUbLim && max_mp_v >= 2U) {
        nbuf = 4U;
        mp = SafeDivU32(kUbLim, 4U * pair_b);
        if (mp > max_mp_v) {
            mp = max_mp_v;
        }
        uint32_t mp_cap = (out_pl_b <= 4096U) ? 4U : 2U;
        if (mp > mp_cap) {
            mp = mp_cap;
        }
    } else if (4U * pair_b <= kUbLim) {
        nbuf = 4U;
        mp = 1U;
    }
}

struct VcopyRingOrigin
{
    int64_t s0, s1;
    uint32_t s2_u32;
};

__aicore__ inline VcopyRingOrigin LoadVcopyRingOrigin(__ubuf__ const int32_t* ust, uint32_t p_b,
                                                      uint32_t st_base_b, int64_t D1, int64_t D2,
                                                      int64_t D3, int64_t eb)
{
    uint32_t mo = (p_b - st_base_b) * 3U;
    VcopyRingOrigin o{};
    o.s0 = ls_norm_nonneg64(ust[mo], D1);
    o.s1 = ls_norm_nonneg64(ust[mo + 1U], D2);
    o.s2_u32 = static_cast<uint32_t>((ls_norm_nonneg64(ust[mo + 2U], D3) * eb) >> 2);
    return o;
}

__aicore__ inline void RunVcopyRingLoop(
    __gm__ const uint32_t* x, __ubuf__ const int32_t* ust, __gm__ uint32_t* y,
    int64_t D1, int64_t D2, int64_t D3, uint32_t S1, int64_t S2, int64_t eb,
    uint16_t d3_blk, uint16_t s3_blk, uint16_t pl_in_blk, uint16_t gap_in_blk,
    int64_t s23_u32, uint32_t o_base, uint32_t mp, uint32_t p0, uint32_t p1,
    uint32_t b_lo, uint32_t st_base_b)
{
#if BS_HAS_AIV_INTRINSICS
    int64_t d3_u32 = (D3 * eb) >> 2;
    int64_t d23_u32 = D2 * d3_u32;
    uint32_t n_it = CountBatchedIters(p0, p1, b_lo, S1, mp);
    uint32_t p_cur = p0;
    uint32_t p_b = b_lo;
    uint32_t p_o1 = p0 - b_lo * S1;
    VcopyRingOrigin org = LoadVcopyRingOrigin(ust, p_b, st_base_b, D1, D2, D3, eb);
    uint16_t s2_s3_blk = static_cast<uint16_t>(S2) * s3_blk;
    #pragma unroll(1)
    for (uint32_t it = 0U; it < n_it; ++it) {
        uint32_t pk = (p1 - p_cur > S1 - p_o1) ? (S1 - p_o1) : (p1 - p_cur);
        pk = (pk > mp) ? mp : pk;
        int64_t xoff = (static_cast<int64_t>(p_b) * D1 + org.s0 + p_o1) * d23_u32 + org.s1 * d3_u32;
        copy_gm_to_ubuf(ub_ptr_off<uint32_t>(0U), const_cast<__gm__ uint32_t*>(x) + xoff,
                        0, static_cast<uint16_t>(pk), pl_in_blk, gap_in_blk, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vcopy(ub_ptr_off<uint32_t>(o_base), ub_ptr_off<uint32_t>(0U) + org.s2_u32,
              static_cast<uint8_t>(pk * static_cast<uint32_t>(S2)), 1, 1, s3_blk, d3_blk);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(y + static_cast<int64_t>(p_cur) * s23_u32,
                        ub_ptr_off<uint32_t>(o_base), 0, 1, static_cast<uint16_t>(pk * s2_s3_blk), 0, 0);
        pipe_barrier(PIPE_ALL);
        p_cur += pk;
        p_o1 += pk;
        if (p_o1 == S1 && p_cur < p1) {
            p_o1 = 0U;
            org = LoadVcopyRingOrigin(ust, ++p_b, st_base_b, D1, D2, D3, eb);
        }
    }
#else
    (void)x; (void)ust; (void)y; (void)D1; (void)D2; (void)D3; (void)S1; (void)S2; (void)eb; (void)d3_blk;
    (void)s3_blk; (void)pl_in_blk; (void)gap_in_blk; (void)s23_u32; (void)o_base; (void)mp; (void)p0; (void)p1;
    (void)b_lo; (void)st_base_b;
#endif
}

__aicore__ inline void LoadSingleBatchTile(__gm__ const uint32_t* xp, uint32_t idx,
                                           uint32_t gn, uint32_t kT, uint32_t slot_b)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t sl = idx & 3U;
    uint32_t o = idx * kT;
    uint16_t w = static_cast<uint16_t>((gn - o < kT) ? (gn - o) : kT);
    copy_gm_to_ubuf(ub_ptr_off<uint32_t>(sl * slot_b),
                    const_cast<__gm__ uint32_t*>(xp) + static_cast<int64_t>(o) * 8, 0, 1, w, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(sl));
#else
    (void)xp; (void)idx; (void)gn; (void)kT; (void)slot_b;
#endif
}

__aicore__ inline void Plane1DRingSingleBatch(
    __gm__ const uint32_t* x, __ubuf__ const int32_t* ust, __gm__ uint32_t* y,
    int64_t D1, uint32_t d23_blk, uint32_t bat_blk, int64_t d123_blk,
    uint32_t g0, uint32_t gn, uint32_t b_lo, uint32_t st_base, uint32_t kT, uint32_t slot_b)
{
#if BS_HAS_AIV_INTRINSICS
    int64_t s0 = ls_norm_nonneg64(ust[(b_lo - st_base) * 3U], D1);
    int64_t xoff = (static_cast<int64_t>(b_lo) * d123_blk + s0 * static_cast<int64_t>(d23_blk) +
                    (g0 - b_lo * bat_blk)) * 8;
    __gm__ const uint32_t* xp = x + xoff;
    __gm__ uint32_t* yp = y + static_cast<int64_t>(g0) * 8;
    uint32_t n_it = SafeDivU32(gn + kT - 1U, kT);
    uint32_t pre = (n_it < 2U) ? n_it : 2U;
    for (uint32_t p = 0U; p < pre; ++p) {
        LoadSingleBatchTile(xp, p, gn, kT, slot_b);
    }
    for (uint32_t it = 0U; it < n_it; ++it) {
        uint32_t sl = it & 3U;
        uint32_t o = it * kT;
        uint16_t w = static_cast<uint16_t>((gn - o < kT) ? (gn - o) : kT);
        wait_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(sl));
        copy_ubuf_to_gm(yp + static_cast<int64_t>(o) * 8, ub_ptr_off<uint32_t>(sl * slot_b), 0, 1, w, 0, 0);
        if (it + 4U < n_it) {
            set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(sl));
        }
        uint32_t nit = it + pre;
        if (nit < n_it) {
            if (nit >= 4U) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(nit & 3U));
            }
            LoadSingleBatchTile(xp, nit, gn, kT, slot_b);
        }
    }
#else
    (void)x; (void)ust; (void)y; (void)D1; (void)d23_blk; (void)bat_blk;
    (void)d123_blk; (void)g0; (void)gn; (void)b_lo; (void)st_base; (void)kT; (void)slot_b;
#endif
}

struct Plane1DRingCursor
{
    uint32_t p_g, p_b, p_off, p_it;
    int64_t p_s0;
    uint64_t sl_lens;
};

__aicore__ inline void PrefetchPlane1DRingSlot(
    __gm__ const uint32_t* x, __ubuf__ const int32_t* ust, int64_t D1, uint32_t d23_blk,
    uint32_t bat_blk, int64_t d123_blk, uint32_t g1, uint32_t st_base, uint32_t kT,
    uint32_t slot_b, Plane1DRingCursor& rc)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t nsl = rc.p_it & 3U;
    if (rc.p_it >= 4U) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(nsl));
    }
    uint32_t rem = (g1 - rc.p_g > bat_blk - rc.p_off) ? (bat_blk - rc.p_off) : (g1 - rc.p_g);
    uint32_t len = (rem > kT) ? kT : rem;
    rc.sl_lens = (rc.sl_lens & ~(0xFFFFULL << (nsl * 16U))) | (static_cast<uint64_t>(len) << (nsl * 16U));
    int64_t xoff = (static_cast<int64_t>(rc.p_b) * d123_blk + rc.p_s0 * static_cast<int64_t>(d23_blk) + rc.p_off) * 8;
    copy_gm_to_ubuf(ub_ptr_off<uint32_t>(nsl * slot_b),
                    const_cast<__gm__ uint32_t*>(x) + xoff, 0, 1, static_cast<uint16_t>(len), 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(nsl));
    rc.p_g += len;
    rc.p_off += len;
    ++rc.p_it;
    if (rc.p_off == bat_blk && rc.p_g < g1) {
        rc.p_off = 0U;
        ++rc.p_b;
        rc.p_s0 = ls_norm_nonneg64(ust[(rc.p_b - st_base) * 3U], D1);
    }
#else
    (void)x; (void)ust; (void)D1; (void)d23_blk; (void)bat_blk;
    (void)d123_blk; (void)g1; (void)st_base; (void)kT; (void)slot_b; (void)rc;
#endif
}

__aicore__ inline void Plane1DRingMultiBatch(
    __gm__ const uint32_t* x, __ubuf__ const int32_t* ust, __gm__ uint32_t* y,
    int64_t D1, uint32_t d23_blk, uint32_t bat_blk, int64_t d123_blk,
    uint32_t g0, uint32_t gn, uint32_t b_lo, uint32_t st_base, uint32_t kT, uint32_t slot_b)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t g1 = g0 + gn;
    uint32_t n_it = CountBatchedIters(g0, g1, b_lo, bat_blk, kT);
    Plane1DRingCursor rc{g0, b_lo, g0 - b_lo * bat_blk, 0U, ls_norm_nonneg64(ust[(b_lo - st_base) * 3U], D1), 0ULL};
    uint32_t c_g = g0;
    for (uint32_t it = 0U; it < n_it; ++it) {
        while (rc.p_it < n_it && rc.p_it <= it + 1U) {
            PrefetchPlane1DRingSlot(x, ust, D1, d23_blk, bat_blk, d123_blk, g1, st_base, kT, slot_b, rc);
        }
        uint32_t sl = it & 3U;
        uint32_t clen = static_cast<uint32_t>((rc.sl_lens >> (sl * 16U)) & 0xFFFFULL);
        wait_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(sl));
        copy_ubuf_to_gm(y + static_cast<int64_t>(c_g) * 8,
                        ub_ptr_off<uint32_t>(sl * slot_b), 0, 1, static_cast<uint16_t>(clen), 0, 0);
        if (it + 4U < n_it) {
            set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(sl));
        }
        c_g += clen;
    }
#else
    (void)x; (void)ust; (void)y; (void)D1; (void)d23_blk; (void)bat_blk;
    (void)d123_blk; (void)g0; (void)gn; (void)b_lo; (void)st_base; (void)kT; (void)slot_b;
#endif
}

}  // namespace body_slice_detail

namespace ls39b_cold
{
template <int>
inline __aicore__ __attribute__((noinline)) void ls_strip_fallback(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, __ubuf__ int32_t* ust, uint32_t B, int64_t D1, int64_t D2, int64_t D3,
    uint32_t S1, int64_t S2, int64_t S3, int32_t is_f16, uint32_t bid, uint32_t nb, uint32_t unit_ok)
{
#if BS_HAS_AIV_INTRINSICS
    using namespace body_slice_detail;
    uint32_t tot_p = B * S1;
    uint32_t pq = SafeDivU32(tot_p, nb);
    uint32_t pr = SafeModU32(tot_p, nb);
    uint32_t p0 = bid * pq + ((bid < pr) ? bid : pr);
    uint32_t pn = pq + ((bid < pr) ? 1U : 0U);
    if (pn == 0U) {
        return;
    }
    if (unit_ok != 0U && B == 1U) {
        cold_3d_unalign_s2<0>(x, ust, y, D1, D2, D3, S1, S2, S3, is_f16, p0, p0 + pn, 0U);
        return;
    }
    crop_fallback_planes<0>(x, st, sp, y, D1, D2, D3, S1, S2, S3, is_f16, p0, pn);
#else
    (void)x; (void)st; (void)sp; (void)y; (void)ust; (void)B; (void)D1; (void)D2; (void)D3;
    (void)S1; (void)S2; (void)S3; (void)is_f16; (void)bid; (void)nb; (void)unit_ok;
#endif
}

template <int>
inline __aicore__ __attribute__((noinline)) void ls_mp_fallback(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, __ubuf__ int32_t* ust, int64_t D1, int64_t D2, int64_t D3,
    int64_t S1, int64_t S2, int64_t S3, int32_t is_f16, uint32_t p0, uint32_t pn, uint32_t flags)
{
#if BS_HAS_AIV_INTRINSICS
    if (flags == 3U) {
        vcopy_ring_fallback<0>(x, ust, y, D1, D2, D3, static_cast<uint32_t>(S1), S2, S3, is_f16, p0, p0 + pn, 0U);
    } else if (flags == 1U) {
        cold_3d_unalign_s2<0>(x, ust, y, D1, D2, D3, S1, S2, S3, is_f16, p0, p0 + pn, 0U);
    } else {
        crop_fallback_planes<0>(x, st, sp, y, D1, D2, D3, S1, S2, S3, is_f16, p0, pn);
    }
#else
    (void)x; (void)st; (void)sp; (void)y; (void)ust; (void)D1; (void)D2; (void)D3;
    (void)S1; (void)S2; (void)S3; (void)is_f16; (void)p0; (void)pn; (void)flags;
#endif
}

template <int>
inline __aicore__ __attribute__((noinline)) void vcopy_ring_fallback(
    __gm__ const uint32_t* x, __ubuf__ int32_t* ust, __gm__ uint32_t* y,
    int64_t D1, int64_t D2, int64_t D3, uint32_t S1, int64_t S2, int64_t S3,
    int32_t is_f16, uint32_t p0, uint32_t p1, uint32_t st_base_b)
{
#if BS_HAS_AIV_INTRINSICS
    using namespace body_slice_detail;
    int64_t eb = is_f16 ? 2LL : 4LL;
    uint16_t d3_blk = static_cast<uint16_t>((D3 * eb) >> 5);
    uint16_t s3_blk = static_cast<uint16_t>((S3 * eb) >> 5);
    uint16_t pl_in_blk = static_cast<uint16_t>((S2 * D3 * eb) >> 5);
    uint16_t gap_in_blk = static_cast<uint16_t>(((D2 - S2) * D3 * eb) >> 5);
    uint32_t in_pl_b = static_cast<uint32_t>(S2 * D3 * eb);
    uint32_t out_pl_b = static_cast<uint32_t>(S2 * S3 * eb);
    uint32_t nbuf = 2U;
    uint32_t mp = 1U;
    SelectVcopyRingParams(in_pl_b + out_pl_b, out_pl_b, static_cast<uint32_t>(S2), nbuf, mp);
    uint32_t in_sl = mp * in_pl_b;
    uint32_t out_sl = mp * out_pl_b;
    if (nbuf * (in_sl + out_sl) > kUbLim) {
        cold_3d_unalign_s2<0>(x, ust, y, D1, D2, D3, S1, S2, S3, is_f16, p0, p1, st_base_b);
        return;
    }
    SetS3BlockMask(s3_blk);
    RunVcopyRingLoop(x, ust, y, D1, D2, D3, S1, S2, eb, d3_blk, s3_blk, pl_in_blk, gap_in_blk,
                     (S2 * S3 * eb) >> 2, nbuf * in_sl, mp, p0, p1, SafeDivU32(p0, S1), st_base_b);
#else
    (void)x; (void)ust; (void)y; (void)D1; (void)D2; (void)D3;
    (void)S1; (void)S2; (void)S3; (void)is_f16; (void)p0; (void)p1; (void)st_base_b;
#endif
}

template <int>
inline __aicore__ __attribute__((noinline)) void plane1d_ring_fallback(
    __gm__ const uint32_t* x, __ubuf__ int32_t* ust, __gm__ uint32_t* y,
    int64_t D1, uint32_t d23_blk, uint32_t bat_blk, int64_t d123_blk,
    uint32_t g0, uint32_t gn, uint32_t b_lo, uint32_t b_hi, uint32_t st_base)
{
#if BS_HAS_AIV_INTRINSICS
    using namespace body_slice_detail;
    uint32_t kT = (gn <= 6144U) ? 512U : 1024U;
    if (gn < kT) {
        kT = gn;
    }
    uint32_t slot_b = kT * 32U;
    if (b_lo == b_hi) {
        Plane1DRingSingleBatch(x, ust, y, D1, d23_blk, bat_blk, d123_blk, g0, gn, b_lo, st_base, kT, slot_b);
        return;
    }
    Plane1DRingMultiBatch(x, ust, y, D1, d23_blk, bat_blk, d123_blk, g0, gn, b_lo, st_base, kT, slot_b);
#else
    (void)x; (void)ust; (void)y; (void)D1; (void)d23_blk; (void)bat_blk;
    (void)d123_blk; (void)g0; (void)gn; (void)b_lo; (void)b_hi; (void)st_base;
#endif
}

}  // namespace ls39b_cold

#endif  // BODY_SLICE_COLD_RING_H_
