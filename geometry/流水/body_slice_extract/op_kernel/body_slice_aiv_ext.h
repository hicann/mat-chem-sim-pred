/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BODY_SLICE_AIV_EXT_H_
#define BODY_SLICE_AIV_EXT_H_

#include "body_slice_common.h"

namespace body_slice_detail
{
__aicore__ inline void k_ls39b_3d_vred_vec(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, uint64_t pBD1, uint64_t pD23S1, uint64_t pS23_f16)
{
#if BS_HAS_AIV_INTRINSICS
    CropPlaneCtx ctx;
    if (!PrepareCropPlanesMeta(x, st, sp, y, pBD1, pD23S1, pS23_f16, ctx)) {
        return;
    }
    if (AllUnitSteps(ctx.usp, ctx.sl.b_lo, ctx.sl.b_hi, ctx.sl.b_lo)) {
        ls39b_cold::vred_planes_core<0>(
            x, ctx.ust, y, ctx.a.D1, ctx.a.D2, ctx.a.D3,
            ctx.a.S1, ctx.a.S2, ctx.a.S3, ctx.a.is_f16, ctx.sl.p0, ctx.sl.p1, ctx.sl.b_lo);
        return;
    }
    ls39b_cold::crop_fallback_planes<0>(
        x, st, sp, y, ctx.a.D1, ctx.a.D2, ctx.a.D3,
        ctx.a.S1, ctx.a.S2, ctx.a.S3, ctx.a.is_f16, ctx.sl.p0, ctx.sl.pn);
#else
    (void)x; (void)st; (void)sp; (void)y; (void)pBD1; (void)pD23S1; (void)pS23_f16;
#endif
}

__aicore__ inline uint32_t ComputeWideStripHeight(uint32_t S2, uint32_t row_pair_b)
{
    uint32_t rh = SafeDivU32(kUbLim, 4U * row_pair_b);
    if (rh > S2) {
        rh = S2;
    }
    if (rh > 255U) {
        rh = 255U;
    }
    if (rh >= 2U && S2 > rh) {
        uint32_t ns = SafeDivU32(S2 + rh - 1U, rh);
        rh = SafeDivU32(S2 + ns - 1U, ns);
    }
    return rh;
}

__aicore__ inline void LoadWideStrip(__gm__ const uint8_t* xb8, __ubuf__ uint32_t* nu,
                                     uint32_t pl_p, uint32_t nj0, uint32_t ncnt,
                                     int64_t d3_b, int64_t d23_b, uint32_t s3_b,
                                     bool s2_al32, bool s2_al4)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t nspan_b = (ncnt - 1U) * static_cast<uint32_t>(d3_b) + s3_b;
    __gm__ uint8_t* nsp = const_cast<__gm__ uint8_t*>(xb8) +
                          static_cast<int64_t>(pl_p) * d23_b + static_cast<int64_t>(nj0) * d3_b;
    if (s2_al32) {
        copy_gm_to_ubuf(nu, reinterpret_cast<__gm__ uint32_t*>(nsp),
                        0, 1, static_cast<uint16_t>(nspan_b >> 5), 0, 0);
    } else if (s2_al4) {
        copy_gm_to_ubuf_align_b32(nu, reinterpret_cast<__gm__ uint32_t*>(nsp), 0, 1, nspan_b, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t*>(nu),
                                  reinterpret_cast<__gm__ uint16_t*>(nsp), 0, 1, nspan_b, 0, 0, 0, 0);
    }
#else
    (void)xb8; (void)nu; (void)pl_p; (void)nj0; (void)ncnt;
    (void)d3_b; (void)d23_b; (void)s3_b; (void)s2_al32; (void)s2_al4;
#endif
}

__aicore__ inline void WideVcopyChunk(__ubuf__ uint32_t* uo, __ubuf__ uint32_t* ui,
                                      uint32_t cnt, uint16_t s3_blk, uint16_t d3_blk)
{
#if BS_HAS_AIV_INTRINSICS
    #pragma unroll(1)
    for (uint32_t boff = 0U; boff < static_cast<uint32_t>(s3_blk); boff += 8U) {
        uint32_t rem = static_cast<uint32_t>(s3_blk) - boff;
        uint32_t cur = (rem > 8U) ? 8U : rem;
        SetS3BlockMask(static_cast<uint16_t>(cur));
        vcopy(uo + boff * 8U, ui + boff * 8U, static_cast<uint8_t>(cnt), 1, 1, s3_blk, d3_blk);
    }
#else
    (void)uo; (void)ui; (void)cnt; (void)s3_blk; (void)d3_blk;
#endif
}

struct WideSegLayout
{
    uint16_t s3_blk, d3_blk;
    uint32_t in_slot, out_slot, o_base, rh, strips_per_pl;
    int64_t d3_b, d23_b, s3_u32, s23_u32;
    bool s2_al32, s2_al4;
};

__aicore__ inline void PrefetchWideStripSlot(__gm__ const uint8_t* xb8, const Packed3DArgs& a,
                                             const WideSegLayout& ly, uint32_t p_k,
                                             uint32_t& pl_p, uint32_t& si_p)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t nsl = p_k & 3U;
    if (p_k >= 4U) {
        wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(nsl));
    }
    uint32_t nj0 = si_p * ly.rh;
    uint32_t rem_r = static_cast<uint32_t>(a.S2) - nj0;
    LoadWideStrip(xb8, ub_ptr_off<uint32_t>(nsl * ly.in_slot), pl_p, nj0,
                  (rem_r > ly.rh) ? ly.rh : rem_r, ly.d3_b, ly.d23_b,
                  static_cast<uint32_t>(a.S3 * a.eb), ly.s2_al32, ly.s2_al4);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(nsl));
    if (++si_p == ly.strips_per_pl) {
        si_p = 0U;
        ++pl_p;
    }
#else
    (void)xb8; (void)a; (void)ly; (void)p_k; (void)pl_p; (void)si_p;
#endif
}

__aicore__ inline void ConsumeWideStripSlot(__gm__ uint32_t* yb, const Packed3DArgs& a,
                                            const WideSegLayout& ly, uint32_t k, uint32_t seg,
                                            uint32_t& pl_c, uint32_t& si_c)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t sl = k & 3U;
    event_t ev = static_cast<event_t>(sl);
    uint32_t j0 = si_c * ly.rh;
    uint32_t cnt = (static_cast<uint32_t>(a.S2) - j0 > ly.rh) ? ly.rh : (static_cast<uint32_t>(a.S2) - j0);
    wait_flag(PIPE_MTE2, PIPE_V, ev);
    if (k >= 4U) {
        wait_flag(PIPE_MTE3, PIPE_V, ev);
    }
    __ubuf__ uint32_t* uo = ub_ptr_off<uint32_t>(ly.o_base + sl * ly.out_slot);
    WideVcopyChunk(uo, ub_ptr_off<uint32_t>(sl * ly.in_slot), cnt, ly.s3_blk, ly.d3_blk);
    if (k + 4U < seg) {
        set_flag(PIPE_V, PIPE_MTE2, ev);
    }
    set_flag(PIPE_V, PIPE_MTE3, ev);
    wait_flag(PIPE_V, PIPE_MTE3, ev);
    copy_ubuf_to_gm(yb + static_cast<int64_t>(pl_c) * ly.s23_u32 + static_cast<int64_t>(j0) * ly.s3_u32,
                    uo, 0, 1, static_cast<uint16_t>(cnt * static_cast<uint32_t>(ly.s3_blk)), 0, 0);
    if (k + 4U < seg) {
        set_flag(PIPE_MTE3, PIPE_V, ev);
    }
    if (++si_c == ly.strips_per_pl) {
        si_c = 0U;
        ++pl_c;
    }
#else
    (void)yb; (void)a; (void)ly; (void)k; (void)seg; (void)pl_c; (void)si_c;
#endif
}

__aicore__ inline void RunWideVcopyLoop(__gm__ const uint8_t* xb8, __gm__ uint32_t* yb,
                                        const Packed3DArgs& a, const WideSegLayout& ly,
                                        uint32_t loc, uint32_t seg)
{
    uint32_t pl_p = SafeDivU32(loc, ly.strips_per_pl);
    uint32_t si_p = loc - pl_p * ly.strips_per_pl;
    uint32_t pl_c = pl_p;
    uint32_t si_c = si_p;
    uint32_t p_k = 0U;
    #pragma unroll(1)
    for (uint32_t k = 0U; k < seg; ++k) {
        #pragma unroll(1)
        while (p_k < seg && p_k <= k + 2U) {
            PrefetchWideStripSlot(xb8, a, ly, p_k, pl_p, si_p);
            ++p_k;
        }
        ConsumeWideStripSlot(yb, a, ly, k, seg, pl_c, si_c);
    }
}

__aicore__ inline void RunWideVcopySeg(
    __gm__ const uint32_t* x, __ubuf__ const int32_t* ust, __gm__ uint32_t* y,
    const Packed3DArgs& a, uint32_t b, int32_t mo, uint32_t loc, uint32_t seg,
    uint32_t rh, uint32_t strips_per_pl)
{
    int64_t s0 = ls_norm_nonneg64(ust[mo], a.D1);
    int64_t s1 = ls_norm_nonneg64(ust[mo + 1], a.D2);
    int64_t s2 = ls_norm_nonneg64(ust[mo + 2], a.D3);
    int64_t s2_b = s2 * a.eb;
    WideSegLayout ly{};
    ly.s3_blk = static_cast<uint16_t>((a.S3 * a.eb) >> 5);
    ly.d3_blk = static_cast<uint16_t>((a.D3 * a.eb) >> 5);
    ly.in_slot = rh * static_cast<uint32_t>(a.D3 * a.eb);
    ly.out_slot = rh * static_cast<uint32_t>(a.S3 * a.eb);
    ly.o_base = 4U * ly.in_slot;
    ly.rh = rh;
    ly.strips_per_pl = strips_per_pl;
    ly.d3_b = a.D3 * a.eb;
    ly.d23_b = a.D2 * ly.d3_b;
    ly.s3_u32 = (a.S3 * a.eb) >> 2;
    ly.s23_u32 = a.S2 * ly.s3_u32;
    ly.s2_al32 = ((s2_b & 31LL) == 0LL);
    ly.s2_al4 = ((s2_b & 3LL) == 0LL);
    __gm__ const uint8_t* xb8 = reinterpret_cast<__gm__ const uint8_t*>(x) +
        ((static_cast<int64_t>(b) * a.D1 + s0) * a.D2 * a.D3 + s1 * a.D3 + s2) * a.eb;
    __gm__ uint32_t* yb = y + static_cast<int64_t>(b) * (static_cast<int64_t>(a.S1) * ly.s23_u32);
    RunWideVcopyLoop(xb8, yb, a, ly, loc, seg);
}

__aicore__ inline void RunWideFallbackSeg(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, const Packed3DArgs& a, uint32_t b, uint32_t loc, uint32_t seg,
    uint32_t rh, uint32_t strips_per_pl, uint32_t s_per_b)
{
    int64_t r_beg = static_cast<int64_t>(b) * a.S1 * a.S2;
    uint32_t pl0 = SafeDivU32(loc, strips_per_pl);
    uint32_t si0 = loc - pl0 * strips_per_pl;
    int64_t rb = r_beg + static_cast<int64_t>(pl0) * a.S2 + static_cast<int64_t>(si0) * rh;
    uint32_t loc_end = loc + seg;
    int64_t re = (loc_end >= s_per_b)
        ? (r_beg + static_cast<int64_t>(a.S1) * a.S2)
        : (r_beg + static_cast<int64_t>(SafeDivU32(loc_end, strips_per_pl)) * a.S2 +
           static_cast<int64_t>(SafeModU32(loc_end, strips_per_pl)) * rh);
    ls39b_cold::universal_rows_any<0>(
        x, st, sp, y, a.D1, a.D2, a.D3, a.S1, a.S2, a.S3, a.is_f16 ? 2 : 0, 0U, rb, re - rb);
}

__aicore__ inline void RunWideBatches(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, __ubuf__ const int32_t* ust, __ubuf__ const int32_t* usp,
    const Packed3DArgs& a, uint32_t t0, uint32_t end_t, uint32_t b_lo,
    uint32_t rh, uint32_t strips_per_pl, uint32_t s_per_b)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t cur_t = t0;
    while (cur_t < end_t) {
        uint32_t b = SafeDivU32(cur_t, s_per_b);
        uint32_t loc = cur_t - b * s_per_b;
        uint32_t seg = (s_per_b - loc > end_t - cur_t) ? (end_t - cur_t) : (s_per_b - loc);
        int32_t mo = static_cast<int32_t>((b - b_lo) * 3U);
        bool unitOk = (usp[mo] == 1) && (usp[mo + 1] == 1) && (usp[mo + 2] == 1) && (rh >= 1U);
        if (unitOk) {
            RunWideVcopySeg(x, ust, y, a, b, mo, loc, seg, rh, strips_per_pl);
        } else {
            RunWideFallbackSeg(x, st, sp, y, a, b, loc, seg, rh, strips_per_pl, s_per_b);
        }
        if (cur_t + seg < end_t) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
        cur_t += seg;
    }
#else
    (void)x; (void)st; (void)sp; (void)y; (void)ust; (void)usp;
    (void)a; (void)t0; (void)end_t; (void)b_lo; (void)rh; (void)strips_per_pl; (void)s_per_b;
#endif
}

__aicore__ inline void k_ls39b_3d_vcopy_wide(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, uint64_t pBD1, uint64_t pD23S1, uint64_t pS23_f16)
{
#if BS_HAS_AIV_INTRINSICS
    Packed3DArgs a = DecodePacked3DArgs(pBD1, pD23S1, pS23_f16);
    uint32_t bid = static_cast<uint32_t>(AscendC::GetBlockIdx());
    uint32_t nb = static_cast<uint32_t>(AscendC::GetBlockNum());
    uint32_t rh = ComputeWideStripHeight(static_cast<uint32_t>(a.S2), static_cast<uint32_t>((a.D3 + a.S3) * a.eb));
    uint32_t strips_per_pl = SafeDivU32(static_cast<uint32_t>(a.S2) + rh - 1U, rh);
    uint32_t tot_strips = a.B * a.S1 * strips_per_pl;
    uint32_t q = SafeDivU32(tot_strips, nb);
    uint32_t r = SafeModU32(tot_strips, nb);
    uint32_t t0 = bid * q + ((bid < r) ? bid : r);
    uint32_t tn = q + ((bid < r) ? 1U : 0U);
    if (tn == 0U) {
        return;
    }
    uint32_t s_per_b = a.S1 * strips_per_pl;
    uint32_t end_t = t0 + tn;
    uint32_t b_lo = SafeDivU32(t0, s_per_b);
    uint32_t n_bat = SafeDivU32(end_t - 1U, s_per_b) - b_lo + 1U;
    if (n_bat > 40U) {
        int64_t tot_r = static_cast<int64_t>(a.B) * a.S1 * a.S2;
        int64_t rq = SafeDivI64(tot_r, nb);
        int64_t rr = SafeModI64(tot_r, nb);
        int64_t r0 = static_cast<int64_t>(bid) * rq + ((bid < rr) ? bid : rr);
        int64_t rn = rq + ((bid < rr) ? 1 : 0);
        ls39b_cold::universal_rows_any<0>(
            x, st, sp, y, a.D1, a.D2, a.D3, a.S1, a.S2, a.S3, a.is_f16 ? 2 : 0, 0U, r0, rn);
        return;
    }
    __ubuf__ int32_t* ust = ub_ptr_off<int32_t>(kUbStBuf);
    __ubuf__ int32_t* usp = ub_ptr_off<int32_t>(kUbSpBuf);
    copy_gm_to_ubuf_align_b32(ust, const_cast<__gm__ int32_t*>(st) + static_cast<int64_t>(b_lo) * 3,
                              0, 1, n_bat * 12U, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(usp, const_cast<__gm__ int32_t*>(sp) + static_cast<int64_t>(b_lo) * 3,
                              0, 1, n_bat * 12U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    RunWideBatches(x, st, sp, y, ust, usp, a, t0, end_t, b_lo, rh, strips_per_pl, s_per_b);
#else
    (void)x; (void)st; (void)sp; (void)y; (void)pBD1; (void)pD23S1; (void)pS23_f16;
#endif
}

__aicore__ inline bool TryGeneralPadEmptyFill(
    __gm__ const int32_t* st, __gm__ const int32_t* sp, __gm__ uint32_t* y,
    int64_t D1, int64_t D2, int64_t D3, int64_t S1, int64_t S2, int64_t S3,
    int32_t is_f16, uint32_t pad_u32, uint32_t bid, uint32_t nb)
{
    AxisBounds a0 = ls39b_cold::resolve_axis<0>(st[0], sp[0], D1, S1, 1);
    AxisBounds a1 = ls39b_cold::resolve_axis<0>(st[1], sp[1], D2, S2, 1);
    AxisBounds a2 = ls39b_cold::resolve_axis<0>(st[2], sp[2], D3, S3, 1);
    if (a0.vcnt != 0 && a1.vcnt != 0 && a2.vcnt != 0) {
        return false;
    }
    int64_t tot_u32 = (is_f16 != 0) ? ((S1 * S2 * S3) >> 1) : (S1 * S2 * S3);
    int64_t tot_blk = tot_u32 >> 3;
    int64_t q = SafeDivI64(tot_blk, nb);
    int64_t r = SafeModI64(tot_blk, nb);
    int64_t s_blk = static_cast<int64_t>(bid) * q + ((bid < r) ? bid : r);
    int64_t n_u32 = (q + ((bid < r) ? 1 : 0)) * 8 + ((bid == nb - 1U) ? (tot_u32 & 7LL) : 0LL);
    if (n_u32 > 0) {
        ls39b_cold::fill_u32_range<0>(y + s_blk * 8, pad_u32, static_cast<uint32_t>(n_u32));
    }
    return true;
}

__aicore__ inline void k_ls39b_general_any(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, uint64_t pBD1, uint64_t pD23S1, uint64_t pS23_pad)
{
#if BS_HAS_AIV_INTRINSICS
    int64_t B = static_cast<int64_t>(pBD1 & 0xFFFFULL);
    int64_t D1 = static_cast<int64_t>((pBD1 >> 16) & 0xFFFFFFULL);
    int32_t flags = static_cast<int32_t>((pBD1 >> 40) & 3ULL);
    int32_t pad_mode = flags & 1;
    int32_t is_f16 = (flags >> 1) & 1;
    int64_t D2 = static_cast<int64_t>(pD23S1 & 0xFFFFULL);
    int64_t D3 = static_cast<int64_t>((pD23S1 >> 16) & 0xFFFFULL);
    int64_t S1 = static_cast<int64_t>((pD23S1 >> 32) & 0xFFFFFFULL);
    int64_t S2 = static_cast<int64_t>(pS23_pad & 0xFFFFULL);
    int64_t S3 = static_cast<int64_t>((pS23_pad >> 16) & 0xFFFFULL);
    uint32_t pad_u32 = static_cast<uint32_t>(pS23_pad >> 32);
    uint32_t bid = static_cast<uint32_t>(AscendC::GetBlockIdx());
    uint32_t nb = static_cast<uint32_t>(AscendC::GetBlockNum());
    bool evenOut = (is_f16 == 0) || (((S1 * S2 * S3) & 1LL) == 0LL);
    if (pad_mode != 0 && B == 1 && evenOut &&
        TryGeneralPadEmptyFill(st, sp, y, D1, D2, D3, S1, S2, S3, is_f16, pad_u32, bid, nb)) {
        return;
    }
    int64_t tot_r = B * S1 * S2;
    int64_t rq = SafeDivI64(tot_r, nb);
    int64_t rr = SafeModI64(tot_r, nb);
    int64_t r0 = static_cast<int64_t>(bid) * rq + ((bid < rr) ? bid : rr);
    int64_t rn = rq + ((bid < rr) ? 1 : 0);
    ls39b_cold::universal_rows_any<0>(x, st, sp, y, D1, D2, D3, S1, S2, S3, flags, pad_u32, r0, rn);
#else
    (void)x; (void)st; (void)sp; (void)y; (void)pBD1; (void)pD23S1; (void)pS23_pad;
#endif
}

__aicore__ inline void k_ls39b_huge_any(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, int64_t B, int64_t D1, int64_t D2, int64_t D3,
    int64_t S1, int64_t S2, int64_t S3, int32_t flags, uint32_t pad_u32)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t bid = static_cast<uint32_t>(AscendC::GetBlockIdx());
    uint32_t nb = static_cast<uint32_t>(AscendC::GetBlockNum());
    int64_t tot_r = B * S1 * S2;
    int64_t rq = SafeDivI64(tot_r, nb);
    int64_t rr = SafeModI64(tot_r, nb);
    int64_t r0 = static_cast<int64_t>(bid) * rq + ((bid < rr) ? bid : rr);
    int64_t rn = rq + ((bid < rr) ? 1 : 0);
    ls39b_cold::universal_rows_any<0>(x, st, sp, y, D1, D2, D3, S1, S2, S3, flags, pad_u32, r0, rn);
#else
    (void)x; (void)st; (void)sp; (void)y; (void)B; (void)D1; (void)D2; (void)D3;
    (void)S1; (void)S2; (void)S3; (void)flags; (void)pad_u32;
#endif
}

}  // namespace body_slice_detail

#endif  // BODY_SLICE_AIV_EXT_H_
