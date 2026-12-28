/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BODY_SLICE_AIV_MPLA_H_
#define BODY_SLICE_AIV_MPLA_H_

#include "body_slice_aiv_strip.h"

namespace body_slice_detail
{
__aicore__ inline void LoadMpLaD364Plane(__gm__ const uint32_t* xa, __gm__ const uint32_t* xb,
                                         uint32_t idx, uint32_t i_lo, uint32_t n_a, int64_t d23_u32,
                                         uint32_t in_pl_b, uint16_t pl_in_blk, event_t ev)
{
#if BS_HAS_AIV_INTRINSICS
    __gm__ const uint32_t* sp_ptr = (idx < n_a)
        ? (xa + static_cast<int64_t>(i_lo + idx) * d23_u32)
        : (xb + static_cast<int64_t>(idx - n_a) * d23_u32);
    copy_gm_to_ubuf(ub_ptr_off<uint32_t>(idx * in_pl_b),
                    const_cast<__gm__ uint32_t*>(sp_ptr), 0, 1, pl_in_blk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, ev);
#else
    (void)xa; (void)xb; (void)idx; (void)i_lo; (void)n_a; (void)d23_u32;
    (void)in_pl_b; (void)pl_in_blk; (void)ev;
#endif
}

__aicore__ inline void RunMpLaD364VredLoop(__gm__ const uint32_t* xa, __gm__ const uint32_t* xb,
                                           __ubuf__ uint32_t* fm0, __ubuf__ uint32_t* fm1,
                                           __gm__ uint32_t* y, const Packed3DArgs& a,
                                           const BlockPlaneSlice& sl, uint32_t i_lo, uint32_t n_a)
{
#if BS_HAS_AIV_INTRINSICS
    int64_t d23_u32 = a.D2 * ((a.D3 * a.eb) >> 2);
    int64_t s23_u32 = (a.S2 * a.S3 * a.eb) >> 2;
    uint16_t pl_in_blk = static_cast<uint16_t>((a.S2 * a.D3 * a.eb) >> 5);
    uint16_t pl_out_blk = static_cast<uint16_t>((a.S2 * a.S3 * a.eb) >> 5);
    uint32_t in_pl_b = static_cast<uint32_t>(a.S2 * a.D3 * a.eb);
    uint32_t out_pl_b = static_cast<uint32_t>(a.S2 * a.S3 * a.eb);
    uint32_t fo_base = sl.pn * in_pl_b;

    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(a.S2 * 64));
    #pragma unroll(1)
    for (uint32_t w = 0U; w < sl.pn; ++w) {
        event_t ev = static_cast<event_t>(w & 3U);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        vreducev2(ub_ptr_off<uint32_t>(fo_base + w * out_pl_b),
                  ub_ptr_off<uint32_t>(w * in_pl_b), (w < n_a) ? fm0 : fm1, 1, 1, 0, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        uint32_t nr = w + 2U;
        if (nr < sl.pn) {
            LoadMpLaD364Plane(xa, xb, nr, i_lo, n_a, d23_u32, in_pl_b, pl_in_blk, static_cast<event_t>(nr & 3U));
        }
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm(y + static_cast<int64_t>(sl.p0 + w) * s23_u32,
                        ub_ptr_off<uint32_t>(fo_base + w * out_pl_b), 0, 1, pl_out_blk, 0, 0);
    }
    set_mask_norm();
#else
    (void)xa; (void)xb; (void)fm0; (void)fm1; (void)y; (void)a; (void)sl; (void)i_lo; (void)n_a;
#endif
}

__aicore__ inline void RunMpLaD364Vred(__gm__ const uint32_t* x, __ubuf__ const int32_t* ust,
                                       __gm__ uint32_t* y, const Packed3DArgs& a, const BlockPlaneSlice& sl)
{
#if BS_HAS_AIV_INTRINSICS
    int64_t d3_u32 = (a.D3 * a.eb) >> 2;
    int64_t d23_u32 = a.D2 * d3_u32;
    uint16_t pl_in_blk = static_cast<uint16_t>((a.S2 * a.D3 * a.eb) >> 5);
    uint32_t in_pl_b = static_cast<uint32_t>(a.S2 * a.D3 * a.eb);
    uint32_t out_pl_b = static_cast<uint32_t>(a.S2 * a.S3 * a.eb);
    uint32_t fo_base = sl.pn * in_pl_b;
    __ubuf__ uint32_t* fm0 = ub_ptr_off<uint32_t>(fo_base + sl.pn * out_pl_b);
    __ubuf__ uint32_t* fm1 = ub_ptr_off<uint32_t>(fo_base + sl.pn * out_pl_b + 512U);
    uint32_t i_lo = sl.p0 - sl.b_lo * a.S1;
    uint32_t n_a = (a.S1 - i_lo > sl.pn) ? sl.pn : (a.S1 - i_lo);
    int32_t s0_a = ust[sl.b_lo * 3U];
    int32_t s1_a = ust[sl.b_lo * 3U + 1U];
    int32_t s2_a = ust[sl.b_lo * 3U + 2U];
    int32_t s0_b = (sl.b_hi != sl.b_lo) ? ust[sl.b_hi * 3U] : s0_a;
    int32_t s1_b = (sl.b_hi != sl.b_lo) ? ust[sl.b_hi * 3U + 1U] : s1_a;
    int32_t s2_b = (sl.b_hi != sl.b_lo) ? ust[sl.b_hi * 3U + 2U] : s2_a;
    __gm__ const uint32_t* xa = x + (static_cast<int64_t>(sl.b_lo) * a.D1 + s0_a) * d23_u32 +
                                static_cast<int64_t>(s1_a) * d3_u32;
    __gm__ const uint32_t* xb = x + (static_cast<int64_t>(sl.b_hi) * a.D1 + s0_b) * d23_u32 +
                                static_cast<int64_t>(s1_b) * d3_u32;
    uint32_t pf = (sl.pn < 2U) ? sl.pn : 2U;
    #pragma unroll(1)
    for (uint32_t rd = 0U; rd < pf; ++rd) {
        LoadMpLaD364Plane(xa, xb, rd, i_lo, n_a, d23_u32, in_pl_b, pl_in_blk, static_cast<event_t>(rd));
    }
    uint64_t s3_m = (a.S3 == 64) ? ~0ULL : ((1ULL << static_cast<uint32_t>(a.S3)) - 1ULL);
    uint8_t rp = static_cast<uint8_t>((static_cast<uint32_t>(a.S2) * 2U + 63U) >> 6);
    DupMask64(fm0, s3_m << static_cast<uint32_t>(s2_a), rp);
    if (sl.b_hi != sl.b_lo) {
        DupMask64(fm1, s3_m << static_cast<uint32_t>(s2_b), rp);
    }
    pipe_barrier(PIPE_V);
    RunMpLaD364VredLoop(xa, xb, fm0, fm1, y, a, sl, i_lo, n_a);
#else
    (void)x; (void)ust; (void)y; (void)a; (void)sl;
#endif
}

struct MpLaRdCursor
{
    uint32_t b, i;
    int64_t s0, s1;
};

__aicore__ inline void LoadMpLaAlignedPlane(__gm__ const uint32_t* x, __ubuf__ const int32_t* ust,
                                            const Packed3DArgs& a, uint32_t slot, uint32_t pn,
                                            int64_t d3_u32, int64_t d23_u32, uint32_t in_pl_b,
                                            uint16_t pl_in_blk, event_t ev, MpLaRdCursor& rd)
{
#if BS_HAS_AIV_INTRINSICS
    int64_t xoff = (static_cast<int64_t>(rd.b) * a.D1 + rd.s0 + rd.i) * d23_u32 + rd.s1 * d3_u32;
    copy_gm_to_ubuf(ub_ptr_off<uint32_t>(slot * in_pl_b),
                    const_cast<__gm__ uint32_t*>(x) + xoff, 0, 1, pl_in_blk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, ev);
    if (++rd.i == a.S1 && slot + 1U < pn) {
        rd.i = 0U;
        ++rd.b;
        rd.s0 = ust[rd.b * 3U];
        rd.s1 = ust[rd.b * 3U + 1U];
    }
#else
    (void)x; (void)ust; (void)a; (void)slot; (void)pn;
    (void)d3_u32; (void)d23_u32; (void)in_pl_b; (void)pl_in_blk; (void)ev; (void)rd;
#endif
}

__aicore__ inline void RunMpLaAlignedVcopy(__gm__ const uint32_t* x, __ubuf__ const int32_t* ust,
                                           __gm__ uint32_t* y, const Packed3DArgs& a, const BlockPlaneSlice& sl)
{
#if BS_HAS_AIV_INTRINSICS
    int64_t d3_u32 = (a.D3 * a.eb) >> 2;
    int64_t d23_u32 = a.D2 * d3_u32;
    uint16_t d3_blk = static_cast<uint16_t>((a.D3 * a.eb) >> 5);
    uint16_t s3_blk = static_cast<uint16_t>((a.S3 * a.eb) >> 5);
    uint32_t in_pl_b = static_cast<uint32_t>(a.S2 * a.D3 * a.eb);
    uint32_t out_pl_b = static_cast<uint32_t>(a.S2 * a.S3 * a.eb);
    SetS3BlockMask(s3_blk);
    uint32_t out_ub_base = sl.pn * in_pl_b;
    MpLaRdCursor rd{sl.b_lo, sl.p0 - sl.b_lo * a.S1, ust[sl.b_lo * 3U], ust[sl.b_lo * 3U + 1U]};
    uint32_t wr_b = sl.b_lo;
    uint32_t wr_i = sl.p0 - sl.b_lo * a.S1;
    uint32_t wr_s2_u32 = static_cast<uint32_t>((static_cast<int64_t>(ust[wr_b * 3U + 2U]) * a.eb) >> 2);
    uint16_t pl_in_blk = static_cast<uint16_t>(in_pl_b >> 5);
    for (uint32_t p = 0U; p < ((sl.pn < 4U) ? sl.pn : 4U); ++p) {
        LoadMpLaAlignedPlane(x, ust, a, p, sl.pn, d3_u32, d23_u32, in_pl_b, pl_in_blk, static_cast<event_t>(p), rd);
    }
    #pragma unroll(1)
    for (uint32_t p = 0U; p < sl.pn; ++p) {
        event_t ev = static_cast<event_t>(p & 3U);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        vcopy(ub_ptr_off<uint32_t>(out_ub_base + p * out_pl_b),
              ub_ptr_off<uint32_t>(p * in_pl_b) + wr_s2_u32, static_cast<uint8_t>(a.S2), 1, 1, s3_blk, d3_blk);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        if (p + 4U < sl.pn) {
            LoadMpLaAlignedPlane(x, ust, a, p + 4U, sl.pn, d3_u32, d23_u32, in_pl_b, pl_in_blk, ev, rd);
        }
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm(y + static_cast<int64_t>(sl.p0 + p) * (out_pl_b >> 2),
                        ub_ptr_off<uint32_t>(out_ub_base + p * out_pl_b),
                        0, 1, static_cast<uint16_t>(out_pl_b >> 5), 0, 0);
        if (++wr_i == a.S1 && p + 1U < sl.pn) {
            wr_i = 0U;
            ++wr_b;
            wr_s2_u32 = static_cast<uint32_t>((static_cast<int64_t>(ust[wr_b * 3U + 2U]) * a.eb) >> 2);
        }
    }
#else
    (void)x; (void)ust; (void)y; (void)a; (void)sl;
#endif
}

__aicore__ inline uint32_t PickMpLaHotMode(const Packed3DArgs& a, const BlockPlaneSlice& sl,
                                           bool ptr_al32, bool all_s2_al32, bool bounds_ok)
{
    if (!bounds_ok || static_cast<uint32_t>(a.S2) > 255U) {
        return 0U;
    }
    uint32_t in_pl_b = static_cast<uint32_t>(a.S2 * a.D3 * a.eb);
    uint32_t out_pl_b = static_cast<uint32_t>(a.S2 * a.S3 * a.eb);
    uint32_t pair_b = in_pl_b + out_pl_b;
    bool d364Base = !all_s2_al32 && ptr_al32 && (a.D3 == 64) && (a.is_f16 == 0);
    bool d364Fit = ((out_pl_b & 31U) == 0U) && (sl.pn <= a.S1) && (sl.pn * pair_b + 1024U <= kUbLim);
    if (d364Base && d364Fit) {
        return 1U;
    }
    if (all_s2_al32 && (sl.pn * pair_b <= kUbLim)) {
        return 2U;
    }
    return 0U;
}

__aicore__ inline void RunMpLaDispatch(__gm__ const uint32_t* x, __gm__ const int32_t* st,
                                       __gm__ const int32_t* sp, __gm__ uint32_t* y,
                                       __ubuf__ int32_t* ust, __ubuf__ const int32_t* usp,
                                       const Packed3DArgs& a, const BlockPlaneSlice& sl)
{
#if BS_HAS_AIV_INTRINSICS
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
    bool ptr_al32 = (((reinterpret_cast<uint64_t>(x) | reinterpret_cast<uint64_t>(y)) & 31ULL) == 0ULL);
    bool all_s2_al32 = false;
    bool bounds_ok = ValidateAndNormOrigins(ust, a, sl.b_lo, sl.b_hi, ptr_al32, all_s2_al32);
    uint32_t hotMode = PickMpLaHotMode(a, sl, ptr_al32, all_s2_al32, bounds_ok);
    if (__builtin_expect(hotMode != 0U, 1)) {
        if (hotMode == 1U) {
            RunMpLaD364Vred(x, ust, y, a, sl);
        } else {
            RunMpLaAlignedVcopy(x, ust, y, a, sl);
        }
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
        if (__builtin_expect(AllUnitSteps(usp, sl.b_lo, sl.b_hi, 0U), 1)) {
            return;
        }
        pipe_barrier(PIPE_ALL);
        ls39b_cold::ls_mp_fallback<0>(x, st, sp, y, ust, a.D1, a.D2, a.D3,
                                      a.S1, a.S2, a.S3, a.is_f16, sl.p0, sl.pn, 0U);
        return;
    }
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
    uint32_t fb_f = AllUnitSteps(usp, sl.b_lo, sl.b_hi, 0U) ? (all_s2_al32 ? 3U : 1U) : 0U;
    ls39b_cold::ls_mp_fallback<0>(x, st, sp, y, ust, a.D1, a.D2, a.D3,
                                  a.S1, a.S2, a.S3, a.is_f16, sl.p0, sl.pn, fb_f);
#else
    (void)x; (void)st; (void)sp; (void)y; (void)ust; (void)usp; (void)a; (void)sl;
#endif
}

__aicore__ inline void k_ls39b_3d_mp_la_vcopy(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, uint64_t pBD1, uint64_t pD23S1, uint64_t pS23_f16)
{
#if BS_HAS_AIV_INTRINSICS
    Packed3DArgs a = DecodePacked3DArgs(pBD1, pD23S1, pS23_f16);
    __ubuf__ int32_t* ust = ub_ptr_off<int32_t>(kUbStBuf);
    __ubuf__ int32_t* usp = ub_ptr_off<int32_t>(kUbSpBuf);
    BlockPlaneSlice sl = ComputeBlockPlaneSlice(a.B, a.S1);
    if (__builtin_expect(a.B > 40U, 0)) {
        if (sl.pn > 0U) {
            ls39b_cold::ls_mp_fallback<0>(x, st, sp, y, ust, a.D1, a.D2, a.D3,
                                          a.S1, a.S2, a.S3, a.is_f16, sl.p0, sl.pn, 0U);
        }
        return;
    }
    uint16_t m_nb = static_cast<uint16_t>((a.B * 12U + 31U) >> 5);
    copy_gm_to_ubuf(ust, const_cast<__gm__ int32_t*>(st), 0, 1, m_nb, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
    copy_gm_to_ubuf(usp, const_cast<__gm__ int32_t*>(sp), 0, 1, m_nb, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
    if (sl.pn == 0U) {
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
        return;
    }
    RunMpLaDispatch(x, st, sp, y, ust, usp, a, sl);
#else
    (void)x; (void)st; (void)sp; (void)y; (void)pBD1; (void)pD23S1; (void)pS23_f16;
#endif
}

}  // namespace body_slice_detail

#endif  // BODY_SLICE_AIV_MPLA_H_
