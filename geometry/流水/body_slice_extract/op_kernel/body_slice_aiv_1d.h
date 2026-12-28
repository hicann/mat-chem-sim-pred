/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BODY_SLICE_AIV_1D_H_
#define BODY_SLICE_AIV_1D_H_

#include "body_slice_common.h"

namespace body_slice_detail
{
__aicore__ inline void k_ls39b_full1d_pf(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, uint64_t pQ16, uint64_t pD12, uint64_t pD3_tot)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t bid = static_cast<uint32_t>(AscendC::GetBlockIdx());
    uint32_t q16 = static_cast<uint32_t>(pQ16 & 0xFFFFFFFFULL);
    uint32_t r16 = static_cast<uint32_t>(pQ16 >> 32);
    uint32_t tot_blk = static_cast<uint32_t>(pD3_tot >> 32);
    uint32_t g0 = (bid * q16 + ((bid < r16) ? bid : r16)) << 4;
    uint32_t gn = (q16 + ((bid < r16) ? 1U : 0U)) << 4;
    if (g0 >= tot_blk) {
        return;
    }
    gn = (g0 + gn > tot_blk) ? (tot_blk - g0) : gn;
    if (gn == 0U) {
        return;
    }

    __ubuf__ int32_t* ust = ub_ptr_off<int32_t>(kUbStBuf);
    __ubuf__ int32_t* usp = ub_ptr_off<int32_t>(kUbSpBuf);
    __gm__ const uint32_t* xp = x + static_cast<int64_t>(g0) * 8;
    __gm__ uint32_t* yp = y + static_cast<int64_t>(g0) * 8;
    uint32_t w0 = (gn < 256U) ? gn : 256U;
    copy_gm_to_ubuf(ub_ptr_off<uint32_t>(0U), const_cast<__gm__ uint32_t*>(xp),
                    0, 1, static_cast<uint16_t>(w0), 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_gm_to_ubuf(ust, const_cast<__gm__ int32_t*>(st), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(usp, const_cast<__gm__ int32_t*>(sp), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);

    StreamPre2Steady(xp, yp, gn, w0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
    if (__builtin_expect((ust[0] | ust[1] | ust[2] | (usp[0] ^ 1) | (usp[1] ^ 1) | (usp[2] ^ 1)) == 0, 1)) {
        return;
    }
    pipe_barrier(PIPE_ALL);
    int64_t D1 = static_cast<int64_t>(pD12 & 0xFFFFFFFFULL);
    ls39b_cold::crop_fallback_blk_range<0>(
        x, st, sp, y, D1, static_cast<int64_t>(pD12 >> 32), static_cast<int64_t>(pD3_tot & 0x7FFFFFFFULL),
        D1, static_cast<int32_t>((pD3_tot >> 31) & 1ULL), g0, gn);
#else
    (void)x; (void)st; (void)sp; (void)y; (void)pQ16; (void)pD12; (void)pD3_tot;
#endif
}

struct Plane1DArgs
{
    uint32_t B, q16, r16, d23_blk, cpb, bat_blk, tot_blk;
    int64_t D1, D2, D3, S1;
    int32_t is_f16;
};

__aicore__ inline Plane1DArgs DecodePlane1DArgs(uint64_t pBD1, uint64_t pD23S1,
                                                uint64_t pQ16, uint64_t pBlkCpb)
{
    Plane1DArgs a{};
    a.B = static_cast<uint32_t>(pBD1 & 0xFFFFULL);
    a.D1 = static_cast<int64_t>((pBD1 >> 16) & 0xFFFFFFULL);
    a.D2 = static_cast<int64_t>(pD23S1 & 0xFFFFULL);
    a.D3 = static_cast<int64_t>((pD23S1 >> 16) & 0xFFFFULL);
    a.S1 = static_cast<int64_t>((pD23S1 >> 32) & 0xFFFFFFULL);
    a.q16 = static_cast<uint32_t>(pQ16 & 0xFFFFFFFFULL);
    a.r16 = static_cast<uint32_t>(pQ16 >> 32);
    a.d23_blk = static_cast<uint32_t>(pBlkCpb & 0x7FFFFFFFULL);
    a.is_f16 = static_cast<int32_t>((pBlkCpb >> 31) & 1ULL);
    a.cpb = static_cast<uint32_t>(pBlkCpb >> 32);
    a.bat_blk = static_cast<uint32_t>(a.S1) * a.d23_blk;
    a.tot_blk = a.B * a.bat_blk;
    return a;
}

__aicore__ inline void ComputePlane1DRange(const Plane1DArgs& a, uint32_t bid, uint32_t& g0, uint32_t& gn)
{
    g0 = 0U;
    gn = 0U;
    if (a.cpb > 0U) {
        uint32_t b = SafeDivU32(bid, a.cpb);
        uint32_t lb = bid - b * a.cpb;
        uint32_t lo = (lb * a.q16 + ((lb < a.r16) ? lb : a.r16)) << 4;
        uint32_t ln = (a.q16 + ((lb < a.r16) ? 1U : 0U)) << 4;
        if (lo < a.bat_blk) {
            if (lo + ln > a.bat_blk) {
                ln = a.bat_blk - lo;
            }
            g0 = b * a.bat_blk + lo;
            gn = ln;
        }
        return;
    }
    g0 = (bid * a.q16 + ((bid < a.r16) ? bid : a.r16)) << 4;
    gn = (a.q16 + ((bid < a.r16) ? 1U : 0U)) << 4;
    if (g0 >= a.tot_blk) {
        gn = 0U;
    } else if (g0 + gn > a.tot_blk) {
        gn = a.tot_blk - g0;
    }
}

__aicore__ inline bool TryPlane1DSingleBatchFast(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, __ubuf__ const int32_t* ust, __ubuf__ const int32_t* usp,
    const Plane1DArgs& a, int64_t d123_blk, uint32_t g0, uint32_t gn, uint32_t b_lo)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t mo = b_lo * 3U;
    int64_t s0 = static_cast<int64_t>(ust[mo]);
    int32_t ts1 = ust[mo + 1U];
    int32_t ts2 = ust[mo + 2U];
    if (s0 < 0) {
        s0 += a.D1;
    }
    if (ts1 < 0) {
        ts1 += static_cast<int32_t>(a.D2);
    }
    if (ts2 < 0) {
        ts2 += static_cast<int32_t>(a.D3);
    }
    if (__builtin_expect(!(s0 >= 0 && s0 + a.S1 <= a.D1 && (ts1 | ts2) == 0), 0)) {
        return false;
    }
    uint32_t lo = g0 - b_lo * a.bat_blk;
    int64_t xoff = (static_cast<int64_t>(b_lo) * d123_blk + s0 * static_cast<int64_t>(a.d23_blk) + lo) * 8;
    __gm__ const uint32_t* xp = x + xoff;
    __gm__ uint32_t* yp = y + static_cast<int64_t>(g0) * 8;
    uint32_t w0 = (gn < 256U) ? gn : 256U;
    copy_gm_to_ubuf(ub_ptr_off<uint32_t>(0U), const_cast<__gm__ uint32_t*>(xp),
                    0, 1, static_cast<uint16_t>(w0), 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    StreamPre2Steady(xp, yp, gn, w0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    if (__builtin_expect(((usp[mo] ^ 1) | (usp[mo + 1U] ^ 1) | (usp[mo + 2U] ^ 1)) == 0, 1)) {
        return true;
    }
    pipe_barrier(PIPE_ALL);
    ls39b_cold::crop_fallback_blk_range<0>(x, st, sp, y, a.D1, a.D2, a.D3, a.S1, a.is_f16, g0, gn);
    return true;
#else
    (void)x; (void)st; (void)sp; (void)y; (void)ust; (void)usp;
    (void)a; (void)d123_blk; (void)g0; (void)gn; (void)b_lo;
    return false;
#endif
}

__aicore__ inline bool CheckPlane1DBatchesOk(__ubuf__ const int32_t* ust, __ubuf__ const int32_t* usp,
                                             int64_t D2, int64_t D3, uint32_t b_lo, uint32_t b_hi,
                                             uint32_t st_base)
{
    #pragma unroll(1)
    for (uint32_t bb = b_lo; bb <= b_hi; ++bb) {
        int32_t mo = static_cast<int32_t>((bb - st_base) * 3U);
        int32_t ts1 = ust[mo + 1];
        int32_t ts2 = ust[mo + 2];
        if (ts1 < 0) {
            ts1 += static_cast<int32_t>(D2);
        }
        if (ts2 < 0) {
            ts2 += static_cast<int32_t>(D3);
        }
        bool unitOk = (usp[mo] == 1) && (usp[mo + 1] == 1) && (usp[mo + 2] == 1);
        if ((ts1 | ts2) != 0 || !unitOk) {
            return false;
        }
    }
    return true;
}

__aicore__ inline void RunPlane1DMultiOrFallback(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, __ubuf__ int32_t* ust, __ubuf__ int32_t* usp,
    const Plane1DArgs& a, int64_t d123_blk, uint32_t g0, uint32_t gn,
    uint32_t b_lo, uint32_t b_hi, bool pre_all)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t n_bat = b_hi - b_lo + 1U;
    uint32_t st_base = pre_all ? 0U : b_lo;
    bool ok = (n_bat <= 40U);
    if (!pre_all && __builtin_expect(ok, 1)) {
        copy_gm_to_ubuf_align_b32(ust, const_cast<__gm__ int32_t*>(st) + static_cast<int64_t>(b_lo) * 3,
                                  0, 1, n_bat * 12U, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(usp, const_cast<__gm__ int32_t*>(sp) + static_cast<int64_t>(b_lo) * 3,
                                  0, 1, n_bat * 12U, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    }
    if (__builtin_expect(ok && CheckPlane1DBatchesOk(ust, usp, a.D2, a.D3, b_lo, b_hi, st_base), 1)) {
        ls39b_cold::plane1d_ring_fallback<0>(
            x, ust, y, a.D1, a.d23_blk, a.bat_blk, d123_blk, g0, gn, b_lo, b_hi, st_base);
        return;
    }
    ls39b_cold::crop_fallback_blk_range<0>(x, st, sp, y, a.D1, a.D2, a.D3, a.S1, a.is_f16, g0, gn);
#else
    (void)x; (void)st; (void)sp; (void)y; (void)ust; (void)usp;
    (void)a; (void)d123_blk; (void)g0; (void)gn; (void)b_lo; (void)b_hi; (void)pre_all;
#endif
}

__aicore__ inline void k_ls39b_plane1d(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, uint64_t pBD1, uint64_t pD23S1, uint64_t pQ16, uint64_t pBlkCpb)
{
#if BS_HAS_AIV_INTRINSICS
    Plane1DArgs a = DecodePlane1DArgs(pBD1, pD23S1, pQ16, pBlkCpb);
    __ubuf__ int32_t* ust = ub_ptr_off<int32_t>(kUbStBuf);
    __ubuf__ int32_t* usp = ub_ptr_off<int32_t>(kUbSpBuf);
    bool pre_all = (a.B <= 40U);
    if (pre_all) {
        uint16_t m_nb = static_cast<uint16_t>((a.B * 12U + 31U) >> 5);
        copy_gm_to_ubuf(ust, const_cast<__gm__ int32_t*>(st), 0, 1, m_nb, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        copy_gm_to_ubuf(usp, const_cast<__gm__ int32_t*>(sp), 0, 1, m_nb, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    }
    uint32_t g0 = 0U;
    uint32_t gn = 0U;
    ComputePlane1DRange(a, static_cast<uint32_t>(AscendC::GetBlockIdx()), g0, gn);
    if (gn == 0U) {
        if (pre_all) {
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        }
        return;
    }
    uint32_t b_lo = SafeDivU32(g0, a.bat_blk);
    uint32_t b_hi = SafeDivU32(g0 + gn - 1U, a.bat_blk);
    int64_t d123_blk = a.D1 * static_cast<int64_t>(a.d23_blk);
    if (pre_all) {
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        if (__builtin_expect(b_lo == b_hi && gn <= 5888U, 1) &&
            TryPlane1DSingleBatchFast(x, st, sp, y, ust, usp, a, d123_blk, g0, gn, b_lo)) {
            return;
        }
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    }
    RunPlane1DMultiOrFallback(x, st, sp, y, ust, usp, a, d123_blk, g0, gn, b_lo, b_hi, pre_all);
#else
    (void)x; (void)st; (void)sp; (void)y; (void)pBD1; (void)pD23S1; (void)pQ16; (void)pBlkCpb;
#endif
}

__aicore__ inline bool CheckRow2DCropBatches(__ubuf__ const int32_t* ust, __ubuf__ const int32_t* usp,
                                             int64_t D3, uint32_t b_lo, uint32_t b_hi, uint32_t st_base)
{
    #pragma unroll(1)
    for (uint32_t bb = b_lo; bb <= b_hi; ++bb) {
        int32_t mo = static_cast<int32_t>((bb - st_base) * 3U);
        int32_t ts2 = ust[mo + 2];
        if (ts2 < 0) {
            ts2 += static_cast<int32_t>(D3);
        }
        bool unitOk = (usp[mo] == 1) && (usp[mo + 1] == 1) && (usp[mo + 2] == 1);
        if (!unitOk || ts2 != 0) {
            return false;
        }
    }
    return true;
}

__aicore__ inline __gm__ const uint32_t* Row2DBatchPtr(__gm__ const uint32_t* x, __ubuf__ const int32_t* ust,
                                                       const Packed3DArgs& a, uint32_t p_b, uint32_t st_base,
                                                       int64_t d3_u32, int64_t d23_u32, int64_t d123_u32)
{
    int64_t s0 = ls_norm_nonneg64(ust[(p_b - st_base) * 3U], a.D1);
    int64_t s1 = ls_norm_nonneg64(ust[(p_b - st_base) * 3U + 1U], a.D2);
    return x + static_cast<int64_t>(p_b) * d123_u32 + s0 * d23_u32 + s1 * d3_u32;
}

struct Row2DRingCursor
{
    uint32_t p_cur, p_b, p_i, p_it;
};

__aicore__ inline void PrefetchRow2DSlot(
    __gm__ const uint32_t* x, __ubuf__ const int32_t* ust, const Packed3DArgs& a,
    const BlockPlaneSlice& sl, uint32_t st_base, int64_t d3_u32, int64_t d23_u32,
    int64_t d123_u32, uint16_t pl_blk, uint32_t slot_b, uint32_t nbuf, uint32_t bmask,
    Row2DRingCursor& rc, __gm__ const uint32_t*& xb)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t nsl = rc.p_it & bmask;
    if (rc.p_it >= nbuf) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(nsl));
    }
    copy_gm_to_ubuf(ub_ptr_off<uint32_t>(nsl * slot_b),
                    const_cast<__gm__ uint32_t*>(xb) + static_cast<int64_t>(rc.p_i) * d23_u32,
                    0, 1, pl_blk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(nsl));
    ++rc.p_cur;
    ++rc.p_i;
    ++rc.p_it;
    if (rc.p_i == a.S1 && rc.p_cur < sl.p1) {
        rc.p_i = 0U;
        ++rc.p_b;
        xb = Row2DBatchPtr(x, ust, a, rc.p_b, st_base, d3_u32, d23_u32, d123_u32);
    }
#else
    (void)x; (void)ust; (void)a; (void)sl; (void)st_base; (void)d3_u32; (void)d23_u32;
    (void)d123_u32; (void)pl_blk; (void)slot_b; (void)nbuf; (void)bmask; (void)rc; (void)xb;
#endif
}

__aicore__ inline void RunRow2DCropRing(
    __gm__ const uint32_t* x, __ubuf__ const int32_t* ust, __gm__ uint32_t* y,
    const Packed3DArgs& a, const BlockPlaneSlice& sl, uint32_t st_base)
{
#if BS_HAS_AIV_INTRINSICS
    int64_t pl_b = a.S2 * a.D3 * a.eb;
    int64_t d3_u32 = (a.D3 * a.eb) >> 2;
    int64_t d23_u32 = a.D2 * d3_u32;
    int64_t d123_u32 = a.D1 * d23_u32;
    uint16_t pl_blk = static_cast<uint16_t>(pl_b >> 5);
    uint32_t slot_b = static_cast<uint32_t>(pl_b);
    uint32_t nbuf = (4U * slot_b <= kUbLim) ? 4U : 2U;
    uint32_t bmask = nbuf - 1U;
    uint32_t pre = (nbuf == 4U) ? 2U : 1U;
    Row2DRingCursor rc{sl.p0, sl.b_lo, sl.p0 - sl.b_lo * a.S1, 0U};
    __gm__ const uint32_t* xb = Row2DBatchPtr(x, ust, a, rc.p_b, st_base, d3_u32, d23_u32, d123_u32);

    #pragma unroll(1)
    for (uint32_t it = 0U; it < sl.pn; ++it) {
        #pragma unroll(1)
        while (rc.p_it < sl.pn && rc.p_it <= it + pre) {
            PrefetchRow2DSlot(x, ust, a, sl, st_base, d3_u32, d23_u32, d123_u32,
                              pl_blk, slot_b, nbuf, bmask, rc, xb);
        }
        uint32_t sl_idx = it & bmask;
        wait_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(sl_idx));
        copy_ubuf_to_gm(y + static_cast<int64_t>(sl.p0 + it) * (pl_b >> 2),
                        ub_ptr_off<uint32_t>(sl_idx * slot_b), 0, 1, pl_blk, 0, 0);
        if (it + nbuf < sl.pn) {
            set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(sl_idx));
        }
    }
#else
    (void)x; (void)ust; (void)y; (void)a; (void)sl; (void)st_base;
#endif
}

__aicore__ inline void LoadRow2DRangeMeta(__gm__ const int32_t* st, __gm__ const int32_t* sp,
                                          __ubuf__ int32_t* ust, __ubuf__ int32_t* usp,
                                          uint32_t b_lo, uint32_t n_bat)
{
#if BS_HAS_AIV_INTRINSICS
    copy_gm_to_ubuf_align_b32(ust, const_cast<__gm__ int32_t*>(st) + static_cast<int64_t>(b_lo) * 3,
                              0, 1, n_bat * 12U, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(usp, const_cast<__gm__ int32_t*>(sp) + static_cast<int64_t>(b_lo) * 3,
                              0, 1, n_bat * 12U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
#else
    (void)st; (void)sp; (void)ust; (void)usp; (void)b_lo; (void)n_bat;
#endif
}

__aicore__ inline Packed3DArgs DecodeRow2DArgs(uint64_t pBD1, uint64_t pD23S1, uint64_t pS2_f16)
{
    Packed3DArgs a = DecodePacked3DArgs(pBD1, pD23S1, 0ULL);
    a.S2 = static_cast<int64_t>(pS2_f16 & 0xFFFFULL);
    a.S3 = a.D3;
    a.is_f16 = static_cast<int32_t>((pS2_f16 >> 16) & 1ULL);
    a.eb = a.is_f16 ? 2LL : 4LL;
    return a;
}

__aicore__ inline void k_ls39b_row2d_crop(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, uint64_t pBD1, uint64_t pD23S1, uint64_t pS2_f16)
{
#if BS_HAS_AIV_INTRINSICS
    Packed3DArgs a = DecodeRow2DArgs(pBD1, pD23S1, pS2_f16);
    __ubuf__ int32_t* ust = ub_ptr_off<int32_t>(kUbStBuf);
    __ubuf__ int32_t* usp = ub_ptr_off<int32_t>(kUbSpBuf);
    bool pre_all = (a.B <= 40U);
    if (pre_all) {
        uint16_t m_nb = static_cast<uint16_t>((a.B * 12U + 31U) >> 5);
        copy_gm_to_ubuf(ust, const_cast<__gm__ int32_t*>(st), 0, 1, m_nb, 0, 0);
        copy_gm_to_ubuf(usp, const_cast<__gm__ int32_t*>(sp), 0, 1, m_nb, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    }
    BlockPlaneSlice sl = ComputeBlockPlaneSlice(a.B, a.S1);
    if (sl.pn == 0U) {
        if (pre_all) {
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        }
        return;
    }
    if (!pre_all) {
        if (sl.n_bat > 40U) {
            ls39b_cold::crop_fallback_planes<0>(
                x, st, sp, y, a.D1, a.D2, a.D3, a.S1, a.S2, a.D3, a.is_f16, sl.p0, sl.pn);
            return;
        }
        LoadRow2DRangeMeta(st, sp, ust, usp, sl.b_lo, sl.n_bat);
    }
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    uint32_t st_base = pre_all ? 0U : sl.b_lo;
    if (2 * a.S2 * a.D3 * a.eb <= static_cast<int64_t>(kUbLim) &&
        CheckRow2DCropBatches(ust, usp, a.D3, sl.b_lo, sl.b_hi, st_base)) {
        RunRow2DCropRing(x, ust, y, a, sl, st_base);
        return;
    }
    ls39b_cold::crop_fallback_planes<0>(
        x, st, sp, y, a.D1, a.D2, a.D3, a.S1, a.S2, a.D3, a.is_f16, sl.p0, sl.pn);
#else
    (void)x; (void)st; (void)sp; (void)y; (void)pBD1; (void)pD23S1; (void)pS2_f16;
#endif
}

}  // namespace body_slice_detail

#endif  // BODY_SLICE_AIV_1D_H_
