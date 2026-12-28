/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BODY_SLICE_AIV_SDMA_H_
#define BODY_SLICE_AIV_SDMA_H_

#include "body_slice_common.h"

namespace body_slice_detail
{
struct SdmaB1Params
{
    int64_t D1, D2, D3, S1, S2, S3, eb;
    int32_t is_f16;
    uint32_t split_shift, split_mask, u0, un;
    uint16_t strip_rows;
};

__aicore__ inline void RunSdmaB1Direct(__gm__ const uint32_t* xb, __gm__ uint32_t* y,
                                       const SdmaB1Params& p, int64_t d23_u32, int64_t d3_u32,
                                       int64_t strip_u32, uint16_t s3_blk, uint16_t d3_blk,
                                       uint16_t out_blk, uint32_t out_slot)
{
#if BS_HAS_AIV_INTRINSICS
    uint16_t gap_blk = static_cast<uint16_t>(d3_blk - s3_blk);
    int64_t strip_d3_u32 = static_cast<int64_t>(p.strip_rows) * d3_u32;
    uint32_t p_k = 0U;
    #pragma unroll(1)
    for (uint32_t k = 0U; k < p.un; ++k) {
        #pragma unroll(1)
        while (p_k < p.un && p_k <= k + 3U) {
            uint32_t nsl = p_k & 3U;
            if (p_k >= 4U) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(nsl));
            }
            uint32_t gu = p.u0 + p_k;
            int64_t src_off = static_cast<int64_t>(gu >> p.split_shift) * d23_u32 +
                              static_cast<int64_t>(gu & p.split_mask) * strip_d3_u32;
            copy_gm_to_ubuf(ub_ptr_off<uint32_t>(nsl * out_slot),
                            const_cast<__gm__ uint32_t*>(xb) + src_off, 0, p.strip_rows, s3_blk, gap_blk, 0);
            set_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(nsl));
            ++p_k;
        }
        uint32_t sl = k & 3U;
        wait_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(sl));
        copy_ubuf_to_gm(y + static_cast<int64_t>(p.u0 + k) * strip_u32,
                        ub_ptr_off<uint32_t>(sl * out_slot), 0, 1, out_blk, 0, 0);
        if (k + 4U < p.un) {
            set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(sl));
        }
    }
#else
    (void)xb; (void)y; (void)p; (void)d23_u32; (void)d3_u32;
    (void)strip_u32; (void)s3_blk; (void)d3_blk; (void)out_blk; (void)out_slot;
#endif
}

__aicore__ inline void EmitVcopySlotToGm(__gm__ uint32_t* dst, uint32_t o_off, uint32_t i_off,
                                         uint32_t off_u32, uint8_t rows, uint16_t s3_blk,
                                         uint16_t load_rblk, uint16_t out_blk,
                                         uint32_t k, uint32_t nbuf, uint32_t total, event_t ev)
{
#if BS_HAS_AIV_INTRINSICS
    wait_flag(PIPE_MTE2, PIPE_V, ev);
    if (k >= nbuf) {
        wait_flag(PIPE_MTE3, PIPE_V, ev);
    }
    vcopy(ub_ptr_off<uint32_t>(o_off), ub_ptr_off<uint32_t>(i_off) + off_u32,
          rows, 1, 1, s3_blk, load_rblk);
    if (k + nbuf < total) {
        set_flag(PIPE_V, PIPE_MTE2, ev);
    }
    set_flag(PIPE_V, PIPE_MTE3, ev);
    wait_flag(PIPE_V, PIPE_MTE3, ev);
    copy_ubuf_to_gm(dst, ub_ptr_off<uint32_t>(o_off), 0, 1, out_blk, 0, 0);
    if (k + nbuf < total) {
        set_flag(PIPE_MTE3, PIPE_V, ev);
    }
#else
    (void)dst; (void)o_off; (void)i_off; (void)off_u32; (void)rows;
    (void)s3_blk; (void)load_rblk; (void)out_blk; (void)k; (void)nbuf; (void)total; (void)ev;
#endif
}

__aicore__ inline void RunSdmaB1Al128Vcopy(__gm__ const uint32_t* xb, __gm__ uint32_t* y,
                                           const SdmaB1Params& p, int64_t d23_u32, int64_t d3_u32,
                                           int64_t strip_u32, uint16_t s3_blk, uint16_t d3_blk,
                                           uint16_t load_rblk, uint16_t out_blk, uint32_t out_slot,
                                           uint32_t off_u32)
{
#if BS_HAS_AIV_INTRINSICS
    uint16_t gap_blk = static_cast<uint16_t>(d3_blk - load_rblk);
    uint32_t in_slot = static_cast<uint32_t>(static_cast<int64_t>(p.strip_rows) * load_rblk * 32LL);
    uint32_t o_base = 4U * in_slot;
    int64_t strip_d3_u32 = static_cast<int64_t>(p.strip_rows) * d3_u32;
    SetS3BlockMask(s3_blk);
    uint32_t p_k = 0U;
    #pragma unroll(1)
    for (uint32_t k = 0U; k < p.un; ++k) {
        #pragma unroll(1)
        while (p_k < p.un && p_k <= k + 3U) {
            uint32_t nsl = p_k & 3U;
            if (p_k >= 4U) {
                wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(nsl));
            }
            uint32_t gu = p.u0 + p_k;
            int64_t src_off = static_cast<int64_t>(gu >> p.split_shift) * d23_u32 +
                              static_cast<int64_t>(gu & p.split_mask) * strip_d3_u32;
            copy_gm_to_ubuf(ub_ptr_off<uint32_t>(nsl * in_slot),
                            const_cast<__gm__ uint32_t*>(xb) + src_off, 0, p.strip_rows, load_rblk, gap_blk, 0);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(nsl));
            ++p_k;
        }
        uint32_t sl = k & 3U;
        EmitVcopySlotToGm(y + static_cast<int64_t>(p.u0 + k) * strip_u32, o_base + sl * out_slot,
                          sl * in_slot, off_u32, static_cast<uint8_t>(p.strip_rows), s3_blk, load_rblk,
                          out_blk, k, 4U, p.un, static_cast<event_t>(sl));
    }
#else
    (void)xb; (void)y; (void)p; (void)d23_u32; (void)d3_u32; (void)strip_u32;
    (void)s3_blk; (void)d3_blk; (void)load_rblk; (void)out_blk; (void)out_slot; (void)off_u32;
#endif
}

__aicore__ inline void RunSdmaB1Unit(__gm__ const uint32_t* x, __ubuf__ const int32_t* ust,
                                     __gm__ uint32_t* y, const SdmaB1Params& p)
{
#if BS_HAS_AIV_INTRINSICS
    int64_t s0 = ls_norm_nonneg64(ust[0], p.D1);
    int64_t s1 = ls_norm_nonneg64(ust[1], p.D2);
    int64_t s2_b = ls_norm_nonneg64(ust[2], p.D3) * p.eb;
    int64_t d3_b = p.D3 * p.eb;
    int64_t s3_b = p.S3 * p.eb;
    int64_t strip_out_b = static_cast<int64_t>(p.strip_rows) * s3_b;
    int64_t d23_b = p.D2 * d3_b;
    uint16_t s3_blk = static_cast<uint16_t>(s3_b >> 5);
    uint16_t d3_blk = static_cast<uint16_t>(d3_b >> 5);
    uint16_t out_blk = static_cast<uint16_t>(strip_out_b >> 5);

    if (((reinterpret_cast<uint64_t>(x) + static_cast<uint64_t>(s2_b)) & 31ULL) != 0ULL) {
        __gm__ const uint8_t* xb8 = reinterpret_cast<__gm__ const uint8_t*>(x) + (s0 * p.D2 + s1) * d3_b + s2_b;
        ls39b_cold::sdma_unalign_strips<0>(
            xb8, y, d23_b, d3_b, strip_out_b >> 2, p.strip_rows, p.split_mask, p.split_shift,
            static_cast<uint32_t>(s3_b), static_cast<uint32_t>(d3_b - s3_b),
            out_blk, static_cast<uint32_t>(strip_out_b), p.u0, p.un,
            ((reinterpret_cast<uint64_t>(xb8) & 3ULL) == 0ULL));
        return;
    }
    int64_t al_b = s2_b & ~127LL;
    int64_t off_blk = (s2_b - al_b) >> 5;
    int64_t r_blk = (((s2_b - al_b) + s3_b + 127LL) & ~127LL) >> 5;
    bool alGeom = (off_blk > 0) && (s3_blk <= 8) && (r_blk < d3_blk) && (r_blk <= 255);
    bool alAddr = ((al_b + r_blk * 32LL) <= d3_b) && ((((s0 * p.D2 + s1) * d3_b + al_b) & 127LL) == 0LL);
    bool useAl = alGeom && alAddr && (4 * static_cast<int64_t>(p.strip_rows) * (r_blk + s3_blk) * 32LL <= kUbLim);
    int64_t base_u32 = s0 * (d23_b >> 2) + s1 * (d3_b >> 2);
    if (!useAl) {
        RunSdmaB1Direct(x + base_u32 + (s2_b >> 2), y, p, d23_b >> 2, d3_b >> 2, strip_out_b >> 2,
                        s3_blk, d3_blk, out_blk, static_cast<uint32_t>(strip_out_b));
        return;
    }
    RunSdmaB1Al128Vcopy(x + base_u32 + (al_b >> 2), y, p, d23_b >> 2, d3_b >> 2, strip_out_b >> 2,
                        s3_blk, d3_blk, static_cast<uint16_t>(r_blk), out_blk,
                        static_cast<uint32_t>(strip_out_b), static_cast<uint32_t>(off_blk * 8LL));
#else
    (void)x; (void)ust; (void)y; (void)p;
#endif
}

__aicore__ inline void k_ls39b_sdma_b1(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, uint64_t pD, uint64_t pS_f16, uint64_t pQ)
{
#if BS_HAS_AIV_INTRINSICS
    __ubuf__ int32_t* ust = ub_ptr_off<int32_t>(kUbStBuf);
    __ubuf__ int32_t* usp = ub_ptr_off<int32_t>(kUbSpBuf);
    copy_gm_to_ubuf(ust, const_cast<__gm__ int32_t*>(st), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(usp, const_cast<__gm__ int32_t*>(sp), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    SdmaB1Params p{};
    p.D1 = static_cast<int64_t>(pD & 0xFFFFFULL);
    p.D2 = static_cast<int64_t>((pD >> 20) & 0xFFFFFULL);
    p.D3 = static_cast<int64_t>((pD >> 40) & 0xFFFFFULL);
    p.S1 = static_cast<int64_t>(pS_f16 & 0xFFFFULL);
    p.S2 = static_cast<int64_t>((pS_f16 >> 16) & 0xFFFFULL);
    p.S3 = static_cast<int64_t>((pS_f16 >> 32) & 0xFFFFULL);
    p.is_f16 = static_cast<int32_t>((pS_f16 >> 48) & 1ULL);
    p.eb = p.is_f16 ? 2LL : 4LL;
    p.split_shift = static_cast<uint32_t>((pS_f16 >> 49) & 3ULL);
    p.split_mask = (1U << p.split_shift) - 1U;
    p.strip_rows = static_cast<uint16_t>(p.S2 >> p.split_shift);
    uint32_t bid = static_cast<uint32_t>(AscendC::GetBlockIdx());
    uint32_t q = static_cast<uint32_t>(pQ & 0xFFFFFFFFULL);
    uint32_t r = static_cast<uint32_t>(pQ >> 32);
    p.u0 = bid * q + ((bid < r) ? bid : r);
    p.un = q + ((bid < r) ? 1U : 0U);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    if (p.un == 0U) {
        return;
    }
    if (__builtin_expect(((usp[0] ^ 1) | (usp[1] ^ 1) | (usp[2] ^ 1)) == 0, 1)) {
        RunSdmaB1Unit(x, ust, y, p);
        return;
    }
    ls39b_cold::universal_rows_any<0>(x, st, sp, y, p.D1, p.D2, p.D3, p.S1, p.S2, p.S3, p.is_f16 ? 2 : 0, 0U,
                                      static_cast<int64_t>(p.u0) * p.strip_rows,
                                      static_cast<int64_t>(p.un) * p.strip_rows);
#else
    (void)x; (void)st; (void)sp; (void)y; (void)pD; (void)pS_f16; (void)pQ;
#endif
}

__aicore__ inline void RunHighOrDirectLoop(
    __gm__ const uint8_t* xsrc, __gm__ uint32_t* yb, int64_t d23_b, int64_t s23_u32,
    uint16_t s2_u16, uint16_t rl, uint16_t gb, uint16_t out_blk,
    uint32_t out_pl_b, uint32_t i0, uint32_t in)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t nbuf = (4U * out_pl_b <= kUbLim) ? 4U : 2U;
    uint32_t bmask = nbuf - 1U;
    uint32_t pre = (nbuf == 4U) ? 2U : 1U;
    uint32_t p_k = 0U;
    #pragma unroll(1)
    for (uint32_t k = 0U; k < in; ++k) {
        #pragma unroll(1)
        while (p_k < in && p_k <= k + pre) {
            uint32_t nsl = p_k & bmask;
            if (p_k >= nbuf) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(nsl));
            }
            __gm__ uint8_t* spk = const_cast<__gm__ uint8_t*>(xsrc) + static_cast<int64_t>(i0 + p_k) * d23_b;
            copy_gm_to_ubuf(ub_ptr_off<uint32_t>(nsl * out_pl_b),
                            reinterpret_cast<__gm__ uint32_t*>(spk), 0, s2_u16, rl, gb, 0);
            set_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(nsl));
            ++p_k;
        }
        uint32_t sl = k & bmask;
        wait_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(sl));
        copy_ubuf_to_gm(yb + static_cast<int64_t>(i0 + k) * s23_u32,
                        ub_ptr_off<uint32_t>(sl * out_pl_b), 0, 1, out_blk, 0, 0);
        if (k + nbuf < in) {
            set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(sl));
        }
    }
#else
    (void)xsrc; (void)yb; (void)d23_b; (void)s23_u32; (void)s2_u16;
    (void)rl; (void)gb; (void)out_blk; (void)out_pl_b; (void)i0; (void)in;
#endif
}

__aicore__ inline void RunHighOrVcopy128Loop(
    __gm__ const uint8_t* xsrc, __gm__ uint32_t* yb, int64_t d23_b, int64_t s23_u32,
    uint16_t s2_u16, uint16_t s3_blk, uint16_t rl, uint16_t gb, uint16_t out_blk,
    uint32_t in_sl, uint32_t out_pl_b, uint32_t off_u32, uint32_t i0, uint32_t in)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t nbuf = (4U * (in_sl + out_pl_b) <= kUbLim) ? 4U : 2U;
    uint32_t bmask = nbuf - 1U;
    uint32_t o_base = nbuf * in_sl;
    uint32_t pre = (nbuf == 4U) ? 2U : 1U;
    uint32_t p_k = 0U;
    SetS3BlockMask(s3_blk);
    #pragma unroll(1)
    for (uint32_t k = 0U; k < in; ++k) {
        #pragma unroll(1)
        while (p_k < in && p_k <= k + pre) {
            uint32_t nsl = p_k & bmask;
            if (p_k >= nbuf) {
                wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(nsl));
            }
            __gm__ uint8_t* spk = const_cast<__gm__ uint8_t*>(xsrc) + static_cast<int64_t>(i0 + p_k) * d23_b;
            copy_gm_to_ubuf(ub_ptr_off<uint32_t>(nsl * in_sl),
                            reinterpret_cast<__gm__ uint32_t*>(spk), 0, s2_u16, rl, gb, 0);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(nsl));
            ++p_k;
        }
        uint32_t sl = k & bmask;
        EmitVcopySlotToGm(yb + static_cast<int64_t>(i0 + k) * s23_u32, o_base + sl * out_pl_b,
                          sl * in_sl, off_u32, static_cast<uint8_t>(s2_u16), s3_blk, rl,
                          out_blk, k, nbuf, in, static_cast<event_t>(sl));
    }
#else
    (void)xsrc; (void)yb; (void)d23_b; (void)s23_u32; (void)s2_u16; (void)s3_blk;
    (void)rl; (void)gb; (void)out_blk; (void)in_sl; (void)out_pl_b; (void)off_u32; (void)i0; (void)in;
#endif
}

__aicore__ inline void RunHighOrUnitBatch(
    __gm__ const uint32_t* x, __ubuf__ const int32_t* ust, __gm__ uint32_t* y,
    const Packed3DArgs& a, uint32_t b, int32_t mo, uint32_t i0, uint32_t in)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t out_pl_b = static_cast<uint32_t>(a.S2 * a.S3 * a.eb);
    int64_t d3_b = a.D3 * a.eb;
    int64_t d23_b = a.D2 * d3_b;
    uint16_t s3_blk = static_cast<uint16_t>((a.S3 * a.eb) >> 5);
    uint16_t d3_blk = static_cast<uint16_t>(d3_b >> 5);
    uint16_t out_blk = static_cast<uint16_t>(out_pl_b >> 5);
    int64_t s0 = ls_norm_nonneg64(ust[mo], a.D1);
    int64_t s1 = ls_norm_nonneg64(ust[mo + 1], a.D2);
    int64_t s2_b = ls_norm_nonneg64(ust[mo + 2], a.D3) * a.eb;
    __gm__ const uint8_t* xbase = reinterpret_cast<__gm__ const uint8_t*>(x) +
        ((static_cast<int64_t>(b) * a.D1 + s0) * a.D2 * a.D3 + s1 * a.D3) * a.eb;
    __gm__ const uint8_t* xb8 = xbase + s2_b;
    __gm__ uint32_t* yb = y + static_cast<int64_t>(b) * (static_cast<int64_t>(a.S1) * (out_pl_b >> 2));
    if (((reinterpret_cast<uint64_t>(xb8) & 127ULL) == 0ULL) &&
        (((a.S3 * a.eb) & 127LL) == 0LL) && ((d3_b & 127LL) == 0LL)) {
        RunHighOrDirectLoop(xb8, yb, d23_b, out_pl_b >> 2, static_cast<uint16_t>(a.S2),
                            s3_blk, static_cast<uint16_t>(d3_blk - s3_blk), out_blk, out_pl_b, i0, in);
        return;
    }
    int64_t al_b = s2_b & ~127LL;
    int64_t r_blk = (((s2_b - al_b) + a.S3 * a.eb + 127LL) & ~127LL) >> 5;
    bool vcGeom = ((s2_b & 31LL) == 0LL) && (s3_blk <= 8) && (a.S2 <= 255);
    bool vcLim = (r_blk < d3_blk) && (r_blk <= 255) && ((al_b + r_blk * 32LL) <= d3_b) &&
                 (2 * a.S2 * (r_blk + s3_blk) * 32LL <= kUbLim);
    if (vcGeom && vcLim) {
        uint16_t rl = static_cast<uint16_t>(r_blk);
        RunHighOrVcopy128Loop(xbase + al_b, yb, d23_b, out_pl_b >> 2, static_cast<uint16_t>(a.S2), s3_blk, rl,
                              static_cast<uint16_t>(d3_blk - rl), out_blk, static_cast<uint32_t>(a.S2 * rl * 32LL),
                              out_pl_b, static_cast<uint32_t>((s2_b - al_b) >> 2), i0, in);
        return;
    }
    ls39b_cold::sdma_unalign_strips<0>(
        xb8, yb, d23_b, d3_b, out_pl_b >> 2, static_cast<uint16_t>(a.S2), 0U, 0U,
        static_cast<uint32_t>(a.S3 * a.eb), static_cast<uint32_t>((a.D3 - a.S3) * a.eb),
        out_blk, out_pl_b, i0, in, ((reinterpret_cast<uint64_t>(xb8) & 3ULL) == 0ULL));
#else
    (void)x; (void)ust; (void)y; (void)a; (void)b; (void)mo; (void)i0; (void)in;
#endif
}

struct CropPlaneCtx {
    Packed3DArgs a;
    BlockPlaneSlice sl;
    __ubuf__ int32_t* ust;
    __ubuf__ int32_t* usp;
};

__aicore__ inline bool PrepareCropPlanesMeta(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, uint64_t pBD1, uint64_t pD23S1, uint64_t pS23_f16, CropPlaneCtx& ctx)
{
#if BS_HAS_AIV_INTRINSICS
    ctx.a = DecodePacked3DArgs(pBD1, pD23S1, pS23_f16);
    ctx.sl = ComputeBlockPlaneSlice(ctx.a.B, ctx.a.S1);
    if (ctx.sl.pn == 0U) {
        return false;
    }
    if (ctx.sl.n_bat > 40U) {
        ls39b_cold::crop_fallback_planes<0>(
            x, st, sp, y, ctx.a.D1, ctx.a.D2, ctx.a.D3,
            ctx.a.S1, ctx.a.S2, ctx.a.S3, ctx.a.is_f16, ctx.sl.p0, ctx.sl.pn);
        return false;
    }
    ctx.ust = ub_ptr_off<int32_t>(kUbStBuf);
    ctx.usp = ub_ptr_off<int32_t>(kUbSpBuf);
    copy_gm_to_ubuf_align_b32(ctx.ust, const_cast<__gm__ int32_t*>(st) + static_cast<int64_t>(ctx.sl.b_lo) * 3,
                              0, 1, ctx.sl.n_bat * 12U, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(ctx.usp, const_cast<__gm__ int32_t*>(sp) + static_cast<int64_t>(ctx.sl.b_lo) * 3,
                              0, 1, ctx.sl.n_bat * 12U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    return true;
#else
    (void)x; (void)st; (void)sp; (void)y; (void)pBD1; (void)pD23S1; (void)pS23_f16; (void)ctx;
    return false;
#endif
}

__aicore__ inline void k_ls39b_sdma_high_or(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, uint64_t pBD1, uint64_t pD23S1, uint64_t pS23_f16)
{
#if BS_HAS_AIV_INTRINSICS
    CropPlaneCtx ctx;
    if (!PrepareCropPlanesMeta(x, st, sp, y, pBD1, pD23S1, pS23_f16, ctx)) {
        return;
    }
    const Packed3DArgs& a = ctx.a;
    const BlockPlaneSlice& sl = ctx.sl;
    __ubuf__ int32_t* ust = ctx.ust;
    __ubuf__ int32_t* usp = ctx.usp;
    uint32_t cur_p = sl.p0;
    while (cur_p < sl.p1) {
        uint32_t b = SafeDivU32(cur_p, a.S1);
        uint32_t i0 = cur_p - b * a.S1;
        uint32_t in = (a.S1 - i0 > sl.p1 - cur_p) ? (sl.p1 - cur_p) : (a.S1 - i0);
        int32_t mo = static_cast<int32_t>((b - sl.b_lo) * 3U);
        if ((usp[mo] == 1) && (usp[mo + 1] == 1) && (usp[mo + 2] == 1)) {
            RunHighOrUnitBatch(x, ust, y, a, b, mo, i0, in);
        } else {
            ls39b_cold::crop_fallback_planes<0>(
                x, st, sp, y, a.D1, a.D2, a.D3, a.S1, a.S2, a.S3, a.is_f16, cur_p, in);
        }
        if (cur_p + in < sl.p1) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
        cur_p += in;
    }
#else
    (void)x; (void)st; (void)sp; (void)y; (void)pBD1; (void)pD23S1; (void)pS23_f16;
#endif
}

}  // namespace body_slice_detail

#endif  // BODY_SLICE_AIV_SDMA_H_
