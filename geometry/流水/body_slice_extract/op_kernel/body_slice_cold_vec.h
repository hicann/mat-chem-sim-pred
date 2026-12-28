/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BODY_SLICE_COLD_VEC_H_
#define BODY_SLICE_COLD_VEC_H_

#include "body_slice_common.h"

namespace body_slice_detail
{
struct ColdBatchWindow
{
    uint32_t b, i0, in;
    int64_t s0, s1, s2;
};

__aicore__ inline ColdBatchWindow DecodeColdBatchWindow(
    __ubuf__ const int32_t* ust, int64_t D1, int64_t D2, int64_t D3,
    int64_t S1, uint32_t cur_p, uint32_t p1, uint32_t st_base_b)
{
    ColdBatchWindow w{};
    uint32_t s1_u = static_cast<uint32_t>(S1);
    w.b = SafeDivU32(cur_p, s1_u);
    w.i0 = cur_p - w.b * s1_u;
    w.in = (s1_u - w.i0 > p1 - cur_p) ? (p1 - cur_p) : (s1_u - w.i0);
    int32_t mo = static_cast<int32_t>((w.b - st_base_b) * 3U);
    w.s0 = ls_norm_nonneg64(ust[mo], D1);
    w.s1 = ls_norm_nonneg64(ust[mo + 1], D2);
    w.s2 = ls_norm_nonneg64(ust[mo + 2], D3);
    return w;
}

__aicore__ inline uint32_t bit_span32(int32_t lo, int32_t hi, int32_t base)
{
    int32_t a = lo - base;
    int32_t b = hi - base;
    if (b <= 0 || a >= 32) {
        return 0U;
    }
    if (a < 0) {
        a = 0;
    }
    if (b > 32) {
        b = 32;
    }
    uint32_t cnt = static_cast<uint32_t>(b - a);
    return ((cnt == 32U) ? 0xFFFFFFFFU : ((1U << cnt) - 1U)) << static_cast<uint32_t>(a);
}

__aicore__ inline void BuildMaskWpr3(__ubuf__ uint32_t* ub_m32, const uint32_t w[4], uint32_t total_w)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t a = w[0];
    uint32_t b = w[1];
    uint32_t c = w[2];
    constexpr uint64_t kM0 = 0x9249249249249249ULL;
    constexpr uint64_t kM1 = 0x2492492492492492ULL;
    constexpr uint64_t kM2 = 0x4924924924924924ULL;
    #pragma unroll(1)
    for (uint32_t p = 0U; p < 3U; ++p) {
        uint32_t base = p * 64U;
        if (total_w > base) {
            uint32_t rem = total_w - base;
            uint8_t rp = 1U;
            while (static_cast<uint32_t>(rp) * 192U < rem) {
                ++rp;
            }
            set_vector_mask(0ULL, kM0);
            vector_dup(ub_m32 + base, a, rp, 1, 1, 24, 0);
            set_vector_mask(0ULL, kM1);
            vector_dup(ub_m32 + base, b, rp, 1, 1, 24, 0);
            set_vector_mask(0ULL, kM2);
            vector_dup(ub_m32 + base, c, rp, 1, 1, 24, 0);
        }
        uint32_t t = a;
        a = b;
        b = c;
        c = t;
    }
#else
    (void)ub_m32; (void)w; (void)total_w;
#endif
}

__aicore__ inline void VredFlatBatchD364(
    __gm__ const uint8_t* xb8, __gm__ uint32_t* y, __ubuf__ uint32_t* fm32,
    int64_t d23_b, int64_t out_pl_b, int64_t load_e, int64_t S2, int64_t S3, int64_t s2,
    uint16_t in_blk, uint16_t fout_blk, uint32_t in_sl, uint32_t out_sl, uint32_t fo_base,
    uint32_t cur_p, uint32_t idx0, uint32_t i0, uint32_t in)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t pf = (in < 4U) ? in : 4U;
    for (uint32_t k = 0U; k < pf; ++k) {
        __gm__ uint8_t* spk = const_cast<__gm__ uint8_t*>(xb8) + static_cast<int64_t>(i0 + k) * d23_b;
        copy_gm_to_ubuf(ub_ptr_off<uint32_t>((idx0 + k) * in_sl),
                        reinterpret_cast<__gm__ uint32_t*>(spk), 0, 1, in_blk, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(k));
    }
    uint64_t bm = (S3 == 64) ? ~0ULL
                             : (((1ULL << static_cast<uint32_t>(S3)) - 1ULL) << static_cast<uint32_t>(s2));
    DupMask64(fm32, bm, static_cast<uint8_t>((static_cast<uint32_t>(S2) * 2U + 63U) >> 6));
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(load_e));
    #pragma unroll(1)
    for (uint32_t k = 0U; k < in; ++k) {
        event_t ev = static_cast<event_t>(k & 3U);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        vreducev2(ub_ptr_off<uint32_t>(fo_base + (idx0 + k) * out_sl),
                  ub_ptr_off<uint32_t>((idx0 + k) * in_sl), fm32, 1, 1, 0, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        if (k + 4U < in) {
            __gm__ uint8_t* nspk = const_cast<__gm__ uint8_t*>(xb8) + static_cast<int64_t>(i0 + k + 4U) * d23_b;
            copy_gm_to_ubuf(ub_ptr_off<uint32_t>((idx0 + k + 4U) * in_sl),
                            reinterpret_cast<__gm__ uint32_t*>(nspk), 0, 1, in_blk, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev);
        }
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        __gm__ uint8_t* yp8 = reinterpret_cast<__gm__ uint8_t*>(y) + static_cast<int64_t>(cur_p + k) * out_pl_b;
        copy_ubuf_to_gm(reinterpret_cast<__gm__ uint32_t*>(yp8),
                        ub_ptr_off<uint32_t>(fo_base + (idx0 + k) * out_sl), 0, 1, fout_blk, 0, 0);
    }
    set_mask_norm();
#else
    (void)xb8; (void)y; (void)fm32; (void)d23_b; (void)out_pl_b; (void)load_e; (void)S2; (void)S3; (void)s2;
    (void)in_blk; (void)fout_blk; (void)in_sl; (void)out_sl; (void)fo_base; (void)cur_p; (void)idx0; (void)i0; (void)in;
#endif
}

__aicore__ inline void VredGenericStep(__gm__ const uint8_t* spk, __gm__ uint8_t* yp8,
                                       __ubuf__ uint32_t* ub_m32, uint16_t in_blk, uint32_t o_base,
                                       uint32_t out_pl_b, int32_t is_f16)
{
#if BS_HAS_AIV_INTRINSICS
    copy_gm_to_ubuf(ub_ptr_off<uint32_t>(0U),
                    reinterpret_cast<__gm__ uint32_t*>(const_cast<__gm__ uint8_t*>(spk)), 0, 1, in_blk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (is_f16 == 0) {
        vreducev2(ub_ptr_off<uint32_t>(o_base), ub_ptr_off<uint32_t>(0U), ub_m32, 1, 1, 0, 8, 8);
    } else {
        vreducev2(ub_ptr_off<uint16_t>(o_base), ub_ptr_off<uint16_t>(0U),
                  reinterpret_cast<__ubuf__ uint16_t*>(ub_m32), 1, 1, 0, 8, 8);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (is_f16 == 0) {
        emit_gm_u32(reinterpret_cast<__gm__ uint32_t*>(yp8), ub_ptr_off<uint32_t>(o_base), out_pl_b);
    } else {
        emit_gm_u16(reinterpret_cast<__gm__ uint16_t*>(yp8), ub_ptr_off<uint16_t>(o_base), out_pl_b);
    }
    pipe_barrier(PIPE_ALL);
#else
    (void)spk; (void)yp8; (void)ub_m32; (void)in_blk; (void)o_base; (void)out_pl_b; (void)is_f16;
#endif
}

__aicore__ inline void VredGenericBatch(
    __gm__ const uint8_t* xb8, __gm__ uint32_t* y, __ubuf__ uint32_t* ub_m32,
    int64_t d23_b, int64_t out_pl_b, int64_t load_e, int64_t D3, int64_t S2, int64_t S3,
    int64_t s2, int32_t is_f16, uint16_t in_blk, uint32_t o_base, uint32_t cur_p, uint32_t i0, uint32_t in)
{
#if BS_HAS_AIV_INTRINSICS
    if (__builtin_expect(D3 == 64, 1)) {
        uint64_t bm = (S3 == 64) ? ~0ULL
                                 : (((1ULL << static_cast<uint32_t>(S3)) - 1ULL) << static_cast<uint32_t>(s2));
        DupMask64(ub_m32, bm, static_cast<uint8_t>((static_cast<uint32_t>(S2) * 2U + 63U) >> 6));
        pipe_barrier(PIPE_V);
    } else {
        ls39b_cold::build_periodic_mask_vec<0>(
            ub_m32, static_cast<int32_t>(s2), static_cast<int32_t>(S3),
            static_cast<uint32_t>(D3 >> 5), static_cast<uint32_t>(S2));
    }
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(load_e));
    for (uint32_t k = 0U; k < in; ++k) {
        __gm__ const uint8_t* spk = xb8 + static_cast<int64_t>(i0 + k) * d23_b;
        __gm__ uint8_t* yp8 = reinterpret_cast<__gm__ uint8_t*>(y) + static_cast<int64_t>(cur_p + k) * out_pl_b;
        VredGenericStep(spk, yp8, ub_m32, in_blk, o_base, static_cast<uint32_t>(out_pl_b), is_f16);
    }
    set_mask_norm();
#else
    (void)xb8; (void)y; (void)ub_m32; (void)d23_b; (void)out_pl_b; (void)load_e; (void)D3; (void)S2; (void)S3;
    (void)s2; (void)is_f16; (void)in_blk; (void)o_base; (void)cur_p; (void)i0; (void)in;
#endif
}

__aicore__ inline void ColdUnalignVcopyBatch(
    __gm__ const uint8_t* xb8, __gm__ uint32_t* y, int64_t d23_b, int64_t s23_u32,
    uint8_t s2_u8, uint16_t s3_blk, uint16_t d3_blk, uint16_t out_blk,
    uint32_t o_base, uint32_t out_sl, uint32_t span_b, uint32_t cur_p, uint32_t i0, uint32_t in, bool al4)
{
#if BS_HAS_AIV_INTRINSICS
    for (uint32_t k = 0U; k < in; ++k) {
        __ubuf__ uint32_t* u = ub_ptr_off<uint32_t>(0U);
        __gm__ uint8_t* spk = const_cast<__gm__ uint8_t*>(xb8) + static_cast<int64_t>(i0 + k) * d23_b;
        if (al4) {
            copy_gm_to_ubuf_align_b32(u, reinterpret_cast<__gm__ uint32_t*>(spk), 0, 1, span_b, 0, 0, 0, 0);
        } else {
            copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t*>(u),
                                      reinterpret_cast<__gm__ uint16_t*>(spk), 0, 1, span_b, 0, 0, 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vcopy(ub_ptr_off<uint32_t>(o_base), u, s2_u8, 1, 1, s3_blk, d3_blk);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        if ((reinterpret_cast<uint64_t>(y) & 31ULL) == 0ULL) {
            copy_ubuf_to_gm(y + static_cast<int64_t>(cur_p + k) * s23_u32,
                            ub_ptr_off<uint32_t>(o_base), 0, 1, out_blk, 0, 0);
        } else {
            emit_gm_u16(reinterpret_cast<__gm__ uint16_t*>(y + static_cast<int64_t>(cur_p + k) * s23_u32),
                        ub_ptr_off<uint16_t>(o_base), out_sl);
        }
        pipe_barrier(PIPE_ALL);
    }
#else
    (void)xb8; (void)y; (void)d23_b; (void)s23_u32; (void)s2_u8; (void)s3_blk; (void)d3_blk;
    (void)out_blk; (void)o_base; (void)out_sl; (void)span_b; (void)cur_p; (void)i0; (void)in; (void)al4;
#endif
}

__aicore__ inline void LoadUnalignStrip(__gm__ const uint8_t* xb8, __ubuf__ uint32_t* dst,
                                        int64_t d23_b, int64_t d3_b, uint16_t strip_rows,
                                        uint32_t split_mask, uint32_t split_shift,
                                        uint32_t s3_b32, uint32_t gap_b32, uint32_t gu, bool al4)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t pi = gu >> split_shift;
    uint32_t si = gu & split_mask;
    __gm__ uint8_t* spk = const_cast<__gm__ uint8_t*>(xb8) +
                          static_cast<int64_t>(pi) * d23_b + static_cast<int64_t>(si * strip_rows) * d3_b;
    if (al4) {
        copy_gm_to_ubuf_align_b32(dst, reinterpret_cast<__gm__ uint32_t*>(spk),
                                  0, strip_rows, s3_b32, 0, 0, gap_b32, 0);
    } else {
        copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t*>(dst),
                                  reinterpret_cast<__gm__ uint16_t*>(spk),
                                  0, strip_rows, s3_b32, 0, 0, gap_b32, 0);
    }
#else
    (void)xb8; (void)dst; (void)d23_b; (void)d3_b; (void)strip_rows;
    (void)split_mask; (void)split_shift; (void)s3_b32; (void)gap_b32; (void)gu; (void)al4;
#endif
}

}  // namespace body_slice_detail

namespace ls39b_cold
{
template <int>
inline __aicore__ __attribute__((noinline)) void build_periodic_mask_vec(
    __ubuf__ uint32_t* ub_m32, int32_t s2, int32_t S3, uint32_t wpr, uint32_t S2)
{
#if BS_HAS_AIV_INTRINSICS
    int32_t hi = s2 + S3;
    uint32_t total_w = S2 * wpr;
    uint32_t w[4] = {0U, 0U, 0U, 0U};
    for (uint32_t j = 0U; j < wpr; ++j) {
        w[j] = body_slice_detail::bit_span32(s2, hi, static_cast<int32_t>(j << 5));
    }
    uint8_t rep = static_cast<uint8_t>((total_w + 63U) >> 6);
    if (wpr == 1U) {
        set_vector_mask(~0ULL, ~0ULL);
        vector_dup(ub_m32, w[0], rep, 1, 1, 8, 0);
    } else if (wpr == 2U) {
        set_vector_mask(0ULL, 0x5555555555555555ULL);
        vector_dup(ub_m32, w[0], rep, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0xAAAAAAAAAAAAAAAAULL);
        vector_dup(ub_m32, w[1], rep, 1, 1, 8, 0);
    } else if (wpr == 3U) {
        body_slice_detail::BuildMaskWpr3(ub_m32, w, total_w);
    } else {
        set_vector_mask(0ULL, 0x1111111111111111ULL);
        vector_dup(ub_m32, w[0], rep, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x2222222222222222ULL);
        vector_dup(ub_m32, w[1], rep, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x4444444444444444ULL);
        vector_dup(ub_m32, w[2], rep, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x8888888888888888ULL);
        vector_dup(ub_m32, w[3], rep, 1, 1, 8, 0);
    }
    pipe_barrier(PIPE_V);
#else
    (void)ub_m32; (void)s2; (void)S3; (void)wpr; (void)S2;
#endif
}

template <int>
inline __aicore__ __attribute__((noinline)) void vred_planes_core(
    __gm__ const uint32_t* x, __ubuf__ int32_t* ust, __gm__ uint32_t* y,
    int64_t D1, int64_t D2, int64_t D3, int64_t S1, int64_t S2, int64_t S3,
    int32_t is_f16, uint32_t p0, uint32_t p1, uint32_t st_base_b)
{
#if BS_HAS_AIV_INTRINSICS
    using namespace body_slice_detail;
    int64_t eb = is_f16 ? 2LL : 4LL;
    int64_t load_e = S2 * D3;
    int64_t in_pl_b = load_e * eb;
    int64_t out_pl_b = S2 * S3 * eb;
    int64_t out_slot_b = (out_pl_b + 31LL) & ~31LL;
    int64_t mask_b = (((load_e + 7) >> 3) + 255LL) & ~255LL;
    uint32_t nbuf = (4 * (in_pl_b + out_slot_b) + mask_b <= kUbLim) ? 4U : 2U;
    uint32_t in_sl = static_cast<uint32_t>(in_pl_b);
    uint32_t out_sl = static_cast<uint32_t>(out_slot_b);
    uint32_t o_base = nbuf * in_sl;
    uint32_t tot_pn = p1 - p0;
    bool flatOk = (static_cast<int64_t>(tot_pn) * (in_pl_b + out_slot_b) + mask_b <= kUbLim) &&
                  (D3 == 64) && (is_f16 == 0) && ((out_pl_b & 31LL) == 0LL);
    uint32_t fo_base = tot_pn * in_sl;
    uint32_t cur_p = p0;
    while (cur_p < p1) {
        ColdBatchWindow w = DecodeColdBatchWindow(ust, D1, D2, D3, S1, cur_p, p1, st_base_b);
        __gm__ const uint8_t* xb8 = reinterpret_cast<__gm__ const uint8_t*>(x) +
            ((static_cast<int64_t>(w.b) * D1 + w.s0) * D2 * D3 + w.s1 * D3) * eb;
        if (__builtin_expect(flatOk, 1)) {
            VredFlatBatchD364(xb8, y, ub_ptr_off<uint32_t>(fo_base + tot_pn * out_sl), D2 * D3 * eb, out_pl_b,
                              load_e, S2, S3, w.s2, static_cast<uint16_t>(in_pl_b >> 5),
                              static_cast<uint16_t>(out_pl_b >> 5), in_sl, out_sl, fo_base,
                              cur_p, cur_p - p0, w.i0, w.in);
        } else {
            VredGenericBatch(xb8, y, ub_ptr_off<uint32_t>(o_base + nbuf * out_sl), D2 * D3 * eb, out_pl_b,
                             load_e, D3, S2, S3, w.s2, is_f16, static_cast<uint16_t>(in_pl_b >> 5),
                             o_base, cur_p, w.i0, w.in);
        }
        cur_p += w.in;
    }
#else
    (void)x; (void)ust; (void)y; (void)D1; (void)D2; (void)D3;
    (void)S1; (void)S2; (void)S3; (void)is_f16; (void)p0; (void)p1; (void)st_base_b;
#endif
}

struct PlaneByteLayout {
    int64_t eb;
    int64_t load_e;
    int64_t in_pl_b;
    int64_t out_pl_b;
    int64_t mask_b;
};

__aicore__ inline PlaneByteLayout MakePlaneByteLayout(int64_t D3, int64_t S2, int64_t S3, int32_t is_f16)
{
    PlaneByteLayout l;
    l.eb = (is_f16 != 0) ? 2LL : 4LL;
    l.load_e = S2 * D3;
    l.in_pl_b = l.load_e * l.eb;
    l.out_pl_b = S2 * S3 * l.eb;
    l.mask_b = (((l.load_e + 7) >> 3) + 255LL) & ~255LL;
    return l;
}

template <int>
inline __aicore__ __attribute__((noinline)) void cold_3d_unalign_s2(
    __gm__ const uint32_t* x, __ubuf__ int32_t* ust, __gm__ uint32_t* y,
    int64_t D1, int64_t D2, int64_t D3, int64_t S1, int64_t S2, int64_t S3,
    int32_t is_f16, uint32_t p0, uint32_t p1, uint32_t st_base_b)
{
#if BS_HAS_AIV_INTRINSICS
    using namespace body_slice_detail;
    PlaneByteLayout ly = MakePlaneByteLayout(D3, S2, S3, is_f16);
    bool ptr_al32 = (((reinterpret_cast<uint64_t>(x) | reinterpret_cast<uint64_t>(y)) & 31ULL) == 0ULL);
    if (ptr_al32 && ((D3 & 31LL) == 0LL) && (D3 <= 128) && (2 * (ly.in_pl_b + ly.out_pl_b) + ly.mask_b <= kUbLim)) {
        vred_planes_core<0>(x, ust, y, D1, D2, D3, S1, S2, S3, is_f16, p0, p1, st_base_b);
        return;
    }
    uint16_t s3_blk = static_cast<uint16_t>((S3 * ly.eb) >> 5);
    uint16_t d3_blk = static_cast<uint16_t>((D3 * ly.eb) >> 5);
    uint32_t in_sl = static_cast<uint32_t>(ly.in_pl_b);
    uint32_t out_sl = static_cast<uint32_t>(ly.out_pl_b);
    uint32_t nbuf = (4U * (in_sl + out_sl) <= kUbLim) ? 4U : ((2U * (in_sl + out_sl) <= kUbLim) ? 2U : 1U);
    uint32_t o_base = nbuf * in_sl;
    uint32_t span_b = static_cast<uint32_t>(((S2 - 1) * D3 + S3) * ly.eb);
    SetS3BlockMask(s3_blk);
    uint32_t cur_p = p0;
    while (cur_p < p1) {
        ColdBatchWindow w = DecodeColdBatchWindow(ust, D1, D2, D3, S1, cur_p, p1, st_base_b);
        int64_t s2_b = w.s2 * ly.eb;
        bool al4 = ((s2_b & 3LL) == 0LL) && ((reinterpret_cast<uint64_t>(x) & 3ULL) == 0ULL);
        __gm__ const uint8_t* xb8 = reinterpret_cast<__gm__ const uint8_t*>(x) +
            ((static_cast<int64_t>(w.b) * D1 + w.s0) * D2 * D3 + w.s1 * D3) * ly.eb + s2_b;
        ColdUnalignVcopyBatch(xb8, y, D2 * D3 * ly.eb, ly.out_pl_b >> 2, static_cast<uint8_t>(S2), s3_blk, d3_blk,
                              static_cast<uint16_t>(ly.out_pl_b >> 5), o_base, out_sl, span_b,
                              cur_p, w.i0, w.in, al4);
        cur_p += w.in;
    }
#else
    (void)x; (void)ust; (void)y; (void)D1; (void)D2; (void)D3;
    (void)S1; (void)S2; (void)S3; (void)is_f16; (void)p0; (void)p1; (void)st_base_b;
#endif
}

template <int>
inline __aicore__ __attribute__((noinline)) void sdma_unalign_strips(
    __gm__ const uint8_t* xb8, __gm__ uint32_t* y, int64_t d23_b, int64_t d3_b,
    int64_t strip_u32, uint16_t strip_rows, uint32_t split_mask, uint32_t split_shift,
    uint32_t s3_b32, uint32_t gap_b32, uint16_t out_blk, uint32_t out_slot,
    uint32_t u0, uint32_t un, bool al4)
{
#if BS_HAS_AIV_INTRINSICS
    using namespace body_slice_detail;
    uint32_t nbuf = (4U * out_slot <= kUbLim) ? 4U : 2U;
    uint32_t bmask = nbuf - 1U;
    uint32_t pre = (un <= nbuf) ? un : ((nbuf == 4U) ? 2U : 1U);
    for (uint32_t k = 0U; k < pre; ++k) {
        LoadUnalignStrip(xb8, ub_ptr_off<uint32_t>(k * out_slot), d23_b, d3_b, strip_rows,
                         split_mask, split_shift, s3_b32, gap_b32, u0 + k, al4);
        set_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(k));
    }
    for (uint32_t k = 0U; k < un; ++k) {
        uint32_t sl = k & bmask;
        if (k + pre < un) {
            uint32_t nk = k + pre;
            uint32_t nsl = nk & bmask;
            if (nk >= nbuf) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(nsl));
            }
            LoadUnalignStrip(xb8, ub_ptr_off<uint32_t>(nsl * out_slot), d23_b, d3_b, strip_rows,
                             split_mask, split_shift, s3_b32, gap_b32, u0 + nk, al4);
            set_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(nsl));
        }
        wait_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(sl));
        copy_ubuf_to_gm(y + static_cast<int64_t>(u0 + k) * strip_u32,
                        ub_ptr_off<uint32_t>(sl * out_slot), 0, 1, out_blk, 0, 0);
        if (k + nbuf < un) {
            set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(sl));
        }
    }
#else
    (void)xb8; (void)y; (void)d23_b; (void)d3_b; (void)strip_u32; (void)strip_rows;
    (void)split_mask; (void)split_shift; (void)s3_b32; (void)gap_b32; (void)out_blk;
    (void)out_slot; (void)u0; (void)un; (void)al4;
#endif
}

}  // namespace ls39b_cold

#endif  // BODY_SLICE_COLD_VEC_H_
