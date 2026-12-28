/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BODY_SLICE_MIX_CROP_H_
#define BODY_SLICE_MIX_CROP_H_

#include "body_slice_mix_tiny.h"

namespace body_slice_detail
{
__aicore__ inline bool TryTinyVol3DFast(const MixDims10& d, const LsBitSet& mask_set,
                                        __ubuf__ uint32_t* ub_x, __ubuf__ uint32_t* ub_y,
                                        __ubuf__ uint64_t* ub_m, __gm__ uint32_t* y,
                                        const int32_t a[3], int32_t base_span, uint32_t out_b)
{
#if BS_HAS_AIV_INTRINSICS
    int32_t c0 = (a[0] < 0) ? 0 : a[0];
    int32_t c1 = (a[1] < 0) ? 0 : a[1];
    int32_t c2 = (a[2] < 0) ? 0 : a[2];
    if (__builtin_expect(!(c0 < d.D1 && c1 < d.D2 && c2 < d.D3), 0)) {
        return false;
    }
    int32_t plane_sz = d.D2 * d.D3;
    int32_t head = c0 * plane_sz + c1 * d.D3 + c2;
    int32_t aligned = head & ~7;
    uint32_t rem = static_cast<uint32_t>(head - aligned);
    mask_set.flush8(ub_m, rem);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>((base_span + static_cast<int32_t>(rem) + 7) & ~7));
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vreducev2(ub_y, ub_x + aligned, reinterpret_cast<__ubuf__ uint32_t*>(ub_m), 1, 1, 0, 8, 8);
    set_mask_norm();
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    emit_gm_u32(y, ub_y, out_b);
    return true;
#else
    (void)d; (void)mask_set; (void)ub_x; (void)ub_y; (void)ub_m; (void)y;
    (void)a; (void)base_span; (void)out_b;
    return false;
#endif
}

__aicore__ inline void TinyVol3DScalarFallback(const MixDims10& d, __ubuf__ const uint32_t* ub_x,
                                               __ubuf__ uint32_t* ub_y, __gm__ uint32_t* y,
                                               const int32_t a[3], const int32_t step[3], uint32_t out_b)
{
#if BS_HAS_AIV_INTRINSICS
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    int32_t fs0 = ls_step_clamp_i32(a[0], step[0], d.D1);
    int32_t fs1 = ls_step_clamp_i32(a[1], step[1], d.D2);
    int32_t fs2 = ls_step_clamp_i32(a[2], step[2], d.D3);
    int32_t plane_sz = d.D2 * d.D3;
    LsGrid3D cur{};
    cur.init(fs0, fs1, fs2, step[0], step[1], step[2], d.S2, d.S3);
    #pragma unroll(1)
    for (uint32_t dst_pos = 0U; dst_pos < (out_b >> 2); ++dst_pos) {
        ub_y[dst_pos] = ub_x[cur.p0 * plane_sz + cur.p1 * d.D3 + cur.p2];
        cur.next(fs1, fs2);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(y, ub_y, 0, 1, out_b, 0, 0, 0, 0);
#else
    (void)d; (void)ub_x; (void)ub_y; (void)y; (void)a; (void)step; (void)out_b;
#endif
}

__aicore__ inline void k_ls39b_tiny_vol3d_mix(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, uint64_t pDS, uint64_t pb)
{
#if BS_HAS_AIV_INTRINSICS
    if (get_subblockid() != 0) {
        return;
    }
    MixDims10 d = UnpackMixDims10(pDS);
    int32_t plane_sz = d.D2 * d.D3;
    __ubuf__ uint32_t* ub_x = ub_ptr_off<uint32_t>(0U);
    __ubuf__ uint32_t* ub_y = ub_ptr_off<uint32_t>(8192U);
    __ubuf__ int32_t* ust = ub_ptr_off<int32_t>(16384U);
    __ubuf__ int32_t* usp = ub_ptr_off<int32_t>(16448U);
    __ubuf__ uint64_t* ub_m = ub_ptr_off<uint64_t>(16512U);
    copy_gm_to_ubuf(ust, const_cast<__gm__ int32_t*>(st), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(usp, const_cast<__gm__ int32_t*>(sp), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    copy_gm_to_ubuf(ub_x, const_cast<__gm__ uint32_t*>(x), 0, 1,
                    static_cast<uint16_t>((d.D1 * plane_sz) >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    uint32_t out_b = static_cast<uint32_t>(d.S1 * d.S2 * d.S3 * 4);
    int32_t base_span = (d.S1 - 1) * plane_sz + (d.S2 - 1) * d.D3 + d.S3;
    LsBitSet mask_set{};
    if (pb != 0ULL && base_span <= 504) {
        mask_set.stamp_3d(d.S1, plane_sz, pb);
    }

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    int32_t a[3] = {(ust[0] < 0) ? (ust[0] + d.D1) : ust[0],
                    (ust[1] < 0) ? (ust[1] + d.D2) : ust[1],
                    (ust[2] < 0) ? (ust[2] + d.D3) : ust[2]};
    int32_t step[3] = {usp[0], usp[1], usp[2]};
    bool unit_fast = (pb != 0ULL) && (base_span <= 504) &&
                     (((step[0] ^ 1) | (step[1] ^ 1) | (step[2] ^ 1)) == 0);
    if (__builtin_expect(unit_fast, 1) &&
        TryTinyVol3DFast(d, mask_set, ub_x, ub_y, ub_m, y, a, base_span, out_b)) {
        return;
    }
    TinyVol3DScalarFallback(d, ub_x, ub_y, y, a, step, out_b);
#else
    (void)x; (void)st; (void)sp; (void)y; (void)pDS; (void)pb;
#endif
}

struct Str2Dims
{
    int64_t D1, D2, D3, S1, S2, S3;
};

__aicore__ inline bool CanRunStr2Fast(const Str2Dims& d, const int32_t s[3], const int32_t t[3],
                                      int64_t span_e, int64_t row_gap_e, uint32_t out_n, __gm__ uint32_t* y)
{
    bool stepOk = (t[2] == 2) && (t[1] > 0) && (t[0] > 0);
    bool alOk = ((d.S3 & 3LL) == 0LL) && ((out_n & 7U) == 0U) &&
                ((reinterpret_cast<uint64_t>(y) & 31ULL) == 0ULL);
    bool b0Ok = (s[0] >= 0) && (static_cast<int64_t>(s[0]) + (d.S1 - 1) * t[0] < d.D1);
    bool b1Ok = (s[1] >= 0) && (static_cast<int64_t>(s[1]) + (d.S2 - 1) * t[1] < d.D2);
    bool b2Ok = (s[2] >= 0) && (static_cast<int64_t>(s[2]) + span_e <= d.D3);
    bool gapOk = (row_gap_e >= 0) && ((row_gap_e * 4) <= 0xFFFFFFFFLL);
    return stepOk && alOk && b0Ok && b1Ok && b2Ok && gapOk;
}

__aicore__ inline void RunStr2Fast(__gm__ const uint32_t* x, __gm__ uint32_t* y,
                                   __ubuf__ uint32_t* ub_in, __ubuf__ uint32_t* ub_out,
                                   const Str2Dims& d, const int32_t s[3], const int32_t t[3],
                                   int64_t span_e, int64_t row_gap_e, uint32_t out_n)
{
#if BS_HAS_AIV_INTRINSICS
    int64_t D23 = d.D2 * d.D3;
    int64_t rstride = d.S3 * 2;
    uint32_t span_b = static_cast<uint32_t>(span_e * 4);
    uint32_t gap_b = static_cast<uint32_t>(row_gap_e * 4);
    int64_t off0 = static_cast<int64_t>(s[0]) * D23 + static_cast<int64_t>(s[1]) * d.D3 + s[2];
    for (int64_t i = 0; i < d.S1; ++i) {
        copy_gm_to_ubuf_align_b32(
            ub_in + i * d.S2 * rstride,
            const_cast<__gm__ uint32_t*>(x) + off0 + i * static_cast<int64_t>(t[0]) * D23,
            0, static_cast<uint16_t>(d.S2), span_b, 0, 0, gap_b, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(d.S1 * d.S2 * rstride));
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vreducev2(ub_out, ub_in, ub_in, 1, 1, 1, 8, 0);
    set_mask_norm();
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(y, ub_out, 0, 1, static_cast<uint16_t>(out_n >> 3), 0, 0);
#else
    (void)x; (void)y; (void)ub_in; (void)ub_out; (void)d;
    (void)s; (void)t; (void)span_e; (void)row_gap_e; (void)out_n;
#endif
}

__aicore__ inline void RunScalarGridToGm(__gm__ const uint32_t* x, __ubuf__ uint32_t* ub_out,
                                         __gm__ uint32_t* y, int64_t D1, int64_t D2, int64_t D3,
                                         int32_t S2, int32_t S3, const int32_t s[3], const int32_t t[3],
                                         uint32_t out_n, bool aligned_store)
{
#if BS_HAS_AIV_INTRINSICS
    int64_t fs0 = ls_step_clamp_i32(s[0], t[0], static_cast<int32_t>(D1));
    int64_t fs1 = ls_step_clamp_i32(s[1], t[1], static_cast<int32_t>(D2));
    int64_t fs2 = ls_step_clamp_i32(s[2], t[2], static_cast<int32_t>(D3));
    int64_t D23 = D2 * D3;
    LsGrid3D cur{};
    cur.init(fs0, fs1, fs2, t[0], t[1], t[2], S2, S3);
    #pragma unroll(1)
    for (uint32_t d_i = 0U; d_i < out_n; ++d_i) {
        ub_out[d_i] = x[cur.p0 * D23 + cur.p1 * D3 + cur.p2];
        cur.next(fs1, fs2);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    if (aligned_store) {
        copy_ubuf_to_gm(y, ub_out, 0, 1, static_cast<uint16_t>(out_n >> 3), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(y, ub_out, 0, 1, out_n * 4U, 0, 0, 0, 0);
    }
#else
    (void)x; (void)ub_out; (void)y; (void)D1; (void)D2; (void)D3;
    (void)S2; (void)S3; (void)s; (void)t; (void)out_n; (void)aligned_store;
#endif
}

__aicore__ inline void k_ls39b_crop_str2_mix(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, uint64_t pD, uint64_t pS)
{
#if BS_HAS_AIV_INTRINSICS
    if (get_subblockid() != 0) {
        return;
    }
    __ubuf__ uint32_t* ub_out = ub_ptr_off<uint32_t>(0U);
    __ubuf__ uint32_t* ub_in = ub_ptr_off<uint32_t>(8192U);
    __ubuf__ int32_t* ust = ub_ptr_off<int32_t>(28672U);
    __ubuf__ int32_t* usp = ub_ptr_off<int32_t>(28736U);
    copy_gm_to_ubuf(ust, const_cast<__gm__ int32_t*>(st), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(usp, const_cast<__gm__ int32_t*>(sp), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    Str2Dims d{static_cast<int64_t>(pD & 0xFFFFFULL), static_cast<int64_t>((pD >> 20) & 0xFFFFFULL),
               static_cast<int64_t>((pD >> 40) & 0xFFFFFULL), static_cast<int64_t>(pS & 0xFFFFULL),
               static_cast<int64_t>((pS >> 16) & 0xFFFFULL), static_cast<int64_t>((pS >> 32) & 0xFFFFULL)};
    int64_t span_e = d.S3 * 2 - 1;
    uint32_t out_n = static_cast<uint32_t>(d.S1 * d.S2 * d.S3);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    int32_t s[3] = {(ust[0] < 0) ? (ust[0] + static_cast<int32_t>(d.D1)) : ust[0],
                    (ust[1] < 0) ? (ust[1] + static_cast<int32_t>(d.D2)) : ust[1],
                    (ust[2] < 0) ? (ust[2] + static_cast<int32_t>(d.D3)) : ust[2]};
    int32_t t[3] = {usp[0], usp[1], usp[2]};
    int64_t row_gap_e = static_cast<int64_t>(t[1]) * d.D3 - span_e;
    if (__builtin_expect(CanRunStr2Fast(d, s, t, span_e, row_gap_e, out_n, y), 1)) {
        RunStr2Fast(x, y, ub_in, ub_out, d, s, t, span_e, row_gap_e, out_n);
        return;
    }
    RunScalarGridToGm(x, ub_out, y, d.D1, d.D2, d.D3, static_cast<int32_t>(d.S2),
                      static_cast<int32_t>(d.S3), s, t, out_n, false);
#else
    (void)x; (void)st; (void)sp; (void)y; (void)pD; (void)pS;
#endif
}

__aicore__ inline void RunB2D64Fast(__gm__ const uint32_t* x, __gm__ uint32_t* y, uint32_t b,
                                    const MixDims10& d, const int32_t s[3])
{
#if BS_HAS_AIV_INTRINSICS
    int32_t D23 = d.D2 * 64;
    int32_t D123 = d.D1 * D23;
    int32_t S123 = d.S1 * d.S2 * d.S3;
    uint32_t n_rows = static_cast<uint32_t>(d.S1 * d.S2);
    __ubuf__ uint32_t* ub_out = ub_ptr_off<uint32_t>(0U);
    __ubuf__ uint32_t* ub_m32 = ub_ptr_off<uint32_t>(8192U);
    __ubuf__ uint32_t* ub_in = ub_ptr_off<uint32_t>(16384U);
    int64_t xbase = static_cast<int64_t>(b) * D123 + static_cast<int64_t>(s[0]) * D23 +
                    static_cast<int64_t>(s[1]) * 64;
    copy_gm_to_ubuf(ub_in, const_cast<__gm__ uint32_t*>(x) + xbase,
                    0, static_cast<uint16_t>(d.S1), static_cast<uint16_t>(d.S2 * 8),
                    static_cast<uint16_t>((d.D2 - d.S2) * 8), 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    uint64_t m64 = ((1ULL << static_cast<uint32_t>(d.S3)) - 1ULL) << static_cast<uint32_t>(s[2]);
    uint8_t mrep = static_cast<uint8_t>((n_rows * 2U + 63U) >> 6);
    DupMask64(ub_m32, m64, mrep);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(n_rows) * 64ULL);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vreducev2(ub_out, ub_in, ub_m32, 1, 1, 0, 8, 8);
    set_mask_norm();
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(y + static_cast<int64_t>(b) * S123, ub_out, 0, 1, static_cast<uint16_t>(S123 >> 3), 0, 0);
#else
    (void)x; (void)y; (void)b; (void)d; (void)s;
#endif
}

__aicore__ inline void k_ls39b_crop_b2_d64_mix(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, uint64_t pD, uint64_t pS)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t b = static_cast<uint32_t>(get_subblockid());
    __ubuf__ int32_t* ust = ub_ptr_off<int32_t>(12288U);
    __ubuf__ int32_t* usp = ub_ptr_off<int32_t>(12352U);
    copy_gm_to_ubuf(ust, const_cast<__gm__ int32_t*>(st), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(usp, const_cast<__gm__ int32_t*>(sp), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    MixDims10 d{static_cast<int32_t>(pD & 0x3FFULL), static_cast<int32_t>((pD >> 10) & 0x3FFULL), 64,
                static_cast<int32_t>(pS & 0x3FFULL), static_cast<int32_t>((pS >> 10) & 0x3FFULL),
                static_cast<int32_t>((pS >> 20) & 0x3FFULL)};
    uint32_t n_rows = static_cast<uint32_t>(d.S1 * d.S2);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    uint32_t mo = b * 3U;
    int32_t s[3] = {(ust[mo] < 0) ? (ust[mo] + d.D1) : ust[mo],
                    (ust[mo + 1U] < 0) ? (ust[mo + 1U] + d.D2) : ust[mo + 1U],
                    (ust[mo + 2U] < 0) ? (ust[mo + 2U] + 64) : ust[mo + 2U]};
    int32_t t[3] = {usp[mo], usp[mo + 1U], usp[mo + 2U]};
    bool stepOk = (((t[0] ^ 1) | (t[1] ^ 1) | (t[2] ^ 1)) == 0);
    bool bndOk = (s[0] >= 0) && (s[0] + d.S1 <= d.D1) && (s[1] >= 0) && (s[1] + d.S2 <= d.D2);
    bool fastOk = stepOk && bndOk && (s[2] >= 0) && (s[2] + d.S3 <= 64) &&
                  (d.S1 <= 255) && (n_rows * 256U <= 49152U);
    if (__builtin_expect(fastOk, 1)) {
        RunB2D64Fast(x, y, b, d, s);
        return;
    }
    int32_t S123 = d.S1 * d.S2 * d.S3;
    int32_t D123 = d.D1 * d.D2 * 64;
    RunScalarGridToGm(x + static_cast<int64_t>(b) * D123, ub_ptr_off<uint32_t>(0U),
                      y + static_cast<int64_t>(b) * S123, d.D1, d.D2, 64, d.S2, d.S3,
                      s, t, static_cast<uint32_t>(S123), true);
#else
    (void)x; (void)st; (void)sp; (void)y; (void)pD; (void)pS;
#endif
}

}  // namespace body_slice_detail

#endif  // BODY_SLICE_MIX_CROP_H_
