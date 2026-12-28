/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BODY_SLICE_MIX_TINY_H_
#define BODY_SLICE_MIX_TINY_H_

#include "body_slice_common.h"

namespace body_slice_detail
{
struct MixDims10
{
    int32_t D1, D2, D3, S1, S2, S3;
};

__aicore__ inline MixDims10 UnpackMixDims10(uint64_t pDS)
{
    MixDims10 d{};
    d.D1 = static_cast<int32_t>(pDS & 0x3FFULL);
    d.D2 = static_cast<int32_t>((pDS >> 10) & 0x3FFULL);
    d.D3 = static_cast<int32_t>((pDS >> 20) & 0x3FFULL);
    d.S1 = static_cast<int32_t>((pDS >> 30) & 0x3FFULL);
    d.S2 = static_cast<int32_t>((pDS >> 40) & 0x3FFULL);
    d.S3 = static_cast<int32_t>((pDS >> 50) & 0x3FFULL);
    return d;
}

__aicore__ inline bool IsInside3D(int32_t a0, int32_t a1, int32_t a2, int32_t D1, int32_t D2, int32_t D3)
{
    bool ok01 = (static_cast<uint32_t>(a0) < static_cast<uint32_t>(D1)) &&
                (static_cast<uint32_t>(a1) < static_cast<uint32_t>(D2));
    return ok01 && (static_cast<uint32_t>(a2) < static_cast<uint32_t>(D3));
}

__aicore__ inline void PadOobScalarFill(__gm__ const uint32_t* x, __ubuf__ uint32_t* ub_x,
                                        const MixDims10& d, const int32_t a[3], const int32_t step[3],
                                        uint32_t out_n)
{
    int64_t stride_p = static_cast<int64_t>(d.D2) * d.D3;
    LsGrid3D cur{};
    cur.init(a[0], a[1], a[2], step[0], step[1], step[2], d.S2, d.S3);
    #pragma unroll(1)
    for (uint32_t widx = 0U; widx < out_n; ++widx) {
        bool in01 = (static_cast<uint64_t>(cur.p0) < static_cast<uint64_t>(d.D1)) &&
                    (static_cast<uint64_t>(cur.p1) < static_cast<uint64_t>(d.D2));
        if (in01 && static_cast<uint64_t>(cur.p2) < static_cast<uint64_t>(d.D3)) {
            ub_x[widx] = x[cur.p0 * stride_p + cur.p1 * d.D3 + cur.p2];
        }
        cur.next(a[1], a[2]);
    }
}

__aicore__ inline void k_ls39b_pad_oob_mix(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, uint64_t pDS, uint64_t pPad)
{
#if BS_HAS_AIV_INTRINSICS
    if (get_subblockid() != 0) {
        return;
    }
    __ubuf__ uint32_t* ub_x = ub_ptr_off<uint32_t>(0U);
    __ubuf__ int32_t* ust = ub_ptr_off<int32_t>(16384U);
    __ubuf__ int32_t* usp = ub_ptr_off<int32_t>(16448U);
    copy_gm_to_ubuf(ust, const_cast<__gm__ int32_t*>(st), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(usp, const_cast<__gm__ int32_t*>(sp), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    MixDims10 d = UnpackMixDims10(pDS);
    uint32_t out_n = static_cast<uint32_t>(d.S1 * d.S2 * d.S3);
    uint16_t ob = static_cast<uint16_t>(out_n >> 3);
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(ub_x, static_cast<uint32_t>(pPad >> 32), static_cast<uint8_t>((out_n + 63U) >> 6), 1, 1, 8, 0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(y, ub_x, 0, 1, ob, 0, 0);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    int32_t a[3] = {(ust[0] < 0) ? (ust[0] + d.D1) : ust[0],
                    (ust[1] < 0) ? (ust[1] + d.D2) : ust[1],
                    (ust[2] < 0) ? (ust[2] + d.D3) : ust[2]};
    int32_t step[3] = {usp[0], usp[1], usp[2]};
    bool empty_box = ls_axis_disjoint(a[0], step[0], d.S1, d.D1) ||
                     ls_axis_disjoint(a[1], step[1], d.S2, d.D2) ||
                     ls_axis_disjoint(a[2], step[2], d.S3, d.D3);
    if (__builtin_expect(empty_box, 1)) {
        return;
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    PadOobScalarFill(x, ub_x, d, a, step, out_n);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(y, ub_x, 0, 1, ob, 0, 0);
#else
    (void)x; (void)st; (void)sp; (void)y; (void)pDS; (void)pPad;
#endif
}

__aicore__ inline bool ResolveTinyS1Origin(__ubuf__ const int32_t* ust, __ubuf__ const int32_t* usp,
                                           const MixDims10& d, uint64_t pPad, int32_t& pos)
{
    int32_t a0 = ls_fix_neg_origin(ust[0], d.D1);
    int32_t a1 = ls_fix_neg_origin(ust[1], d.D2);
    int32_t a2 = ls_fix_neg_origin(ust[2], d.D3);
    bool inside = IsInside3D(a0, a1, a2, d.D1, d.D2, d.D3);
    if (__builtin_expect(!inside && ((pPad & 1ULL) == 0ULL), 0)) {
        a0 = ls_step_clamp_i32(a0, usp[0], d.D1);
        a1 = ls_step_clamp_i32(a1, usp[1], d.D2);
        a2 = ls_step_clamp_i32(a2, usp[2], d.D3);
        inside = IsInside3D(a0, a1, a2, d.D1, d.D2, d.D3);
    }
    pos = a0 * (d.D2 * d.D3) + a1 * d.D3 + a2;
    return inside;
}

__aicore__ inline void k_ls39b_tiny_s1_mix(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, uint64_t pDS, uint64_t pPad)
{
#if BS_HAS_AIV_INTRINSICS
    if (get_subblockid() != 0) {
        return;
    }
    MixDims10 d = UnpackMixDims10(pDS);
    __ubuf__ uint32_t* ub_x = ub_ptr_off<uint32_t>(0U);
    __ubuf__ uint32_t* ub_y = ub_ptr_off<uint32_t>(8192U);
    __ubuf__ int32_t* ust = ub_ptr_off<int32_t>(16384U);
    __ubuf__ int32_t* usp = ub_ptr_off<int32_t>(16448U);
    copy_gm_to_ubuf(ust, const_cast<__gm__ int32_t*>(st), 0, 1, 1, 0, 0);
    if ((pPad & 1ULL) == 0ULL) {
        copy_gm_to_ubuf(usp, const_cast<__gm__ int32_t*>(sp), 0, 1, 1, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    copy_gm_to_ubuf(ub_x, const_cast<__gm__ uint32_t*>(x), 0, 1,
                    static_cast<uint16_t>((d.D1 * d.D2 * d.D3) >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    int32_t pos = 0;
    bool inside = ResolveTinyS1Origin(ust, usp, d, pPad, pos);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    if (__builtin_expect(inside && ((pos & 7) == 0), 1)) {
        copy_ubuf_to_gm_align_b32(y, ub_x + pos, 0, 1, 4, 0, 0, 0, 0);
        return;
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    ub_y[0] = inside ? ub_x[pos] : static_cast<uint32_t>(pPad >> 32);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(y, ub_y, 0, 1, 4, 0, 0, 0, 0);
#else
    (void)x; (void)st; (void)sp; (void)y; (void)pDS; (void)pPad;
#endif
}

__aicore__ inline void GatherTiny1DAxis(__ubuf__ const uint32_t* ub_x, __ubuf__ uint32_t* ub_y,
                                        const MixDims10& d, int32_t a0, int32_t d0, int32_t yz_off,
                                        bool valid_yz, uint32_t pad_bits)
{
    int32_t plane_sz = d.D2 * d.D3;
    int32_t tail0 = a0 + (d.S1 - 1) * d0;
    bool all_in = valid_yz && (static_cast<uint32_t>(a0) < static_cast<uint32_t>(d.D1)) &&
                  (static_cast<uint32_t>(tail0) < static_cast<uint32_t>(d.D1));
    if (__builtin_expect(all_in, 1)) {
        int32_t cur = a0 * plane_sz + yz_off;
        int32_t inc = d0 * plane_sz;
        for (int32_t i = 0; i < d.S1; ++i, cur += inc) {
            ub_y[i] = ub_x[cur];
        }
        return;
    }
    for (int32_t i = 0; i < d.S1; ++i) {
        int32_t r = a0 + i * d0;
        bool ok = valid_yz && (static_cast<uint32_t>(r) < static_cast<uint32_t>(d.D1));
        ub_y[i] = ok ? ub_x[r * plane_sz + yz_off] : pad_bits;
    }
}

__aicore__ inline void k_ls39b_tiny_1d_mix(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, uint64_t pDS, uint64_t pPad)
{
#if BS_HAS_AIV_INTRINSICS
    if (get_subblockid() != 0) {
        return;
    }
    __ubuf__ uint32_t* ub_x = ub_ptr_off<uint32_t>(0U);
    __ubuf__ uint32_t* ub_y = ub_ptr_off<uint32_t>(8192U);
    __ubuf__ int32_t* ust = ub_ptr_off<int32_t>(16384U);
    __ubuf__ int32_t* usp = ub_ptr_off<int32_t>(16448U);
    MixDims10 d = UnpackMixDims10(pDS);

    copy_gm_to_ubuf(ust, const_cast<__gm__ int32_t*>(st), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(usp, const_cast<__gm__ int32_t*>(sp), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    copy_gm_to_ubuf(ub_x, const_cast<__gm__ uint32_t*>(x), 0, 1,
                    static_cast<uint16_t>((d.D1 * d.D2 * d.D3) >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    int32_t a0 = ls_fix_neg_origin(ust[0], d.D1);
    int32_t a1 = ls_fix_neg_origin(ust[1], d.D2);
    int32_t a2 = ls_fix_neg_origin(ust[2], d.D3);
    int32_t d0 = usp[0];
    if (__builtin_expect(((pPad & 1ULL) == 0ULL) && !IsInside3D(a0, a1, a2, d.D1, d.D2, d.D3), 0)) {
        a0 = ls_step_clamp_i32(a0, d0, d.D1);
        a1 = ls_step_clamp_i32(a1, usp[1], d.D2);
        a2 = ls_step_clamp_i32(a2, usp[2], d.D3);
    }
    bool valid_yz = (static_cast<uint32_t>(a1) < static_cast<uint32_t>(d.D2)) &&
                    (static_cast<uint32_t>(a2) < static_cast<uint32_t>(d.D3));
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    GatherTiny1DAxis(ub_x, ub_y, d, a0, d0, a1 * d.D3 + a2, valid_yz, static_cast<uint32_t>(pPad >> 32));
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(y, ub_y, 0, 1, static_cast<uint32_t>(d.S1 * 4), 0, 0, 0, 0);
#else
    (void)x; (void)st; (void)sp; (void)y; (void)pDS; (void)pPad;
#endif
}

}  // namespace body_slice_detail

#endif  // BODY_SLICE_MIX_TINY_H_
