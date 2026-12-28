/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BODY_SLICE_COLD_UNIV_H_
#define BODY_SLICE_COLD_UNIV_H_

#include "body_slice_common.h"

namespace body_slice_detail
{
__aicore__ inline void EmitPadRowChunk(__gm__ uint32_t* y32, int64_t y_off, int64_t cnt,
                                       uint32_t cb, uint32_t pad_u32, int32_t is_f16)
{
#if BS_HAS_AIV_INTRINSICS
    if (is_f16 == 0) {
        __ubuf__ uint32_t* uo32 = ub_ptr_off<uint32_t>(0U);
        for (int64_t k = 0; k < cnt; ++k) {
            uo32[k] = pad_u32;
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        emit_gm_u32(y32 + y_off, uo32, cb);
    } else {
        auto* y16 = reinterpret_cast<__gm__ uint16_t*>(y32);
        __ubuf__ uint16_t* uo16 = ub_ptr_off<uint16_t>(0U);
        uint16_t pad_u16 = static_cast<uint16_t>(pad_u32 & 0xFFFFU);
        for (int64_t k = 0; k < cnt; ++k) {
            uo16[k] = pad_u16;
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        emit_gm_u16(y16 + y_off, uo16, cb);
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
#else
    (void)y32; (void)y_off; (void)cnt; (void)cb; (void)pad_u32; (void)is_f16;
#endif
}

__aicore__ inline void EmitContigRowChunk(__gm__ const uint32_t* x32, __gm__ uint32_t* y32,
                                          int64_t so, int64_t y_off, uint32_t cb, int32_t is_f16)
{
#if BS_HAS_AIV_INTRINSICS
    if (is_f16 == 0) {
        __ubuf__ uint32_t* uo32 = ub_ptr_off<uint32_t>(0U);
        if (((so & 7LL) == 0LL) && ((cb & 31U) == 0U)) {
            copy_gm_to_ubuf(uo32, const_cast<__gm__ uint32_t*>(x32) + so,
                            0, 1, static_cast<uint16_t>(cb >> 5), 0, 0);
        } else {
            copy_gm_to_ubuf_align_b32(uo32, const_cast<__gm__ uint32_t*>(x32) + so, 0, 1, cb, 0, 0, 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        emit_gm_u32(y32 + y_off, uo32, cb);
    } else {
        auto* x16 = reinterpret_cast<__gm__ const uint16_t*>(x32);
        auto* y16 = reinterpret_cast<__gm__ uint16_t*>(y32);
        __ubuf__ uint16_t* uo16 = ub_ptr_off<uint16_t>(0U);
        if (((so & 15LL) == 0LL) && ((cb & 31U) == 0U)) {
            copy_gm_to_ubuf(uo16, const_cast<__gm__ uint16_t*>(x16) + so,
                            0, 1, static_cast<uint16_t>(cb >> 5), 0, 0);
        } else {
            copy_gm_to_ubuf_align_b16(uo16, const_cast<__gm__ uint16_t*>(x16) + so, 0, 1, cb, 0, 0, 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        emit_gm_u16(y16 + y_off, uo16, cb);
    }
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
#else
    (void)x32; (void)y32; (void)so; (void)y_off; (void)cb; (void)is_f16;
#endif
}

__aicore__ inline void GatherRowFromUb(const AxisBounds& a2, int64_t k0, int64_t cnt,
                                       int64_t mn, uint32_t pad_u32, int32_t is_f16)
{
    int64_t vhi = a2.vlo + a2.vcnt;
    if (is_f16 == 0) {
        __ubuf__ uint32_t* uo32 = ub_ptr_off<uint32_t>(0U);
        __ubuf__ uint32_t* ut32 = ub_ptr_off<uint32_t>(16384U);
        for (int64_t k = 0; k < cnt; ++k) {
            int64_t gk = k0 + k;
            bool oob = (gk < a2.vlo) || (gk >= vhi);
            uo32[k] = oob ? pad_u32 : ut32[a2.eff_s + gk * a2.step - mn];
        }
    } else {
        __ubuf__ uint16_t* uo16 = ub_ptr_off<uint16_t>(0U);
        __ubuf__ uint16_t* ut16 = ub_ptr_off<uint16_t>(16384U);
        uint16_t pad_u16 = static_cast<uint16_t>(pad_u32 & 0xFFFFU);
        for (int64_t k = 0; k < cnt; ++k) {
            int64_t gk = k0 + k;
            bool oob = (gk < a2.vlo) || (gk >= vhi);
            uo16[k] = oob ? pad_u16 : ut16[a2.eff_s + gk * a2.step - mn];
        }
    }
}

__aicore__ inline void GatherRowFromGm(__gm__ const uint32_t* x32, int64_t row_src,
                                       const AxisBounds& a2, int64_t k0, int64_t cnt,
                                       uint32_t pad_u32, int32_t is_f16)
{
    int64_t vhi = a2.vlo + a2.vcnt;
    if (is_f16 == 0) {
        __ubuf__ uint32_t* uo32 = ub_ptr_off<uint32_t>(0U);
        for (int64_t k = 0; k < cnt; ++k) {
            int64_t gk = k0 + k;
            bool oob = (gk < a2.vlo) || (gk >= vhi);
            uo32[k] = oob ? pad_u32 : x32[row_src + a2.eff_s + gk * a2.step];
        }
    } else {
        auto* x16 = reinterpret_cast<__gm__ const uint16_t*>(x32);
        __ubuf__ uint16_t* uo16 = ub_ptr_off<uint16_t>(0U);
        uint16_t pad_u16 = static_cast<uint16_t>(pad_u32 & 0xFFFFU);
        for (int64_t k = 0; k < cnt; ++k) {
            int64_t gk = k0 + k;
            bool oob = (gk < a2.vlo) || (gk >= vhi);
            uo16[k] = oob ? pad_u16 : x16[row_src + a2.eff_s + gk * a2.step];
        }
    }
}

__aicore__ inline void EmitGatherRowChunk(__gm__ const uint32_t* x32, __gm__ uint32_t* y32,
                                          int64_t row_src, int64_t y_off, const AxisBounds& a2,
                                          int64_t k0, int64_t cnt, uint32_t cb, uint32_t pad_u32,
                                          int32_t is_f16)
{
#if BS_HAS_AIV_INTRINSICS
    int64_t eb = is_f16 ? 2LL : 4LL;
    int64_t kMaxTmp = is_f16 ? 16384LL : 8192LL;
    int64_t lk = (k0 > a2.vlo) ? k0 : a2.vlo;
    int64_t hk = (k0 + cnt < a2.vlo + a2.vcnt) ? (k0 + cnt - 1) : (a2.vlo + a2.vcnt - 1);
    int64_t i1 = a2.eff_s + lk * a2.step;
    int64_t i2 = a2.eff_s + hk * a2.step;
    int64_t mn = (i1 < i2) ? i1 : i2;
    int64_t mx = (i1 > i2) ? i1 : i2;
    int64_t sp_e = mx - mn + 1;
    if (sp_e > 0 && sp_e <= kMaxTmp) {
        uint32_t sb = static_cast<uint32_t>(sp_e * eb);
        if (is_f16 == 0) {
            copy_gm_to_ubuf_align_b32(ub_ptr_off<uint32_t>(16384U),
                                      const_cast<__gm__ uint32_t*>(x32) + row_src + mn, 0, 1, sb, 0, 0, 0, 0);
        } else {
            auto* x16 = reinterpret_cast<__gm__ const uint16_t*>(x32);
            copy_gm_to_ubuf_align_b16(ub_ptr_off<uint16_t>(16384U),
                                      const_cast<__gm__ uint16_t*>(x16) + row_src + mn, 0, 1, sb, 0, 0, 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        GatherRowFromUb(a2, k0, cnt, mn, pad_u32, is_f16);
    } else {
        GatherRowFromGm(x32, row_src, a2, k0, cnt, pad_u32, is_f16);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    if (is_f16 == 0) {
        emit_gm_u32(y32 + y_off, ub_ptr_off<uint32_t>(0U), cb);
    } else {
        emit_gm_u16(reinterpret_cast<__gm__ uint16_t*>(y32) + y_off, ub_ptr_off<uint16_t>(0U), cb);
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
#else
    (void)x32; (void)y32; (void)row_src; (void)y_off; (void)a2;
    (void)k0; (void)cnt; (void)cb; (void)pad_u32; (void)is_f16;
#endif
}

__aicore__ inline void EmitUniversalRow(__gm__ const uint32_t* x32, __gm__ uint32_t* y32,
                                        int64_t row_src, int64_t y_row, int64_t S3,
                                        const AxisBounds& a2, bool row_ok,
                                        uint32_t pad_u32, int32_t is_f16)
{
    int64_t eb = is_f16 ? 2LL : 4LL;
    int64_t kMaxChunk = is_f16 ? 4096LL : 2048LL;
    int64_t vhi = a2.vlo + a2.vcnt;
    for (int64_t k0 = 0; k0 < S3; k0 += kMaxChunk) {
        int64_t cnt = (S3 - k0 > kMaxChunk) ? kMaxChunk : (S3 - k0);
        uint32_t cb = static_cast<uint32_t>(cnt * eb);
        bool outSpan = (a2.vcnt == 0) || (k0 + cnt <= a2.vlo) || (k0 >= vhi);
        if (!row_ok || outSpan) {
            EmitPadRowChunk(y32, y_row + k0, cnt, cb, pad_u32, is_f16);
        } else if (a2.step == 1 && k0 >= a2.vlo && k0 + cnt <= vhi) {
            EmitContigRowChunk(x32, y32, row_src + a2.eff_s + k0, y_row + k0, cb, is_f16);
        } else {
            EmitGatherRowChunk(x32, y32, row_src, y_row + k0, a2, k0, cnt, cb, pad_u32, is_f16);
        }
    }
}

}  // namespace body_slice_detail

namespace ls39b_cold
{
template <int>
inline __aicore__ __attribute__((noinline)) void universal_rows_any(
    __gm__ const uint32_t* x32, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y32, int64_t D1, int64_t D2, int64_t D3,
    int64_t S1, int64_t S2, int64_t S3, int32_t flags, uint32_t pad_u32,
    int64_t row_beg, int64_t row_cnt)
{
#if BS_HAS_AIV_INTRINSICS
    using namespace body_slice_detail;
    if (row_cnt <= 0) {
        return;
    }
    int32_t pad_mode = flags & 1;
    int32_t is_f16 = (flags >> 1) & 1;
    int64_t D23 = D2 * D3;
    int64_t D123 = D1 * D23;
    int64_t S12 = S1 * S2;
    int64_t cur_b = -1;
    AxisBounds a0{};
    AxisBounds a1{};
    AxisBounds a2{};
    for (int64_t r = 0; r < row_cnt; ++r) {
        int64_t gr = row_beg + r;
        int64_t b = SafeDivI64(gr, S12);
        int64_t rem = gr - b * S12;
        int64_t i = SafeDivI64(rem, S2);
        int64_t j = rem - i * S2;
        if (b != cur_b) {
            cur_b = b;
            int64_t bo = b * 3;
            a0 = resolve_axis<0>(st[bo], sp[bo], D1, S1, pad_mode);
            a1 = resolve_axis<0>(st[bo + 1], sp[bo + 1], D2, S2, pad_mode);
            a2 = resolve_axis<0>(st[bo + 2], sp[bo + 2], D3, S3, pad_mode);
        }
        bool okI = (i >= a0.vlo) && (i < a0.vlo + a0.vcnt);
        bool row_ok = okI && (j >= a1.vlo) && (j < a1.vlo + a1.vcnt);
        int64_t row_src = row_ok
            ? (b * D123 + (a0.eff_s + i * a0.step) * D23 + (a1.eff_s + j * a1.step) * D3)
            : 0LL;
        EmitUniversalRow(x32, y32, row_src, gr * S3, S3, a2, row_ok, pad_u32, is_f16);
    }
#else
    (void)x32; (void)st; (void)sp; (void)y32; (void)D1; (void)D2; (void)D3;
    (void)S1; (void)S2; (void)S3; (void)flags; (void)pad_u32; (void)row_beg; (void)row_cnt;
#endif
}

}  // namespace ls39b_cold

#endif  // BODY_SLICE_COLD_UNIV_H_
