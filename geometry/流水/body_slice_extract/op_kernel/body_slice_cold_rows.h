/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BODY_SLICE_COLD_ROWS_H_
#define BODY_SLICE_COLD_ROWS_H_

#include "body_slice_common.h"

namespace body_slice_detail
{
__aicore__ inline int32_t norm_start_crop_cold(int32_t s, int32_t stp, int32_t dim)
{
    if (s < 0) {
        s += dim;
    }
    if (static_cast<uint32_t>(s) < static_cast<uint32_t>(dim)) {
        return s;
    }
    if (s < 0 && stp > 0) {
        if (stp == 1) {
            return 0;
        }
        while (s < 0) {
            s += stp;
        }
    } else if (s >= dim && stp < 0) {
        if (stp == -1) {
            return dim - 1;
        }
        while (s >= dim) {
            s += stp;
        }
    }
    return s;
}

struct CropBatchState
{
    int64_t cur_b, s0, s1, s2;
    int32_t t0, t1, t2;
};

struct BlkCoords4D
{
    int64_t b, i, j, k;
};

__aicore__ inline void RefreshCropBatch(__gm__ const int32_t* st, __gm__ const int32_t* sp,
                                        int64_t b, int64_t D1, int64_t D2, int64_t D3,
                                        CropBatchState& stt)
{
    if (b == stt.cur_b) {
        return;
    }
    stt.cur_b = b;
    int64_t bo = b * 3;
    stt.t0 = sp[bo];
    stt.t1 = sp[bo + 1];
    stt.t2 = sp[bo + 2];
    stt.s0 = norm_start_crop_cold(st[bo], stt.t0, static_cast<int32_t>(D1));
    stt.s1 = norm_start_crop_cold(st[bo + 1], stt.t1, static_cast<int32_t>(D2));
    stt.s2 = norm_start_crop_cold(st[bo + 2], stt.t2, static_cast<int32_t>(D3));
}

__aicore__ inline void Advance4DCoords(BlkCoords4D& c, int64_t S1, int64_t D2, int64_t D3)
{
    if (++c.k < D3) {
        return;
    }
    c.k = 0;
    if (++c.j < D2) {
        return;
    }
    c.j = 0;
    if (++c.i < S1) {
        return;
    }
    c.i = 0;
    ++c.b;
}

__aicore__ inline void EmitCropRowChunk(__gm__ const uint32_t* x, __gm__ uint32_t* y,
                                        int64_t r_off, int64_t y_off, int64_t k0, int64_t cnt,
                                        int32_t t2, int32_t is_f16)
{
#if BS_HAS_AIV_INTRINSICS
    if (is_f16 == 0) {
        __ubuf__ uint32_t* ub32 = ub_ptr_off<uint32_t>(0U);
        for (int64_t k = 0; k < cnt; ++k) {
            ub32[k] = x[r_off + (k0 + k) * t2];
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(y + y_off + k0, ub32, 0, 1, static_cast<uint32_t>(cnt * 4), 0, 0, 0, 0);
    } else {
        auto* x16 = reinterpret_cast<__gm__ const uint16_t*>(x);
        auto* y16 = reinterpret_cast<__gm__ uint16_t*>(y);
        __ubuf__ uint16_t* ub16 = ub_ptr_off<uint16_t>(0U);
        for (int64_t k = 0; k < cnt; ++k) {
            ub16[k] = x16[r_off + (k0 + k) * t2];
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b16(y16 + y_off + k0, ub16, 0, 1, static_cast<uint32_t>(cnt * 2), 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
#else
    (void)x; (void)y; (void)r_off; (void)y_off; (void)k0; (void)cnt; (void)t2; (void)is_f16;
#endif
}

__aicore__ inline void FillBlkRangeChunk(__gm__ const uint32_t* x, __gm__ const int32_t* st,
                                         __gm__ const int32_t* sp, int64_t D1, int64_t D2, int64_t D3,
                                         int64_t S1, int32_t is_f16, int64_t cnt,
                                         BlkCoords4D& c, CropBatchState& stt)
{
    int64_t D23 = D2 * D3;
    int64_t D123 = D1 * D23;
    auto* x16 = reinterpret_cast<__gm__ const uint16_t*>(x);
    __ubuf__ uint32_t* u32 = ub_ptr_off<uint32_t>(0U);
    __ubuf__ uint16_t* u16 = ub_ptr_off<uint16_t>(0U);
    #pragma unroll(1)
    for (int64_t m = 0; m < cnt; ++m) {
        RefreshCropBatch(st, sp, c.b, D1, D2, D3, stt);
        int64_t src = c.b * D123 + (stt.s0 + c.i * stt.t0) * D23 +
                      (stt.s1 + c.j * stt.t1) * D3 + (stt.s2 + c.k * stt.t2);
        if (is_f16 == 0) {
            u32[m] = x[src];
        } else {
            u16[m] = x16[src];
        }
        Advance4DCoords(c, S1, D2, D3);
    }
}

}  // namespace body_slice_detail

namespace ls39b_cold
{
template <int>
inline __aicore__ __attribute__((noinline)) void crop_fallback_planes(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, int64_t D1, int64_t D2, int64_t D3,
    int64_t S1, int64_t S2, int64_t S3, int32_t is_f16, uint32_t p0, uint32_t pn)
{
#if BS_HAS_AIV_INTRINSICS
    using namespace body_slice_detail;
    if (pn == 0U) {
        return;
    }
    int64_t D23 = D2 * D3;
    int64_t D123 = D1 * D23;
    int64_t kMax = is_f16 ? 4096LL : 2048LL;
    CropBatchState stt{-1, 0, 0, 0, 1, 1, 1};
    for (uint32_t dp = 0U; dp < pn; ++dp) {
        int64_t gp = static_cast<int64_t>(p0 + dp);
        int64_t b = SafeDivI64(gp, S1);
        int64_t i = gp - b * S1;
        RefreshCropBatch(st, sp, b, D1, D2, D3, stt);
        int64_t p_off = b * D123 + (stt.s0 + i * stt.t0) * D23;
        for (int64_t j = 0; j < S2; ++j) {
            int64_t r_off = p_off + (stt.s1 + j * stt.t1) * D3 + stt.s2;
            int64_t y_off = (gp * S2 + j) * S3;
            for (int64_t k0 = 0; k0 < S3; k0 += kMax) {
                int64_t cnt = (S3 - k0 > kMax) ? kMax : (S3 - k0);
                EmitCropRowChunk(x, y, r_off, y_off, k0, cnt, stt.t2, is_f16);
            }
        }
    }
#else
    (void)x; (void)st; (void)sp; (void)y; (void)D1; (void)D2; (void)D3;
    (void)S1; (void)S2; (void)S3; (void)is_f16; (void)p0; (void)pn;
#endif
}

template <int>
inline __aicore__ __attribute__((noinline)) void crop_fallback_blk_range(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, int64_t D1, int64_t D2, int64_t D3,
    int64_t S1, int32_t is_f16, uint32_t g0_blk, uint32_t gn_blk)
{
#if BS_HAS_AIV_INTRINSICS
    using namespace body_slice_detail;
    if (gn_blk == 0U) {
        return;
    }
    int64_t epb = is_f16 ? 16LL : 8LL;
    int64_t D23 = D2 * D3;
    int64_t bat_e = S1 * D23;
    int64_t e0 = static_cast<int64_t>(g0_blk) * epb;
    int64_t e1 = e0 + static_cast<int64_t>(gn_blk) * epb;
    int64_t kCh = is_f16 ? 4096LL : 2048LL;
    int64_t b0 = SafeDivI64(e0, bat_e);
    int64_t rem = e0 - b0 * bat_e;
    int64_t i0 = SafeDivI64(rem, D23);
    int64_t rem2 = rem - i0 * D23;
    int64_t j0 = SafeDivI64(rem2, D3);
    BlkCoords4D c{b0, i0, j0, rem2 - j0 * D3};
    CropBatchState stt{-1, 0, 0, 0, 1, 1, 1};
    #pragma unroll(1)
    for (int64_t pos = e0; pos < e1; pos += kCh) {
        int64_t cnt = (e1 - pos > kCh) ? kCh : (e1 - pos);
        FillBlkRangeChunk(x, st, sp, D1, D2, D3, S1, is_f16, cnt, c, stt);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(y + SafeDivI64(pos, epb) * 8, ub_ptr_off<uint32_t>(0U), 0, 1,
                        static_cast<uint16_t>(SafeDivI64(cnt, epb)), 0, 0);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
#else
    (void)x; (void)st; (void)sp; (void)y; (void)D1; (void)D2; (void)D3;
    (void)S1; (void)is_f16; (void)g0_blk; (void)gn_blk;
#endif
}

template <int>
inline __aicore__ __attribute__((noinline)) body_slice_detail::AxisBounds resolve_axis(
    int32_t rs, int32_t stp, int64_t D, int64_t S, int32_t pad_mode)
{
    using namespace body_slice_detail;
    AxisBounds res{0, static_cast<int64_t>(stp), 0, 0};
    if (S <= 0 || D <= 0 || stp == 0) {
        return res;
    }
    int64_t origin = (rs < 0) ? (static_cast<int64_t>(rs) + D) : static_cast<int64_t>(rs);
    bool fwd = (stp > 0);
    int64_t mag = fwd ? static_cast<int64_t>(stp) : -static_cast<int64_t>(stp);
    int64_t dist = fwd ? origin : (D - 1 - origin);
    if (pad_mode == 0) {
        if (dist < 0) {
            origin += SafeDivI64(-dist + mag - 1, mag) * static_cast<int64_t>(stp);
        } else if (dist >= D) {
            origin = fwd ? (D - 1) : 0;
        }
        res.eff_s = origin;
        res.vlo = 0;
        res.vcnt = S;
        return res;
    }
    res.eff_s = origin;
    if (dist >= D) {
        return res;
    }
    int64_t lo = (dist < 0) ? SafeDivI64(-dist + mag - 1, mag) : 0;
    int64_t hi = SafeDivI64(D - 1 - dist, mag);
    if (hi > S - 1) {
        hi = S - 1;
    }
    if (lo <= hi) {
        res.vlo = lo;
        res.vcnt = hi - lo + 1;
    }
    return res;
}

template <int>
inline __aicore__ __attribute__((noinline)) void fill_u32_range(
    __gm__ uint32_t* y_u32, uint32_t pad_u32, uint32_t n_u32)
{
#if BS_HAS_AIV_INTRINSICS
    using namespace body_slice_detail;
    __ubuf__ uint32_t* ub = ub_ptr_off<uint32_t>(0U);
    uint32_t chunk_u32 = (n_u32 < 8192U) ? n_u32 : 8192U;
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(ub, pad_u32, static_cast<uint8_t>((chunk_u32 * 4U + 255U) >> 8), 1, 1, 8, 0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    uint32_t pos = 0U;
    while (pos < n_u32) {
        uint32_t cur = (n_u32 - pos > chunk_u32) ? chunk_u32 : (n_u32 - pos);
        emit_gm_u32(y_u32 + pos, ub, cur * 4U);
        pos += cur;
    }
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
#else
    (void)y_u32; (void)pad_u32; (void)n_u32;
#endif
}

}  // namespace ls39b_cold

#endif  // BODY_SLICE_COLD_ROWS_H_
