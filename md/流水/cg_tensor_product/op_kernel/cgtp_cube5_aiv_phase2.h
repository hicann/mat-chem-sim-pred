/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CGTP_CUBE5_AIV_PHASE2_H_
#define CGTP_CUBE5_AIV_PHASE2_H_

#include "cgtp_common.h"

namespace cgtp_v4_ns {

#ifdef __DAV_C220_VEC__

struct ScalePlan {
    float sa;
    float sb;
    float sw;
    bool  cube_ok;
    bool  sq_ok;
};

__aicore__ inline bool scale_exps_ok(int32_t ka, int32_t kb, int32_t kw, int32_t ew) {
    const int32_t we = ew + kw;
    return (we >= -4 && we <= 12) && (ka >= -60 && ka <= 60) && (kb >= -60 && kb <= 60);
}

__aicore__ inline bool try_fallback_scale_exps(
    int32_t ea, int32_t eb, int32_t ew, int32_t& ka, int32_t& kb, int32_t& kw)
{
    const int32_t tot = ea + eb + ew;
    if (tot < -10 || tot > 24) {
        return false;
    }
    int32_t tgt_w = 6;
    if (tot - tgt_w < 0) tgt_w = tot;
    if (tot - tgt_w > 12) tgt_w = tot - 12;
    kw = tgt_w - ew;
    const int32_t rem = -kw;
    ka = rem / 2;
    kb = rem - ka;
    const int32_t ab_e = (ea + ka) + (eb + kb);
    const int32_t w_e  = ew + kw;
    return (ab_e >= -2 && ab_e <= 13) && (w_e >= -4 && w_e <= 13);
}

__aicore__ inline ScalePlan select_balanced_scales(float max_a, float max_b, float max_w) {
    ScalePlan pl;
    const bool upper_ok = (max_a < 1.0e7f && max_b < 1.0e7f && max_w < 1.0e7f);
    const bool lower_ok = (max_a > 1.0e-7f && max_b > 1.0e-7f && max_w > 1.0e-7f);
    pl.sq_ok = upper_ok && lower_ok;
    if (max_a == 0.0f || max_b == 0.0f || max_w == 0.0f) {
        pl.sa = 1.0f; pl.sb = 1.0f; pl.sw = 1.0f; pl.cube_ok = true;
        return pl;
    }
    const int32_t ea = f32_exponent(max_a);
    const int32_t eb = f32_exponent(max_b);
    const int32_t ew = f32_exponent(max_w);

    int32_t ka = 5 - ea;
    int32_t kb = 4 - eb;
    int32_t kw = -(ka + kb);
    bool ok = scale_exps_ok(ka, kb, kw, ew);
    if (!ok) {
        ka = 4 - ea;
        kb = 3 - eb;
        kw = -(ka + kb);
        ok = scale_exps_ok(ka, kb, kw, ew);
    }
    if (!ok) {
        ok = try_fallback_scale_exps(ea, eb, ew, ka, kb, kw);
    }
    pl.sa = pow2_clamped(ka);
    pl.sb = pow2_clamped(kb);
    pl.sw = pow2_clamped(kw);
    pl.cube_ok = ok;
    return pl;
}

static __aicore__ __attribute__((always_inline)) inline void aiv_store_b_planes(
    const CubeSlotPtrs& sp, int32_t K16, int32_t W16,
    __ubuf__ int32_t* meta_ub, __ubuf__ float* w_nrm,
    __ubuf__ half* b_hi, __ubuf__ half* b_lo, __ubuf__ half* b_2)
{
    pipe_sync<PIPE_V, PIPE_MTE3, EVENT_ID2>();
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
    copy_ubuf_to_gm(sp.meta,  meta_ub, 0, 1, 1, 0, 0);
    copy_ubuf_to_gm(sp.wnorm, w_nrm,   0, 1, 8, 0, 0);
    if (K16 == 64) {
        const uint16_t blks = static_cast<uint16_t>((W16 * 64) >> 4);
        copy_ubuf_to_gm(sp.b_hi, b_hi, 0, 1, blks, 0, 0);
        copy_ubuf_to_gm(sp.b_lo, b_lo, 0, 1, blks, 0, 0);
        copy_ubuf_to_gm(sp.b_2,  b_2,  0, 1, blks, 0, 0);
    } else {
        const uint16_t len_b = static_cast<uint16_t>(K16 >> 4);
        const uint16_t s_gap = static_cast<uint16_t>(4 - len_b);
        copy_ubuf_to_gm(sp.b_hi, b_hi, 0, static_cast<uint16_t>(W16), len_b, s_gap, 0);
        copy_ubuf_to_gm(sp.b_lo, b_lo, 0, static_cast<uint16_t>(W16), len_b, s_gap, 0);
        copy_ubuf_to_gm(sp.b_2,  b_2,  0, static_cast<uint16_t>(W16), len_b, s_gap, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void aiv_quantize_and_store_b(
    const CubeSlotPtrs& sp, int32_t K16, int32_t W16, float sw_v,
    __ubuf__ int32_t* meta_ub, __ubuf__ float* w_nrm, __ubuf__ float* w_hi, __ubuf__ float* w_comp)
{
    __ubuf__ float* sw_hi  = ub_ptr<float>(103424ULL);
    __ubuf__ float* sw_cmp = ub_ptr<float>(120064ULL);
    __ubuf__ float* resid  = ub_ptr<float>(136448ULL);
    __ubuf__ half*  b_hi   = ub_ptr<half>(153088ULL);
    __ubuf__ half*  b_lo   = ub_ptr<half>(161280ULL);
    __ubuf__ half*  b_2    = ub_ptr<half>(174080ULL);
    const uint8_t wrep = static_cast<uint8_t>(W16);

    vec_muls(sw_hi,  w_hi,   sw_v, wrep);
    vec_muls(sw_cmp, w_comp, sw_v, wrep);
    vec_fence();
    vec_f32_to_f16(b_hi, sw_hi, wrep);
    vec_fence();
    vec_f16_to_f32(resid, b_hi, wrep);
    vec_fence();
    vec_sub(resid, sw_hi, resid, wrep);
    vec_fence();
    vec_add(resid, resid, sw_cmp, wrep);
    vec_fence();
    vec_f32_to_f16(b_lo, resid, wrep);
    vec_fence();
    vec_f16_to_f32(sw_hi, b_lo, wrep);
    vec_fence();
    vec_sub(resid, resid, sw_hi, wrep);
    vec_fence();
    vec_f32_to_f16(b_2, resid, wrep);
    aiv_store_b_planes(sp, K16, W16, meta_ub, w_nrm, b_hi, b_lo, b_2);
}

static __aicore__ __attribute__((always_inline)) inline void aiv_write_scale_meta(
    __ubuf__ int32_t* meta_ub, const ScalePlan& sc, int32_t fast_rescue_ok)
{
    meta_ub[0] = sc.cube_ok ? 0 : 1;
    meta_ub[1] = static_cast<int32_t>(f32_bits(sc.sa));
    meta_ub[2] = static_cast<int32_t>(f32_bits(sc.sb));
    meta_ub[3] = static_cast<int32_t>(f32_bits(sc.sw));
    meta_ub[4] = sc.sq_ok ? 1 : 0;
    meta_ub[5] = fast_rescue_ok;
    meta_ub[6] = 0;
    meta_ub[7] = 0;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
}

static __aicore__ __attribute__((always_inline)) inline void aiv_extract_stage_w_max(
    const CubeSlotPtrs& sp, int32_t W16, __ubuf__ float* stg,
    __ubuf__ float* w_hi, __ubuf__ float* w_comp, __ubuf__ float* resid, __ubuf__ float* mx_buf)
{
    dma_load<false>(stg, sp.stage_w, W16 * 256);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    const uint8_t wrep = static_cast<uint8_t>(W16);
    set_vector_mask(-1ULL, -1ULL);
    vadds(w_hi,   stg,      0.0f, wrep, 1, 1, 8, 32);
    vadds(w_comp, stg + 64, 0.0f, wrep, 1, 1, 8, 32);
    vec_fence();
    vec_abs(resid, w_hi, wrep);
    vec_fence();
    for (int32_t half_w = W16 >> 1; half_w >= 1; half_w >>= 1) {
        vec_max(resid, resid, resid + half_w * 64, static_cast<uint8_t>(half_w));
        vec_fence();
    }
    vec_max_val(mx_buf, resid);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
}

static __aicore__ __attribute__((always_inline)) inline void aiv_phase2_quantize_b(
    const GemmDesc& d, const CubeSlotPtrs& sp, int32_t K16, int32_t W16, bool paths_valid)
{
    __ubuf__ int32_t* meta_ub = ub_ptr<int32_t>(4096ULL);
    if (!paths_valid) {
        for (int32_t i = 0; i < 8; ++i) meta_ub[i] = 1;
        pipe_sync<PIPE_S, PIPE_MTE3, EVENT_ID0>();
        copy_ubuf_to_gm(sp.meta, meta_ub, 0, 1, 1, 0, 0);
        return;
    }

    __ubuf__ float* stg    = ub_ptr<float>(4352ULL);
    __ubuf__ float* w_hi   = ub_ptr<float>(70144ULL);
    __ubuf__ float* w_comp = ub_ptr<float>(86784ULL);
    __ubuf__ float* resid  = ub_ptr<float>(136448ULL);
    __ubuf__ float* w_nrm  = ub_ptr<float>(169472ULL);
    __ubuf__ float* mx_buf = ub_ptr<float>(173824ULL);

    aiv_extract_stage_w_max(sp, W16, stg, w_hi, w_comp, resid, mx_buf);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    int32_t fast_rescue_ok = 1;
    const __ubuf__ int32_t* stg_i = ub_cptr<int32_t>(stg);
    for (int32_t o = 0; o < d.width; ++o) {
        w_nrm[o] = stg[o * 256 + 128];
        if (stg_i[o * 256 + 130] < 0) fast_rescue_ok = 0;
    }

    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    const ScalePlan sc = select_balanced_scales(mx_buf[8], mx_buf[16], mx_buf[0]);
    aiv_write_scale_meta(meta_ub, sc, fast_rescue_ok);
    if (!sc.cube_ok) {
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
        copy_ubuf_to_gm(sp.meta, meta_ub, 0, 1, 1, 0, 0);
        return;
    }
    aiv_quantize_and_store_b(sp, K16, W16, sc.sw, meta_ub, w_nrm, w_hi, w_comp);
}

#endif // __DAV_C220_VEC__

} // namespace cgtp_v4_ns

#endif  // CGTP_CUBE5_AIV_PHASE2_H_
