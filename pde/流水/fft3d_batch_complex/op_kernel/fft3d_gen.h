/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FFT3D_GEN_H_
#define FFT3D_GEN_H_

#include "fft3d_common.h"
#include "fft3d_small_a.h"

namespace ls_fft156 {

struct GeneralUnit {
static constexpr uint16_t GEN_SYNC_V2C = 2;
static constexpr uint16_t GEN_SYNC_AIC = 3;
static constexpr uint16_t GEN_SYNC_C2V = 4;

#ifdef __DAV_C220_VEC__
static __aicore__ inline void sc_sincos(float ang, float& co, float& si) {
    constexpr float inv_tau = 0.15915494309189534f;
    constexpr float tau_f = 6.2831853071795865f;
    constexpr float pi_f = 3.1415926535897932f;
    constexpr float hpi_f = 1.5707963267948966f;
    const int32_t q = static_cast<int32_t>(ang * inv_tau + ((ang >= 0.0f) ? 0.5f : -0.5f));
    float x = ang - static_cast<float>(q) * tau_f;
    float cs_s = 1.0f;
    if (x > hpi_f) { x = pi_f - x; cs_s = -1.0f; }
    else if (x < -hpi_f) { x = -pi_f - x; cs_s = -1.0f; }
    float x2 = x * x;
    si = x * (1.0f + x2 * (-0.16666667f + x2 * (0.0083333334f + x2 * (-0.0001984127f + x2 * 2.7557319e-6f))));
    co = cs_s * (1.0f + x2 * (-0.5f + x2 * (0.041666668f + x2 * (-0.0013888889f + x2 * 2.4801587e-5f))));
}

static __aicore__ inline void sc_dft1d_pow2_stage(
    __ubuf__ float* or_, __ubuf__ float* oi, int32_t len, int32_t step, float sgn)
{
    const int32_t half = step >> 1;
    float dtheta = sgn * 6.2831853071795865f / static_cast<float>(step);
    for (int32_t j = 0; j < half; ++j) {
        float wr = 0.0f;
        float wi = 0.0f;
        sc_sincos(dtheta * static_cast<float>(j), wr, wi);
        for (int32_t i = j; i < len; i += step) {
            const int32_t k = i + half;
            float ur = or_[i];
            float ui = oi[i];
            float vr = or_[k] * wr - oi[k] * wi;
            float vi = or_[k] * wi + oi[k] * wr;
            or_[i] = ur + vr; oi[i] = ui + vi;
            or_[k] = ur - vr; oi[k] = ui - vi;
        }
    }
}

static __aicore__ inline void sc_dft1d_pow2(
    __ubuf__ float* ir, __ubuf__ float* ii,
    __ubuf__ float* or_, __ubuf__ float* oi, int32_t len, float sgn, float scl)
{
    int32_t lg = 0;
    for (int32_t t = len; t > 1; t >>= 1) { ++lg; }
    for (int32_t i = 0; i < len; ++i) {
        int32_t rev = 0;
        for (int32_t b = 0; b < lg; ++b) { rev = (rev << 1) | ((i >> b) & 1); }
        or_[rev] = ir[i];
        oi[rev] = ii[i];
    }
    for (int32_t step = 2; step <= len; step <<= 1) {
        sc_dft1d_pow2_stage(or_, oi, len, step, sgn);
    }
    if (scl != 1.0f) {
        for (int32_t i = 0; i < len; ++i) { or_[i] *= scl; oi[i] *= scl; }
    }
}

static __aicore__ inline void sc_dft1d(
    __ubuf__ float* ir, __ubuf__ float* ii,
    __ubuf__ float* or_, __ubuf__ float* oi, int32_t len, float sgn, float scl)
{
    if ((len & (len - 1)) == 0) {
        sc_dft1d_pow2(ir, ii, or_, oi, len, sgn, scl);
        return;
    }
    float dtheta = sgn * 6.2831853071795865f / static_cast<float>(len);
    for (int32_t k = 0; k < len; ++k) {
        float sr = 0.0f;
        float si = 0.0f;
        for (int32_t n = 0; n < len; ++n) {
            float c = 0.0f;
            float s = 0.0f;
            sc_sincos(dtheta * static_cast<float>((k * n) % len), c, s);
            sr += ir[n] * c - ii[n] * s;
            si += ir[n] * s + ii[n] * c;
        }
        or_[k] = sr * scl;
        oi[k] = si * scl;
    }
}

static __aicore__ inline void gen_sync_vec() {
    vu::pb<PIPE_ALL>();
    vu::xcs<PIPE_MTE3>(1 | (2 << 4) | (GEN_SYNC_V2C << 8));
    vu::wfd(GEN_SYNC_C2V);
}

static __aicore__ inline void gen_pass_contig(
    __gm__ float* gOut, __ubuf__ float* ir, __ubuf__ float* ii,
    __ubuf__ float* or_, __ubuf__ float* oi, __ubuf__ float* io,
    int64_t outer, int64_t dim_d, int64_t cid, int64_t ncores, float sgn, float scl)
{
    const int32_t d_i32 = static_cast<int32_t>(dim_d);
    const int64_t grp_sz = ((dim_d & 7) == 0) ? 1 : 8;
    const int64_t n_grp = (outer + grp_sz - 1) / grp_sz;
    for (int64_t g = cid; g < n_grp; g += ncores) {
        const int64_t f_beg = g * grp_sz;
        const int64_t f_end = (f_beg + grp_sz > outer) ? outer : (f_beg + grp_sz);
        for (int64_t f = f_beg; f < f_end; ++f) {
            const int64_t base = f * dim_d * 2;
            copy_gm_to_ubuf_align_b32(io, gOut + base, 0, 1, static_cast<uint32_t>(dim_d * 8), 0, 0, 0, 0);
            vu::sy<PIPE_MTE2, PIPE_S>(EVENT_ID0);
            for (int32_t n = 0; n < d_i32; ++n) { ir[n] = io[2 * n]; ii[n] = io[2 * n + 1]; }
            sc_dft1d(ir, ii, or_, oi, d_i32, sgn, scl);
            for (int32_t n = 0; n < d_i32; ++n) { io[2 * n] = or_[n]; io[2 * n + 1] = oi[n]; }
            vu::sy<PIPE_S, PIPE_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm_align_b32(gOut + base, io, 0, 1, static_cast<uint32_t>(dim_d * 8), 0, 0, 0, 0);
            vu::sy<PIPE_MTE3, PIPE_MTE2>(EVENT_ID0);
        }
    }
}

static __aicore__ inline void gen_pass_tile8_one(
    __gm__ float* base_p, __ubuf__ float* ir, __ubuf__ float* ii,
    __ubuf__ float* or_, __ubuf__ float* oi, __ubuf__ float* io,
    int32_t d_i32, int64_t stride, float sgn, float scl)
{
    for (int32_t n = 0; n < d_i32; ++n) {
        copy_gm_to_ubuf_align_b32(io + n * 16, base_p + static_cast<int64_t>(n) * stride * 2, 0, 1, 64, 0, 0, 0, 0);
    }
    vu::sy<PIPE_MTE2, PIPE_S>(EVENT_ID0);
    for (int32_t ln = 0; ln < 8; ++ln) {
        for (int32_t n = 0; n < d_i32; ++n) { ir[n] = io[n * 16 + ln * 2]; ii[n] = io[n * 16 + ln * 2 + 1]; }
        sc_dft1d(ir, ii, or_, oi, d_i32, sgn, scl);
        for (int32_t n = 0; n < d_i32; ++n) { io[n * 16 + ln * 2] = or_[n]; io[n * 16 + ln * 2 + 1] = oi[n]; }
    }
    vu::sy<PIPE_S, PIPE_MTE3>(EVENT_ID0);
    for (int32_t n = 0; n < d_i32; ++n) {
        copy_ubuf_to_gm_align_b32(base_p + static_cast<int64_t>(n) * stride * 2, io + n * 16, 0, 1, 64, 0, 0, 0, 0);
    }
    vu::sy<PIPE_MTE3, PIPE_MTE2>(EVENT_ID0);
}

static __aicore__ inline void gen_pass_scalar(
    __gm__ float* gOut, __ubuf__ float* ir, __ubuf__ float* ii,
    __ubuf__ float* or_, __ubuf__ float* oi, __ubuf__ float* io,
    int64_t outer, int64_t dim_d, int64_t stride, float sgn, float scl)
{
    const int32_t d_i32 = static_cast<int32_t>(dim_d);
    const int64_t nfib = outer * stride;
    for (int64_t f = 0; f < nfib; ++f) {
        const int64_t o_idx = f / stride;
        const int64_t i_idx = f - o_idx * stride;
        __gm__ float* base_p = gOut + (o_idx * dim_d * stride + i_idx) * 2;
        for (int32_t n = 0; n < d_i32; ++n) {
            copy_gm_to_ubuf_align_b32(io + n * 8, base_p + static_cast<int64_t>(n) * stride * 2, 0, 1, 8, 0, 0, 0, 0);
        }
        vu::sy<PIPE_MTE2, PIPE_S>(EVENT_ID0);
        for (int32_t n = 0; n < d_i32; ++n) { ir[n] = io[n * 8]; ii[n] = io[n * 8 + 1]; }
        sc_dft1d(ir, ii, or_, oi, d_i32, sgn, scl);
        for (int32_t n = 0; n < d_i32; ++n) { io[n * 8] = or_[n]; io[n * 8 + 1] = oi[n]; }
        vu::sy<PIPE_S, PIPE_MTE3>(EVENT_ID0);
        for (int32_t n = 0; n < d_i32; ++n) {
            copy_ubuf_to_gm_align_b32(base_p + static_cast<int64_t>(n) * stride * 2, io + n * 8, 0, 1, 8, 0, 0, 0, 0);
        }
        vu::sy<PIPE_MTE3, PIPE_MTE2>(EVENT_ID0);
    }
}

static __aicore__ inline void gen_run_axis(
    __gm__ float* gOut, int64_t outer, int64_t dim_d, int64_t stride,
    int64_t cid, int64_t ncores, float sgn, float scl)
{
    __ubuf__ float* ir = ub_f32(0);
    __ubuf__ float* ii = ub_f32(16384);
    __ubuf__ float* or_ = ub_f32(32768);
    __ubuf__ float* oi = ub_f32(49152);
    __ubuf__ float* io = ub_f32(65536);
    if (stride == 1) {
        gen_pass_contig(gOut, ir, ii, or_, oi, io, outer, dim_d, cid, ncores, sgn, scl);
    } else if ((stride & 7) == 0 && dim_d <= 1024) {
        const int64_t i_tiles = stride >> 3;
        const int64_t total_t = outer * i_tiles;
        for (int64_t t = cid; t < total_t; t += ncores) {
            const int64_t o_idx = t / i_tiles;
            const int64_t ig = t - o_idx * i_tiles;
            __gm__ float* bp = gOut + (o_idx * dim_d * stride + (ig << 3)) * 2;
            gen_pass_tile8_one(bp, ir, ii, or_, oi, io, static_cast<int32_t>(dim_d), stride, sgn, scl);
        }
    } else if (cid == 0) {
        gen_pass_scalar(gOut, ir, ii, or_, oi, io, outer, dim_d, stride, sgn, scl);
    }
    gen_sync_vec();
}
#endif

#ifdef __DAV_C220_CUBE__
static __aicore__ inline void gen_sync_cube() {
    vu::wfd(GEN_SYNC_V2C);
    vu::pb<PIPE_ALL>();
    vu::xcs<PIPE_FIX>(1 | (0 << 4) | (GEN_SYNC_AIC << 8));
    vu::wfd(GEN_SYNC_AIC);
    vu::xcs<PIPE_FIX>(1 | (2 << 4) | (GEN_SYNC_C2V << 8));
}
#endif

static __aicore__ inline void do_gen_nd(
    __gm__ float* gIn, __gm__ float* gOut,
    int64_t nB, int64_t nx, int64_t ny, int64_t nz, uint32_t cBits, float kNorm)
{
    const uint32_t ax_mask = cBits & 7u;
#ifdef __DAV_C220_CUBE__
    (void)gIn; (void)gOut; (void)nB; (void)nx; (void)ny; (void)nz; (void)kNorm;
    gen_sync_cube();
    if (ax_mask == 0u) { return; }
    for (int32_t ax = 2; ax >= 0; --ax) {
        if ((ax_mask & (1u << ax)) != 0u) { gen_sync_cube(); }
    }
#endif
#ifdef __DAV_C220_VEC__
    set_atomic_none();
    const int64_t cid = static_cast<int64_t>(get_block_idx()) * static_cast<int64_t>(get_subblockdim())
                      + static_cast<int64_t>(get_subblockid());
    const int64_t ncores = static_cast<int64_t>(get_block_num()) * static_cast<int64_t>(get_subblockdim());
    const int64_t total_f = nB * nx * ny * nz * 2;
    __ubuf__ float* io = ub_f32(65536);
    for (int64_t pos = cid * 4096; pos < total_f; pos += ncores * 4096) {
        const int64_t cnt = (total_f - pos > 4096) ? 4096 : (total_f - pos);
        copy_gm_to_ubuf_align_b32(io, gIn + pos, 0, 1, static_cast<uint32_t>(cnt * 4), 0, 0, 0, 0);
        vu::sy<PIPE_MTE2, PIPE_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm_align_b32(gOut + pos, io, 0, 1, static_cast<uint32_t>(cnt * 4), 0, 0, 0, 0);
        vu::sy<PIPE_MTE3, PIPE_MTE2>(EVENT_ID0);
    }
    gen_sync_vec();
    if (ax_mask == 0u) { return; }
    const int32_t last_ax = ((ax_mask & 1u) != 0u) ? 0 : (((ax_mask & 2u) != 0u) ? 1 : 2);
    const float sgn = ((cBits & 8u) != 0u) ? 1.0f : -1.0f;
    for (int32_t ax = 2; ax >= 0; --ax) {
        if ((ax_mask & (1u << ax)) == 0u) { continue; }
        const int64_t dim_d = (ax == 0) ? nx : ((ax == 1) ? ny : nz);
        const int64_t stride = (ax == 2) ? 1 : ((ax == 1) ? nz : (ny * nz));
        const int64_t outer = (ax == 0) ? nB : ((ax == 1) ? (nB * nx) : (nB * nx * ny));
        gen_run_axis(gOut, outer, dim_d, stride, cid, ncores, sgn, (ax == last_ax) ? kNorm : 1.0f);
    }
#endif
}

#ifdef __DAV_C220_VEC__
static F156_SEC(".text.05_a159") F156_NOINL __aicore__ void do_vol4_odd_cold(
    __gm__ float* gIn, __gm__ float* gOut, int32_t nB, uint32_t cBits, float kNorm)
{
    SmallVolUnit::do_vol4_one<false>(gIn, gOut, nB, cBits, kNorm);
}
#endif
};

}  // namespace ls_fft156

#endif  // FFT3D_GEN_H_
