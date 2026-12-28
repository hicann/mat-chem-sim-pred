/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FFT3D_COMMON_H_
#define FFT3D_COMMON_H_

#include <cmath>
#include <cstdint>
#include "kernel_operator.h"

#if defined(__DAV_C220_VEC__)
#define F156_HOT     __attribute__((section(".text.00_a159"), aligned(64)))
#define F156_SEC(s)  __attribute__((section(s), aligned(64)))
#define F156_PAGE    __attribute__((aligned(4096)))
#define F156_ROMAT   __attribute__((section(".rodata.99_a159"), aligned(512)))
#elif defined(__DAV_C220_CUBE__)
#define F156_HOT     __attribute__((section(".text.zz_a159"), aligned(64)))
#define F156_SEC(s)  __attribute__((section(".text.zz_a159"), aligned(64)))
#define F156_PAGE
#define F156_ROMAT   __attribute__((section(".rodata.99_a159"), aligned(512)))
#else
#define F156_HOT
#define F156_SEC(s)
#define F156_PAGE
#define F156_ROMAT
#endif
#if defined(__DAV_C220_VEC__) || defined(__DAV_C220_CUBE__)
#define F156_SHHOT   __attribute__((section(".text.00_a159"), aligned(64)))
#else
#define F156_SHHOT
#endif
#define F156_NOINL   __attribute__((noinline))

namespace ls_fft156 {
namespace vu {
static __aicore__ __attribute__((always_inline)) inline void bv() { pipe_barrier(PIPE_V); }

template<pipe_t A, pipe_t B>
static __aicore__ __attribute__((always_inline)) inline void sy(event_t e) { set_flag(A, B, e); wait_flag(A, B, e); }

static __aicore__ __attribute__((always_inline)) inline void a3(
    uint8_t r, uint8_t sd, uint8_t sa, uint8_t sb, __ubuf__ float* a, __ubuf__ float* b, __ubuf__ float* d)
{ vadd(d, a, b, r, 1, 1, 1, sd, sa, sb); }

static __aicore__ __attribute__((always_inline)) inline void a3b(
    uint8_t r, uint8_t sd, uint8_t sa, uint8_t sb, __ubuf__ float* a, __ubuf__ float* b, __ubuf__ float* d)
{ vadd(d, a, b, r, 1, 1, 1, sd, sa, sb); pipe_barrier(PIPE_V); }

static __aicore__ __attribute__((always_inline)) inline void s3(
    uint8_t r, uint8_t sd, uint8_t sa, uint8_t sb, __ubuf__ float* a, __ubuf__ float* b, __ubuf__ float* d)
{ vsub(d, a, b, r, 1, 1, 1, sd, sa, sb); }

static __aicore__ __attribute__((always_inline)) inline void s3b(
    uint8_t r, uint8_t sd, uint8_t sa, uint8_t sb, __ubuf__ float* a, __ubuf__ float* b, __ubuf__ float* d)
{ vsub(d, a, b, r, 1, 1, 1, sd, sa, sb); pipe_barrier(PIPE_V); }

static __aicore__ __attribute__((always_inline)) inline void m3(
    uint8_t r, uint8_t sd, uint8_t sa, uint8_t sb, __ubuf__ float* a, __ubuf__ float* b, __ubuf__ float* d)
{ vmul(d, a, b, r, 1, 1, 1, sd, sa, sb); }

static __aicore__ __attribute__((always_inline)) inline void m3b(
    uint8_t r, uint8_t sd, uint8_t sa, uint8_t sb, __ubuf__ float* a, __ubuf__ float* b, __ubuf__ float* d)
{ vmul(d, a, b, r, 1, 1, 1, sd, sa, sb); pipe_barrier(PIPE_V); }

static __aicore__ __attribute__((always_inline)) inline void f3(
    uint8_t r, uint8_t sd, uint8_t sa, uint8_t sb, __ubuf__ float* a, __ubuf__ float* b, __ubuf__ float* d)
{ vmla(d, a, b, r, 1, 1, 1, sd, sa, sb); }

static __aicore__ __attribute__((always_inline)) inline void f3b(
    uint8_t r, uint8_t sd, uint8_t sa, uint8_t sb, __ubuf__ float* a, __ubuf__ float* b, __ubuf__ float* d)
{ vmla(d, a, b, r, 1, 1, 1, sd, sa, sb); pipe_barrier(PIPE_V); }

static __aicore__ __attribute__((always_inline)) inline void ms(
    uint8_t r, uint8_t sd, uint8_t sa, float sc, __ubuf__ float* a, __ubuf__ float* d)
{ vmuls(d, a, sc, r, 1, 1, sd, sa); }

static __aicore__ __attribute__((always_inline)) inline void as(
    uint8_t r, uint8_t sd, uint8_t sa, float sc, __ubuf__ float* a, __ubuf__ float* d)
{ vadds(d, a, sc, r, 1, 1, sd, sa); }

static __aicore__ __attribute__((always_inline)) inline void ax(
    uint8_t r, uint8_t sd, uint8_t sa, float sc, __ubuf__ float* a, __ubuf__ float* d)
{ vaxpy(d, a, sc, r, 1, 1, sd, sa); }

template<typename T>
static __aicore__ __attribute__((always_inline)) inline void ld(
    uint16_t nb, uint16_t bl, uint16_t sg, uint16_t dg, const __gm__ T* s, __ubuf__ T* d)
{ copy_gm_to_ubuf(d, const_cast<__gm__ T*>(s), 0, nb, bl, sg, dg); }

template<typename T>
static __aicore__ __attribute__((always_inline)) inline void st(
    uint16_t nb, uint16_t bl, uint16_t sg, uint16_t dg, const __ubuf__ T* s, __gm__ T* d)
{ copy_ubuf_to_gm(d, const_cast<__ubuf__ T*>(s), 0, nb, bl, sg, dg); }

static __aicore__ __attribute__((always_inline)) inline void vmk(uint64_t lo, uint64_t hi) { set_vector_mask(hi, lo); }

template<pipe_t A, pipe_t B>
static __aicore__ __attribute__((always_inline)) inline void sf(event_t e) { set_flag(A, B, e); }

template<pipe_t A, pipe_t B>
static __aicore__ __attribute__((always_inline)) inline void wf(event_t e) { wait_flag(A, B, e); }

template<pipe_t P>
static __aicore__ __attribute__((always_inline)) inline void pb() { pipe_barrier(P); }

template<pipe_t P>
static __aicore__ __attribute__((always_inline)) inline void xcs(uint16_t v) { ffts_cross_core_sync(P, v); }

static __aicore__ __attribute__((always_inline)) inline void wfd(uint16_t v) { wait_flag_dev(v); }

#ifdef __DAV_C220_VEC__
template<bool DH, bool SH, typename P>
static __aicore__ __attribute__((always_inline)) inline void tr16(
    uint8_t r, uint16_t ds, uint16_t ss, P sa, P da)
{ vnchwconv(DH, SH, da, sa, r, ds, ss); }
#endif

#ifdef __DAV_C220_CUBE__
template<bool TR, __cce_scalar::addr_cal_mode_t AM>
static __aicore__ __attribute__((always_inline)) inline void lca(
    uint8_t r, uint16_t ss, uint16_t ds, uint8_t sm, uint16_t b, __cbuf__ float* s, __ca__ float* d)
{ load_cbuf_to_ca(d, s, b, r, ss, ds, sm, TR, AM); }

template<bool TR, __cce_scalar::addr_cal_mode_t AM>
static __aicore__ __attribute__((always_inline)) inline void lcb(
    uint8_t r, uint16_t ss, uint16_t ds, uint8_t sm, uint16_t b, __cbuf__ float* s, __cb__ float* d)
{ load_cbuf_to_cb(d, s, b, r, ss, ds, sm, TR, AM); }

template<bool C0, bool BM, bool CM>
static __aicore__ __attribute__((always_inline)) inline void mm(
    uint16_t m, uint16_t k, uint16_t n, uint8_t uf, __ca__ float* a, __cb__ float* b, __cc__ float* c)
{ mad(c, a, b, m, k, n, uf, C0, BM, CM); }

static __aicore__ __attribute__((always_inline)) inline void aic_init_hw()
{
    AscendC::SetHF32Mode(false);
    AscendC::SetHF32TransMode(false);
    set_padding(0);
    set_atomic_none();
    set_nd_para(0x1);
}
#endif
}  // namespace vu

constexpr double K_PI_156   = 3.141592653589793238462643383279502884;
constexpr double K_TAU_156  = 6.283185307179586476925286766559005768;
constexpr float  K_SQ2H_156 = 0.70710678118654752440f;
constexpr float  K_S60_156  = 0.86602540378443864676f;
constexpr float  K_C72_156  = 0.30901699437494742410f;
constexpr float  K_C144_156 = -0.80901699437494742410f;
constexpr float  K_S72_156  = 0.95105651629515357212f;
constexpr float  K_S144_156 = 0.58778525229247312917f;

struct CpxPair32 { float c; float s; };

static constexpr CpxPair32 eval_phasor156(double rad) {
    constexpr double kT = 6.283185307179586476925286766559005768;
    constexpr double kH = 1.570796326794896619231321691639751442;
    int64_t qn = static_cast<int64_t>(rad / kT);
    double x = rad - static_cast<double>(qn) * kT;
    if (x < 0.0) x += kT;
    int32_t q = static_cast<int32_t>(x / kH) & 3;
    double r = x - static_cast<double>(q) * kH;
    if (r > kH * 0.5) { r -= kH; q = (q + 1) & 3; }
    double r2 = r * r;
    double cv = 1.0 + r2 * (-0.5 + r2 * (1.0 / 24.0 + r2 * (-1.0 / 720.0 +
                r2 * (1.0 / 40320.0 + r2 * (-1.0 / 3628800.0 + r2 * (1.0 / 479001600.0))))));
    double sv = r * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0 +
                r2 * (1.0 / 362880.0 + r2 * (-1.0 / 39916800.0 + r2 * (1.0 / 6227020800.0)))))));
    switch (q) {
        case 0: return { static_cast<float>(cv), static_cast<float>(sv) };
        case 1: return { static_cast<float>(-sv), static_cast<float>(cv) };
        case 2: return { static_cast<float>(-cv), static_cast<float>(-sv) };
        default: return { static_cast<float>(sv), static_cast<float>(-cv) };
    }
}

struct alignas(4096) PfaTab1 {
    uint32_t gather_in[320]; uint32_t gather_out[320];
    float tw_c[256]; float tw_s[128]; float tw_ns[128];
};
struct alignas(4096) PfaTab2 {
    uint32_t gather_in[576]; uint32_t gather_out[576];
    float tw_c[512]; float tw_s[256]; float tw_ns[256];
};

template<typename LutT, int32_t Lanes>
static constexpr LutT mk_pfa_tab() {
    LutT tab{};
    constexpr int32_t rowF = 32 * Lanes, halfF = 16 * Lanes;
    constexpr int32_t rP[9] = { 0, 1, 2, 3, 4, 8, 7, 6, 5 };
    constexpr int32_t kP[8] = { 1, 2, 4, 3, 8, 7, 5, 6 };
    for (int32_t i = 0; i < 9 * Lanes * 15; ++i) {
        int32_t c = i % 15, t = i / 15, l = t % Lanes, r = t / Lanes;
        int32_t n15 = (5 * (c % 3) + 3 * (c / 3)) % 15;
        uint32_t bo = static_cast<uint32_t>((l * 135 + rP[r] * 15 + n15) * 8);
        tab.gather_in[r * rowF + l * 16 + c] = bo;
        tab.gather_in[r * rowF + halfF + l * 16 + c] = bo + 4u;
    }
    for (int32_t i = 0; i < Lanes * 135; ++i) {
        int32_t l = i / 135, k = i - l * 135, q = k / 9, r9 = k - q * 9;
        int32_t oR = 3 * (q % 5) + (q % 3);
        tab.gather_out[l * 270 + 2 * k] = static_cast<uint32_t>((oR * rowF + l * 16 + r9) * 4);
        tab.gather_out[l * 270 + 2 * k + 1] = static_cast<uint32_t>((oR * rowF + halfF + l * 16 + r9) * 4);
    }
    for (int32_t i = 0; i < 8 * Lanes * 15; ++i) {
        int32_t c = i % 15, t = i / 15, l = t % Lanes, row = t / Lanes;
        int32_t n15 = (5 * (c % 3) + 3 * (c / 3)) % 15;
        CpxPair32 w = eval_phasor156(-K_TAU_156 * static_cast<double>(kP[row] * n15) / 135.0);
        tab.tw_c[row * rowF + l * 16 + c] = w.c;
        tab.tw_c[row * rowF + halfF + l * 16 + c] = w.c;
        tab.tw_s[row * halfF + l * 16 + c] = w.s;
        tab.tw_ns[row * halfF + l * 16 + c] = -w.s;
    }
    return tab;
}
__gm__ constexpr PfaTab1 k_tab_pfa1 = mk_pfa_tab<PfaTab1, 1>();
__gm__ constexpr PfaTab2 k_tab_pfa2 = mk_pfa_tab<PfaTab2, 2>();

struct alignas(512) RotTab64 { float cos_pair[128]; float sin_pair[128]; };
static constexpr RotTab64 mk_rot64() {
    RotTab64 t{};
    for (int32_t i = 0; i < 56; ++i) {
        int32_t q = (i >> 3) + 1, r = i & 7;
        CpxPair32 w = eval_phasor156(-K_TAU_156 * static_cast<double>(q * r) / 64.0);
        t.cos_pair[i] = t.cos_pair[i + 64] = w.c;
        t.sin_pair[i] = t.sin_pair[i + 64] = w.s;
    }
    return t;
}
__gm__ constexpr RotTab64 k_tab_rot64 = mk_rot64();

struct alignas(512) RotTabSlab { float data[640]; };
static constexpr RotTabSlab mk_rotslab() {
    RotTabSlab b{};
    for (int32_t i = 0; i < 56; ++i) {
        int32_t q = (i >> 3) + 1, r = i & 7;
        CpxPair32 w = eval_phasor156(-K_TAU_156 * static_cast<double>(q * r) / 64.0);
        b.data[i] = w.c; b.data[80 + i] = w.s; b.data[160 + i] = -w.s;
    }
    for (int32_t i = 0; i < 72; ++i) {
        int32_t q = (i >> 3) + 1, r = i & 7;
        CpxPair32 w = eval_phasor156(-K_TAU_156 * static_cast<double>(q * r) / 80.0);
        b.data[240 + i] = w.c; b.data[320 + i] = w.s; b.data[400 + i] = -w.s;
    }
    for (int32_t q = 1; q <= 7; ++q) {
        int32_t row = (q - 1) * 8;
        for (int32_t r = 0; r < 6; ++r) {
            CpxPair32 w = eval_phasor156(-K_TAU_156 * static_cast<double>(q * r) / 48.0);
            b.data[512 + row + r] = w.c; b.data[576 + row + r] = w.s;
        }
        b.data[512 + row + 6] = 1.0f; b.data[512 + row + 7] = 1.0f;
    }
    return b;
}
__gm__ constexpr RotTabSlab k_tab_rotslab = mk_rotslab();

struct alignas(512) MatCube64 { float wz_perm[128 * 128]; float w_left[128 * 128]; };
static constexpr MatCube64 mk_mat64() {
    MatCube64 m{};
    for (int32_t i = 0; i < 4096; ++i) {
        int32_t k = i >> 6, n = i & 63, kp = ((k & 7) << 3) | (k >> 3);
        CpxPair32 w = eval_phasor156(K_TAU_156 * static_cast<double>((k * n) & 63) / 64.0);
        m.wz_perm[kp * 128 + 2 * n] = w.c; m.wz_perm[kp * 128 + 2 * n + 1] = w.s;
        m.wz_perm[(kp + 64) * 128 + 2 * n] = -w.s; m.wz_perm[(kp + 64) * 128 + 2 * n + 1] = w.c;
        m.w_left[k * 128 + n] = w.c; m.w_left[k * 128 + n + 64] = w.s;
        m.w_left[(k + 64) * 128 + n] = -w.s; m.w_left[(k + 64) * 128 + n + 64] = w.c;
    }
    return m;
}
__gm__ constexpr MatCube64 k_tab_mat64 = mk_mat64();

struct alignas(512) MatLeft48 { float entries[96 * 96]; };
static constexpr MatLeft48 mk_mat48l() {
    MatLeft48 m{};
    float cs[48] = {};
    float sn[48] = {};
    for (int32_t i = 0; i < 48; ++i) {
        CpxPair32 w = eval_phasor156(K_TAU_156 * static_cast<double>(i) / 48.0);
        cs[i] = w.c; sn[i] = w.s;
    }
    for (int32_t i = 0; i < 2304; ++i) {
        int32_t k = i / 48, x = i % 48, ix = (k * x) % 48;
        m.entries[k * 96 + x] = cs[ix]; m.entries[k * 96 + x + 48] = sn[ix];
        m.entries[(k + 48) * 96 + x] = -sn[ix]; m.entries[(k + 48) * 96 + x + 48] = cs[ix];
    }
    return m;
}
F156_ROMAT __gm__ constexpr MatLeft48 k_tab_mat48l = mk_mat48l();

struct alignas(512) MatRight80 { float re_part[80 * 160]; float im_part[80 * 160]; };
static constexpr MatRight80 mk_mat80r() {
    MatRight80 m{};
    for (int32_t i = 0; i < 6400; ++i) {
        int32_t k = i / 80, n = i % 80;
        CpxPair32 w = eval_phasor156(K_TAU_156 * static_cast<double>((k * n) % 80) / 80.0);
        m.re_part[k * 160 + 2 * n] = w.c; m.re_part[k * 160 + 2 * n + 1] = w.s;
        m.im_part[k * 160 + 2 * n] = -w.s; m.im_part[k * 160 + 2 * n + 1] = w.c;
    }
    return m;
}
F156_ROMAT __gm__ constexpr MatRight80 k_tab_mat80r = mk_mat80r();

static __aicore__ inline __ubuf__ float* ub_f32(uint32_t off)
{ return reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(off)); }

static __aicore__ inline __ubuf__ uint32_t* ub_u32(uint32_t off)
{ return reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(off)); }

static __aicore__ inline __cbuf__ float* l1_f32(uint32_t off)
{ return reinterpret_cast<__cbuf__ float*>(static_cast<uintptr_t>(off)); }

#ifdef __DAV_C220_VEC__
static __aicore__ inline void load_va_regs(uint64_t* dst_a, uint64_t* src_a, bool hi_bank) {
    if (!hi_bank) {
        set_va_reg_sb(VA0, dst_a);
        set_va_reg_sb(VA1, dst_a + 8);
        set_va_reg_sb(VA2, src_a);
        set_va_reg_sb(VA3, src_a + 8);
    } else {
        set_va_reg_sb(VA4, dst_a);
        set_va_reg_sb(VA5, dst_a + 8);
        set_va_reg_sb(VA6, src_a);
        set_va_reg_sb(VA7, src_a + 8);
    }
}
#endif

}  // namespace ls_fft156

#endif  // FFT3D_COMMON_H_
