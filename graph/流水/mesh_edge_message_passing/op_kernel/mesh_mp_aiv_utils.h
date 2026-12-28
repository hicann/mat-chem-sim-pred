/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_AIV_UTILS_H
#define MESH_MP_AIV_UTILS_H

#include <cstdint>
#include "kernel_operator.h"

#ifndef MESH_ALIGN_4K
#if defined(__DAV_C220_VEC__) || defined(__DAV_C220_CUBE__)
#define MESH_ALIGN_4K __attribute__((aligned(4096)))
#else
#define MESH_ALIGN_4K
#endif
#endif

#ifndef ALIGN8
#define ALIGN8(x) (((x) + 7) & ~7)
#endif
#ifndef ALIGN16
#define ALIGN16(x) (((x) + 15) & ~15)
#endif
#ifndef ALIGN64
#define ALIGN64(x) (((x) + 63) & ~63)
#endif

namespace mesh_mp_aiv {

__aicore__ __attribute__((always_inline)) inline int32_t safe_div_i32(int32_t a, int32_t b)
{
    if (b == 0) {
        return 0;
    }
    return a / b;
}

__aicore__ __attribute__((always_inline)) inline int32_t safe_mod_i32(int32_t a, int32_t b)
{
    if (b == 0) {
        return 0;
    }
    return a % b;
}

#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void set_mask_len(int32_t len)
{
    set_mask_norm();
    if (len >= 64) {
        set_vector_mask(0, ~0ULL);
    } else {
        set_vector_mask(0, (1ULL << len) - 1ULL);
    }
}

__aicore__ __attribute__((always_inline)) inline void ld_mat(
    __ubuf__ float* dst, __gm__ const float* src, int32_t rows, int32_t cols, int32_t cpad)
{
    if (cols == cpad) {
        copy_gm_to_ubuf(dst, const_cast<__gm__ float*>(src), 0, 1, (uint16_t)((rows * cols) >> 3), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(dst, const_cast<__gm__ float*>(src), 0, (uint16_t)rows,
                                  (uint32_t)(cols * 4), 0, (uint8_t)(cpad - cols), 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void st_mat(
    __gm__ float* dst, const __ubuf__ float* src, int32_t rows, int32_t cols, int32_t cpad)
{
    if (cols == cpad) {
        copy_ubuf_to_gm(dst, const_cast<__ubuf__ float*>(src), 0, 1, (uint16_t)((rows * cols) >> 3), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(dst, const_cast<__ubuf__ float*>(src), 0, (uint16_t)rows,
                                  (uint32_t)(cols * 4), 0, 0, 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void vfill_f32(__ubuf__ float* dst, float val, int32_t cnt)
{
    set_mask_norm();
    int32_t off = 0;
    if (cnt >= 64) {
        set_vector_mask(0, ~0ULL);
        int32_t blocks = cnt >> 6;
        while (blocks > 0) {
            int32_t r = (blocks > 255) ? 255 : blocks;
            vector_dup(dst + off, val, (uint8_t)r, 1, 1, 8, 8);
            off += r * 64;
            blocks -= r;
        }
    }
    int32_t rem = cnt - off;
    if (rem > 0) {
        set_vector_mask(0, (1ULL << rem) - 1ULL);
        vector_dup(dst + off, val, 1, 1, 1, 8, 8);
    }
}

__aicore__ __attribute__((always_inline)) inline void vadd_f32(
    __ubuf__ float* dst, const __ubuf__ float* a, const __ubuf__ float* b, int32_t cnt)
{
    set_mask_norm();
    int32_t off = 0;
    if (cnt >= 64) {
        set_vector_mask(0, ~0ULL);
        int32_t blocks = cnt >> 6;
        while (blocks > 0) {
            int32_t r = (blocks > 255) ? 255 : blocks;
            vadd(dst + off, const_cast<__ubuf__ float*>(a + off), const_cast<__ubuf__ float*>(b + off),
                 (uint8_t)r, 1, 1, 1, 8, 8, 8);
            off += r * 64;
            blocks -= r;
        }
    }
    int32_t rem = cnt - off;
    if (rem > 0) {
        set_vector_mask(0, (1ULL << rem) - 1ULL);
        vadd(dst + off, const_cast<__ubuf__ float*>(a + off), const_cast<__ubuf__ float*>(b + off),
             1, 1, 1, 1, 8, 8, 8);
    }
}

__aicore__ __attribute__((always_inline)) inline void vact_relu_f32(__ubuf__ float* x, int32_t cnt)
{
    int32_t off = 0;
    if (cnt >= 64) {
        set_vector_mask(0, ~0ULL);
        int32_t blocks = cnt >> 6;
        while (blocks > 0) {
            int32_t r = (blocks > 255) ? 255 : blocks;
            vmaxs(x + off, x + off, 0.0f, (uint8_t)r, 1, 1, 8, 8);
            off += r * 64;
            blocks -= r;
        }
    }
    int32_t rem = cnt - off;
    if (rem > 0) {
        set_vector_mask(0, (1ULL << rem) - 1ULL);
        vmaxs(x + off, x + off, 0.0f, 1, 1, 1, 8, 8);
    }
}

__aicore__ __attribute__((always_inline)) inline void vact_tanh_f32(
    __ubuf__ float* x, __ubuf__ float* t1, __ubuf__ float* t2, int32_t cnt)
{
    int32_t off = 0;
    while (off < cnt) {
        int32_t left = cnt - off;
        uint8_t r = 1;
        if (left >= 64) {
            int32_t blk = left >> 6;
            r = (uint8_t)((blk > 255) ? 255 : blk);
            set_vector_mask(0, ~0ULL);
        } else {
            set_vector_mask(0, (1ULL << left) - 1ULL);
        }
        vmins(t1 + off, x + off, 10.0f, r, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmaxs(t1 + off, t1 + off, -10.0f, r, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(t2 + off, t1 + off, -1.0f, r, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vexp(t1 + off, t1 + off, r, 1, 1, 8, 8);
        vexp(t2 + off, t2 + off, r, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(x + off, t1 + off, t2 + off, r, 1, 1, 1, 8, 8, 8);
        vadd(t1 + off, t1 + off, t2 + off, r, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(x + off, x + off, t1 + off, r, 1, 1, 1, 8, 8, 8);
        off += (left >= 64) ? (r * 64) : left;
    }
}

__aicore__ __attribute__((always_inline)) inline void vact_f32(
    __ubuf__ float* x, __ubuf__ float* t1, __ubuf__ float* t2, int32_t cnt, int32_t act)
{
    set_mask_norm();
    if (act == 0) {
        vact_relu_f32(x, cnt);
        return;
    }
    vact_tanh_f32(x, t1, t2, cnt);
}

__aicore__ __attribute__((always_inline)) inline void gemm_brcb_k16_f32(
    __ubuf__ float* C, const __ubuf__ float* A, const __ubuf__ float* B,
    __ubuf__ float* uP, int32_t M, bool accum)
{
    uint8_t rM = (uint8_t)M;
    uint8_t r8 = (uint8_t)(M * 2);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vbrcb((__ubuf__ uint32_t*)(uP + 0), (__ubuf__ uint32_t*)A, 2, 16, r8);
    vbrcb((__ubuf__ uint32_t*)(uP + 8), (__ubuf__ uint32_t*)A, 2, 16, r8);
    pipe_barrier(PIPE_V);
    __ubuf__ float* b0 = const_cast<__ubuf__ float*>(B);
    vmul(uP + 0, uP + 0, b0 + 0, rM, 1, 1, 1, 32, 32, 0);
    vmul(uP + 64, uP + 64, b0 + 64, rM, 1, 1, 1, 32, 32, 0);
    vmul(uP + 128, uP + 128, b0 + 128, rM, 1, 1, 1, 32, 32, 0);
    vmul(uP + 192, uP + 192, b0 + 192, rM, 1, 1, 1, 32, 32, 0);
    pipe_barrier(PIPE_V);
    vadd(uP + 0, uP + 0, uP + 128, rM, 1, 1, 1, 32, 32, 32);
    vadd(uP + 64, uP + 64, uP + 192, rM, 1, 1, 1, 32, 32, 32);
    pipe_barrier(PIPE_V);
    vadd(uP + 0, uP + 0, uP + 64, rM, 1, 1, 1, 32, 32, 32);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, (1ULL << 32) - 1ULL);
    vadd(uP + 0, uP + 0, uP + 32, rM, 1, 1, 1, 32, 32, 32);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, (1ULL << 16) - 1ULL);
    if (!accum) {
        vadd(C, uP + 0, uP + 16, rM, 1, 1, 1, 2, 32, 32);
    } else {
        vadd(uP, uP + 0, uP + 16, rM, 1, 1, 1, 32, 32, 32);
        pipe_barrier(PIPE_V);
        vadd(C, C, uP, rM, 1, 1, 1, 2, 2, 32);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void gemm_brcb_reduce_k8_f32(
    __ubuf__ float* C, __ubuf__ float* uP, uint8_t rM, uint8_t nblk,
    uint8_t srep, int32_t Npad, bool first_write)
{
    int32_t h4 = 4 * Npad;
    for (int32_t c0 = 0; c0 < h4; c0 += 64) {
        set_mask_len((c0 + 64 <= h4) ? 64 : (h4 - c0));
        vadd(uP + c0, uP + c0, uP + h4 + c0, rM, 1, 1, 1, srep, srep, srep);
    }
    pipe_barrier(PIPE_V);
    int32_t h2 = 2 * Npad;
    for (int32_t c0 = 0; c0 < h2; c0 += 64) {
        set_mask_len((c0 + 64 <= h2) ? 64 : (h2 - c0));
        vadd(uP + c0, uP + c0, uP + h2 + c0, rM, 1, 1, 1, srep, srep, srep);
    }
    pipe_barrier(PIPE_V);
    set_mask_len(Npad);
    if (first_write) {
        vadd(C, uP, uP + Npad, rM, 1, 1, 1, nblk, srep, srep);
    } else {
        vadd(uP, uP, uP + Npad, rM, 1, 1, 1, srep, srep, srep);
        pipe_barrier(PIPE_V);
        vadd(C, C, uP, rM, 1, 1, 1, nblk, nblk, srep);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void gemm_brcb_f32(
    __ubuf__ float* C, const __ubuf__ float* A, const __ubuf__ float* B,
    __ubuf__ float* uAk, __ubuf__ float* uP,
    int32_t M, int32_t K, int32_t Kpad, int32_t Npad, bool accum)
{
    if (K == 16 && Kpad == 16 && Npad == 16 && M <= 120) {
        gemm_brcb_k16_f32(C, A, B, uP, M, accum);
        return;
    }
    uint8_t rM = (uint8_t)M;
    uint8_t kblk = (uint8_t)(Kpad >> 3);
    uint8_t nblk = (uint8_t)(Npad >> 3);
    uint8_t srep = (uint8_t)(8 * nblk);
    int32_t slice_el = 8 * Npad;
    for (int32_t kb = 0; kb < K; kb += 8) {
        int32_t kc = (kb + 8 <= K) ? 8 : (K - kb);
        if (kc < 8) {
            vfill_f32(uAk, 0.0f, M * 8);
            pipe_barrier(PIPE_V);
        }
        set_mask_len(kc);
        vadds(uAk, const_cast<__ubuf__ float*>(A + kb), 0.0f, rM, 1, 1, 1, kblk);
        pipe_barrier(PIPE_V);
        set_mask_norm();
        set_vector_mask(0, ~0ULL);
        for (int32_t nb = 0; nb < nblk; ++nb) {
            vbrcb((__ubuf__ uint32_t*)(uP + nb * 8), (__ubuf__ uint32_t*)uAk, nblk, srep, rM);
        }
        pipe_barrier(PIPE_V);
        __ubuf__ float* bk = const_cast<__ubuf__ float*>(B + kb * Npad);
        for (int32_t c0 = 0; c0 < slice_el; c0 += 64) {
            vmul(uP + c0, uP + c0, bk + c0, rM, 1, 1, 1, srep, srep, 0);
        }
        pipe_barrier(PIPE_V);
        gemm_brcb_reduce_k8_f32(C, uP, rM, nblk, srep, Npad, !accum && kb == 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void idx_to_byte_off(
    __ubuf__ uint32_t* u_off, __ubuf__ float* u_tmp, const __ubuf__ int32_t* u_idx,
    int32_t cnt, int32_t row_bytes)
{
    int32_t rep = (cnt + 63) >> 6;
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vconv_s322f32(u_tmp, const_cast<__ubuf__ int32_t*>(u_idx), (uint8_t)rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(u_tmp, u_tmp, (float)row_bytes, (uint8_t)rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32r((__ubuf__ int32_t*)u_off, u_tmp, (uint8_t)rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void vec_build_iota_u32(
    __ubuf__ uint32_t* u_iota, __ubuf__ float* u_f, int32_t E)
{
    for (int32_t j = 0; j < 8; ++j) {
        u_f[j] = (float)j;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    set_mask_norm();
    set_vector_mask(0, (1ULL << 8) - 1ULL);
    vadds(u_f + 8, u_f, 8.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (E > 16) {
        set_vector_mask(0, (1ULL << 16) - 1ULL);
        vadds(u_f + 16, u_f, 16.0f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (E > 32) {
        set_vector_mask(0, (1ULL << 32) - 1ULL);
        vadds(u_f + 32, u_f, 32.0f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    set_vector_mask(0, ~0ULL);
    if (E > 64) {
        vadds(u_f + 64, u_f, 64.0f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (E > 128) {
        vadds(u_f + 128, u_f, 128.0f, 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    uint8_t rep = (uint8_t)((E + 63) >> 6);
    vconv_f322s32r((__ubuf__ int32_t*)u_iota, u_f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void vec_range_mask_u16(
    __ubuf__ uint8_t* u_m0, __ubuf__ uint8_t* u_m1, __ubuf__ float* u_df,
    const __ubuf__ int32_t* u_edst, int32_t E, int32_t lo, int32_t hi)
{
    uint8_t rep = (uint8_t)((E + 63) >> 6);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vconv_s322f32(u_df, const_cast<__ubuf__ int32_t*>(u_edst), rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(u_m0, u_df, (float)lo, rep, 1, 1, 8, 8);
    vcmpvs_lt(u_m1, u_df, (float)hi, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, ~0ULL);
    vnot((__ubuf__ uint16_t*)u_m0, (__ubuf__ uint16_t*)u_m0, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand((__ubuf__ uint16_t*)u_m1, (__ubuf__ uint16_t*)u_m1, (__ubuf__ uint16_t*)u_m0,
         1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void vgather_rows_f32(
    __ubuf__ float* u_dst, const __ubuf__ float* u_tab,
    const __ubuf__ uint32_t* u_byte_off, int32_t cnt, int32_t d_stride)
{
    int32_t nblk = d_stride >> 3;
    int32_t rep = (cnt + 7) >> 3;
    uint16_t rstd = (uint16_t)d_stride;
    uint8_t bstd = (uint8_t)nblk;
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    for (int32_t b = 0; b < nblk; ++b) {
        vgatherb((__ubuf__ uint32_t*)(u_dst + b * 8),
                 const_cast<__ubuf__ uint32_t*>(u_byte_off),
                 (uint32_t)(uintptr_t)(u_tab + b * 8),
                 rstd, bstd, (uint8_t)rep);
    }
}

template <int32_t ACT>
__aicore__ __attribute__((always_inline)) inline void ls_vact32_t(
    __ubuf__ float* x, __ubuf__ float* t1, __ubuf__ float* t2, int32_t nrows)
{
    uint8_t r = (uint8_t)((nrows + 1) >> 1);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    if (ACT == 0) {
        vmaxs(x, x, 0.0f, r, 1, 1, 8, 8);
    } else {
        vmins(t1, x, 10.0f, r, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmaxs(t1, t1, -10.0f, r, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(t2, t1, -1.0f, r, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vexp(t1, t1, r, 1, 1, 8, 8);
        vexp(t2, t2, r, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(x, t1, t2, r, 1, 1, 1, 8, 8, 8);
        vadd(t1, t1, t2, r, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(x, x, t1, r, 1, 1, 1, 8, 8, 8);
    }
}

#endif

#ifdef __DAV_C220_CUBE__

__aicore__ __attribute__((always_inline)) inline void f32_load_l0a(
    __ca__ float* dst, __cbuf__ float* src, uint32_t M_pad, uint32_t K_pad)
{
    const uint32_t m_strips = M_pad >> 4;
    const uint32_t k_blocks = K_pad >> 3;
    for (int32_t s = static_cast<int32_t>(m_strips) - 1; s >= 0; --s) {
        const uint32_t u = static_cast<uint32_t>(s);
        load_cbuf_to_ca(dst + u * (k_blocks << 7), src + (u << 7), 0,
                        static_cast<uint8_t>(k_blocks), static_cast<uint16_t>(m_strips),
                        0, 0, false, inc);
    }
}

#endif

}  // namespace mesh_mp_aiv

#endif  // MESH_MP_AIV_UTILS_H
