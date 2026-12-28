/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef FFT3D_SMALL_B_H
#define FFT3D_SMALL_B_H

#include "fft3d_common.h"

namespace ls_fft156 {
namespace SmallVolUnit {
#ifdef __DAV_C220_VEC__

static __aicore__ inline void pl8_s8(__ubuf__ float* re_p, __ubuf__ float* ws) {
    __ubuf__ float* im_p = re_p + 64;
    float kh = K_SQ2H_156;
    __ubuf__ float* sr = ws + 0;    __ubuf__ float* dr = ws + 128;  __ubuf__ float* di = ws + 192;
    __ubuf__ float* e0r = ws + 256; __ubuf__ float* e2r = ws + 384; __ubuf__ float* e2i = ws + 448;
    __ubuf__ float* e1r = ws + 512; __ubuf__ float* e1i = ws + 576;
    __ubuf__ float* e3r = ws + 640; __ubuf__ float* e3i = ws + 704;
    __ubuf__ float* q1r = ws + 768; __ubuf__ float* q1i = ws + 832;
    __ubuf__ float* q3r = ws + 896; __ubuf__ float* q3i = ws + 960;
    vu::vmk(0xFFFFFFFFULL, 0);
    vu::a3(2, 8, 8, 8, re_p, re_p + 32, sr);
    vu::s3b(2, 8, 8, 8, re_p, re_p + 32, dr);
    vu::vmk(0xFFFFULL, 0);
    vu::a3(2, 8, 8, 8, sr, sr + 16, e0r);
    vu::s3(2, 8, 8, 8, sr, sr + 16, e2r);
    vu::a3(1, 8, 8, 8, dr, di + 16, e1r);
    vu::s3(1, 8, 8, 8, dr, di + 16, e3r);
    vu::s3(1, 8, 8, 8, di, dr + 16, e1i);
    vu::a3b(1, 8, 8, 8, di, dr + 16, e3i);
    vu::vmk(0xFFULL, 0);
    vu::a3(2, 8, 8, 8, e0r, e0r + 8, re_p + 0);
    vu::s3(2, 8, 8, 8, e0r, e0r + 8, re_p + 32);
    vu::as(2, 8, 8, 0.0f, e1r, re_p + 8);
    vu::as(2, 8, 8, 0.0f, e1r, re_p + 40);
    vu::as(2, 8, 8, 0.0f, e3r, re_p + 24);
    vu::as(2, 8, 8, 0.0f, e3r, re_p + 56);
    vu::a3(1, 8, 8, 8, e2r, e2i + 8, re_p + 16);
    vu::s3(1, 8, 8, 8, e2r, e2i + 8, re_p + 48);
    vu::s3(1, 8, 8, 8, e2i, e2r + 8, im_p + 16);
    vu::a3(1, 8, 8, 8, e2i, e2r + 8, im_p + 48);
    vu::a3(1, 8, 8, 8, e1r + 8, e1i + 8, q1r);
    vu::s3(1, 8, 8, 8, e1i + 8, e1r + 8, q1i);
    vu::s3(1, 8, 8, 8, e3i + 8, e3r + 8, q3r);
    vu::a3b(1, 8, 8, 8, e3r + 8, e3i + 8, q3i);
    vu::ax(2, 8, 8, kh, q1r, re_p + 8);
    vu::ax(2, 8, 8, -kh, q1r, re_p + 40);
    vu::ax(1, 8, 8, kh, q3r, re_p + 24);
    vu::ax(1, 8, 8, -kh, q3r, re_p + 56);
    vu::ax(1, 8, 8, -kh, q3i, im_p + 24);
    vu::ax(1, 8, 8, kh, q3i, im_p + 56);
    vu::bv();
}

static __aicore__ inline void pl8_init_va(
    __ubuf__ float* reA, __ubuf__ float* imA,
    __ubuf__ float* reB, __ubuf__ float* imB, __ubuf__ float* io, bool is_inv)
{
    uint64_t s[16];
    uint64_t d[16];
    #pragma unroll
    for (int32_t r = 0; r < 8; ++r) {
        s[r] = reinterpret_cast<uint64_t>(reA + r * 8);
        s[8 + r] = reinterpret_cast<uint64_t>(imA + r * 8);
        d[2 * r] = reinterpret_cast<uint64_t>(reB + r * 8);
        d[2 * r + 1] = reinterpret_cast<uint64_t>(imB + r * 8);
    }
    load_va_regs(d, s, false);
    __ubuf__ float* out_r = is_inv ? imB : reB;
    __ubuf__ float* out_i = is_inv ? reB : imB;
    #pragma unroll
    for (int32_t z = 0; z < 8; ++z) {
        s[2 * z] = reinterpret_cast<uint64_t>(out_r + z * 8);
        s[2 * z + 1] = reinterpret_cast<uint64_t>(out_i + z * 8);
        d[2 * z] = reinterpret_cast<uint64_t>(io + z * 16);
        d[2 * z + 1] = reinterpret_cast<uint64_t>(io + z * 16 + 8);
    }
    load_va_regs(d, s, true);
}

template<bool Solo>
static __aicore__ inline void do_plane8(
    __gm__ float* gIn, __gm__ float* gOut, int32_t nB, uint32_t cBits, float kNorm)
{
    const int32_t cid = Solo ? 0 : static_cast<int32_t>(get_block_idx());
    const int32_t ncores = Solo ? 1 : static_cast<int32_t>(get_block_num());
    if (!Solo && cid >= nB) { return; }
    const bool run_y = (cBits & 2u) != 0u;
    const bool run_z = (cBits & 4u) != 0u;
    const bool is_inv = (cBits & 8u) != 0u;
    const bool do_scl = (cBits & 16u) != 0u;
    __ubuf__ float* ws = ub_f32(0);
    __ubuf__ float* reB = ub_f32(4608);
    __ubuf__ float* imB = ub_f32(4864);
    __ubuf__ float* reA = ub_f32(5120);
    __ubuf__ float* imA = ub_f32(5376);
    __ubuf__ float* io = ub_f32(6144);
    vu::ld(1, 16, 0, 0, gIn + static_cast<int64_t>(cid) * 128, io);
    vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    pl8_init_va(reA, imA, reB, imB, io, is_inv);
    for (int32_t b = cid; b < nB; b += ncores) {
        if (b > cid) {
            vu::ld(1, 16, 0, 0, gIn + static_cast<int64_t>(b) * 128, io);
            vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        }
        vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        vu::vmk(~0ULL, 0);
        auto* ur = reinterpret_cast<__ubuf__ uint32_t*>(is_inv ? imA : reA);
        auto* ui = reinterpret_cast<__ubuf__ uint32_t*>(is_inv ? reA : imA);
        auto* us = reinterpret_cast<__ubuf__ uint32_t*>(io);
        vreducev2(ur, us, reinterpret_cast<__ubuf__ uint32_t*>(reA), 2, 1, 1, 8, 0);
        vreducev2(ui, us, reinterpret_cast<__ubuf__ uint32_t*>(imA), 2, 1, 2, 8, 0);
        vu::bv();
        if (run_y) { pl8_s8(reA, ws); }
        scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
        vu::bv();
        if (run_z) { pl8_s8(reB, ws); }
        scatter_vnchwconv_b32(VA4, VA6, 1, 0, 0);
        if (do_scl) { vu::bv(); vu::vmk(~0ULL, 0); vu::ms(2, 8, 8, kNorm, io, io); }
        vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID0);
        vu::st(1, 16, 0, 0, io, gOut + static_cast<int64_t>(b) * 128);
        if (b + ncores < nB) { vu::sy<PIPE_MTE3, PIPE_MTE2>(EVENT_ID0); }
    }
}

static __aicore__ inline void r46_s6(__ubuf__ float* reA, __ubuf__ float* imA, __ubuf__ float* ws) {
    __ubuf__ float* e0 = ws + 0 * 80; __ubuf__ float* e1 = ws + 1 * 80; __ubuf__ float* e2 = ws + 2 * 80;
    __ubuf__ float* d0 = ws + 3 * 80; __ubuf__ float* d1 = ws + 4 * 80; __ubuf__ float* d2 = ws + 5 * 80;
    __ubuf__ float* sa = ws + 6 * 80; __ubuf__ float* da = ws + 7 * 80;
    __ubuf__ float* db = ws + 8 * 80; __ubuf__ float* sb = ws + 9 * 80;
    vu::vmk(0xFFFFFFFFULL, 0);
    vadd(e0, reA + 0, reA + 24, 2, 1, 6, 6, 4, 24, 24);
    vadd(e1, reA + 8, reA + 32, 2, 1, 6, 6, 4, 24, 24);
    vadd(e2, reA + 16, reA + 40, 2, 1, 6, 6, 4, 24, 24);
    vsub(d0, reA + 0, reA + 24, 2, 1, 6, 6, 4, 24, 24);
    vsub(d1, reA + 8, reA + 32, 2, 1, 6, 6, 4, 24, 24);
    vsub(d2, reA + 16, reA + 40, 2, 1, 6, 6, 4, 24, 24);
    vu::bv();
    vu::vmk(~0ULL, 0);
    vu::a3(1, 8, 8, 8, e1, e2, sa);
    vu::a3(1, 8, 8, 8, d1, d2, sb);
    vu::s3(1, 8, 8, 8, e1, e2, da);
    vu::s3b(1, 8, 8, 8, d1, d2, db);
    vu::a3(1, 8, 8, 8, e0, sa, e1);
    vu::s3(1, 8, 8, 8, d0, db, d1);
    vu::ms(1, 8, 8, -K_S60_156, da, e2);
    vu::ms(1, 8, 8, -K_S60_156, sb, d2);
    vu::ax(1, 8, 8, -0.5f, sa, e0);
    vu::ax(1, 8, 8, 0.5f, db, d0);
    vu::bv();
    vu::vmk(0xFFFFFFFFULL, 0);
    vadds(reA + 0, e1, 0.0f, 2, 6, 1, 24, 4);
    vadds(reA + 24, d1, 0.0f, 2, 6, 1, 24, 4);
    vsub(reA + 16, e0, e2 + 32, 1, 6, 1, 1, 8, 8, 8);
    vadd(reA + 32, e0, e2 + 32, 1, 6, 1, 1, 8, 8, 8);
    vsub(reA + 8, d0, d2 + 32, 1, 6, 1, 1, 8, 8, 8);
    vadd(reA + 40, d0, d2 + 32, 1, 6, 1, 1, 8, 8, 8);
    vadd(imA + 16, e0 + 32, e2, 1, 6, 1, 1, 8, 8, 8);
    vsub(imA + 32, e0 + 32, e2, 1, 6, 1, 1, 8, 8, 8);
    vadd(imA + 8, d0 + 32, d2, 1, 6, 1, 1, 8, 8, 8);
    vsub(imA + 40, d0 + 32, d2, 1, 6, 1, 1, 8, 8, 8);
    vu::bv();
}

static __aicore__ inline void r46_init_va(
    __ubuf__ float* ws, __ubuf__ float* reA, __ubuf__ float* imA, __ubuf__ float* io, bool is_inv)
{
    uint64_t s1[16];
    uint64_t d1[16];
    uint64_t d2[16];
    __ubuf__ float* out_r = is_inv ? imA : reA;
    __ubuf__ float* out_i = is_inv ? reA : imA;
    for (int32_t k = 0; k < 8; ++k) {
        s1[k] = reinterpret_cast<uint64_t>(out_r + k * 8);
        s1[8 + k] = reinterpret_cast<uint64_t>(out_i + k * 8);
        d1[2 * k] = reinterpret_cast<uint64_t>(ws + k * 16);
        d1[2 * k + 1] = reinterpret_cast<uint64_t>(ws + k * 16 + 8);
        d2[2 * k] = reinterpret_cast<uint64_t>(io + k * 16);
        d2[2 * k + 1] = reinterpret_cast<uint64_t>(io + k * 16 + 8);
    }
    load_va_regs(d1, s1, false);
    load_va_regs(d2, d1, true);
}

static __aicore__ inline void do_rect4x6(
    __gm__ float* gIn, __gm__ float* gOut, int32_t nB, uint32_t cBits, float kNorm)
{
    const int32_t cid = static_cast<int32_t>(get_block_idx());
    const int32_t ncores = static_cast<int32_t>(get_block_num());
    if (cid >= nB) { return; }
    const bool run_x = (cBits & 1u) != 0u;
    const bool run_y = (cBits & 2u) != 0u;
    const bool is_inv = (cBits & 8u) != 0u;
    const bool do_scl = (cBits & 16u) != 0u;
    __ubuf__ float* ws = ub_f32(0);
    __ubuf__ float* reA = ub_f32(4096);
    __ubuf__ float* imA = ub_f32(4864);
    __ubuf__ float* io = ub_f32(6144);
    vu::ld(1, 48, 0, 0, gIn + static_cast<int64_t>(cid) * 384, io);
    vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    r46_init_va(ws, reA, imA, io, is_inv);
    for (int32_t b = cid; b < nB; b += ncores) {
        if (b > cid) {
            vu::ld(1, 48, 0, 0, gIn + static_cast<int64_t>(b) * 384, io);
            vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        }
        vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        vu::vmk(~0ULL, 0);
        auto* ur = reinterpret_cast<__ubuf__ uint32_t*>(is_inv ? imA : reA);
        auto* ui = reinterpret_cast<__ubuf__ uint32_t*>(is_inv ? reA : imA);
        auto* us = reinterpret_cast<__ubuf__ uint32_t*>(io);
        vreducev2(ur, us, reinterpret_cast<__ubuf__ uint32_t*>(reA), 6, 1, 1, 8, 0);
        vreducev2(ui, us, reinterpret_cast<__ubuf__ uint32_t*>(imA), 6, 1, 2, 8, 0);
        vu::bv();
        if (run_x) { rad4_packed<48, 24>(reA, ws, (1ULL << 48) - 1ULL); }
        if (run_y) { r46_s6(reA, imA, ws); }
        if (do_scl) { vu::vmk(~0ULL, 0); vu::ms(6, 8, 8, kNorm, reA, reA); vu::bv(); }
        scatter_vnchwconv_b32(VA0, VA2, 3, 16, 8);
        vu::bv();
        scatter_vnchwconv_b32(VA4, VA6, 3, 16, 16);
        vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID0);
        vu::st(1, 48, 0, 0, io, gOut + static_cast<int64_t>(b) * 384);
        if (b + ncores < nB) { vu::sy<PIPE_MTE3, PIPE_MTE2>(EVENT_ID0); }
    }
}

#endif  // __DAV_C220_VEC__

}  // namespace SmallVolUnit
}  // namespace ls_fft156

#endif  // FFT3D_SMALL_B_H
