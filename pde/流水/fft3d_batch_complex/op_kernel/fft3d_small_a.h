/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef FFT3D_SMALL_A_H
#define FFT3D_SMALL_A_H

#include "fft3d_common.h"

namespace ls_fft156 {
namespace SmallVolUnit {

#ifdef __DAV_C220_VEC__
template<int32_t StrideM, uint8_t RiBlk>
static __aicore__ inline void rad4_packed(__ubuf__ float* re_p, __ubuf__ float* ws, uint64_t vmask) {
    __ubuf__ float* im_p = re_p + static_cast<int32_t>(RiBlk) * 8;
    vu::vmk(vmask, 0);
    __ubuf__ float* u0r = ws + 0;
    __ubuf__ float* u1r = ws + 128;
    __ubuf__ float* u1i = ws + 192;
    __ubuf__ float* v0r = ws + 320;
    __ubuf__ float* v1r = ws + 448;
    __ubuf__ float* v1i = ws + 512;
    vu::a3(2, 8, RiBlk, RiBlk, re_p, re_p + 2 * StrideM, u0r);
    vu::a3(2, 8, RiBlk, RiBlk, re_p + StrideM, re_p + 3 * StrideM, v0r);
    vu::s3(2, 8, RiBlk, RiBlk, re_p, re_p + 2 * StrideM, u1r);
    vu::s3b(2, 8, RiBlk, RiBlk, re_p + StrideM, re_p + 3 * StrideM, v1r);
    vu::a3(2, RiBlk, 8, 8, u0r, v0r, re_p + 0 * StrideM);
    vu::s3(2, RiBlk, 8, 8, u0r, v0r, re_p + 2 * StrideM);
    vu::a3(1, 8, 8, 8, u1r, v1i, re_p + 1 * StrideM);
    vu::s3(1, 8, 8, 8, u1r, v1i, re_p + 3 * StrideM);
    vu::s3(1, 8, 8, 8, u1i, v1r, im_p + 1 * StrideM);
    vu::a3b(1, 8, 8, 8, u1i, v1r, im_p + 3 * StrideM);
}

static __aicore__ __attribute__((always_inline)) inline void vol8_s8_tail(
    __ubuf__ float* dst_r, __ubuf__ float* dst_i, __ubuf__ float* ws, bool do_scl, float kNorm)
{
    constexpr int32_t out_s = 72;
    __ubuf__ float* p0r = ws + 0;    __ubuf__ float* p0i = ws + 128;
    __ubuf__ float* e0r = ws + 1152;
    __ubuf__ float* e2r = ws + 1408; __ubuf__ float* e2i = ws + 1536;
    __ubuf__ float* o1r = ws + 1664; __ubuf__ float* o1i = ws + 1728;
    __ubuf__ float* o3r = ws + 1792; __ubuf__ float* o3i = ws + 1856;
    vu::a3(2, 88, 16, 16, e0r, e0r + 64, dst_r + 0 * out_s);
    vu::s3(2, 88, 16, 16, e0r, e0r + 64, dst_r + 4 * out_s);
    vu::a3(1, 8, 8, 8, e2r, e2i + 64, dst_r + 2 * out_s);
    vu::s3(1, 8, 8, 8, e2r, e2i + 64, dst_r + 6 * out_s);
    vu::s3(1, 8, 8, 8, e2i, e2r + 64, dst_i + 2 * out_s);
    vu::a3(1, 8, 8, 8, e2i, e2r + 64, dst_i + 6 * out_s);
    vu::a3(1, 8, 8, 8, o1r, o1i, p0r);
    vu::s3(1, 8, 8, 8, o1i, o1r, p0r + 64);
    vu::s3(1, 8, 8, 8, o3i, o3r, p0i);
    vu::a3(1, 8, 8, 8, o3i, o3r, p0i + 64);
    if (do_scl) {
        vu::ms(4, 18, 18, kNorm, dst_r + 1 * out_s, dst_r + 1 * out_s);
        vu::ms(4, 18, 18, kNorm, dst_i + 1 * out_s, dst_i + 1 * out_s);
    }
    vu::bv();
    float kh = do_scl ? (K_SQ2H_156 * kNorm) : K_SQ2H_156;
    float nkh = -kh;
    vu::ax(2, 88, 8, kh, p0r, dst_r + 1 * out_s);
    vu::ax(2, 88, 8, nkh, p0r, dst_r + 5 * out_s);
    vu::ax(1, 8, 8, kh, p0i, dst_r + 3 * out_s);
    vu::ax(1, 8, 8, nkh, p0i, dst_r + 7 * out_s);
    vu::ax(1, 8, 8, nkh, p0i + 64, dst_i + 3 * out_s);
    vu::ax(1, 8, 8, kh, p0i + 64, dst_i + 7 * out_s);
    if (do_scl) {
        vu::ms(4, 18, 18, kNorm, dst_r + 0 * out_s, dst_r + 0 * out_s);
        vu::ms(4, 18, 18, kNorm, dst_i + 0 * out_s, dst_i + 0 * out_s);
    }
}

static __aicore__ inline void vol8_s8(
    __ubuf__ float* dst_r, __ubuf__ float* dst_i,
    __ubuf__ float* src_r, __ubuf__ float* src_i,
    __ubuf__ float* ws, bool pass0, bool do_scl, float kNorm)
{
    const uint8_t st = pass0 ? 8 : 10;
    const int32_t r2 = static_cast<int32_t>(st) << 4;
    constexpr int32_t out_s = 72;
    __ubuf__ float* p0r = ws + 0;    __ubuf__ float* p0i = ws + 128;
    __ubuf__ float* p1r = ws + 256;  __ubuf__ float* p1i = ws + 384;
    __ubuf__ float* p2r = ws + 576;  __ubuf__ float* p2i = ws + 704;
    __ubuf__ float* p3r = ws + 832;  __ubuf__ float* p3i = ws + 960;
    __ubuf__ float* e0r = ws + 1152; __ubuf__ float* e2r = ws + 1408;
    __ubuf__ float* o1r = ws + 1664; __ubuf__ float* o1i = ws + 1728;
    __ubuf__ float* o3r = ws + 1792; __ubuf__ float* o3i = ws + 1856;
    vu::a3(2, 8, st, st, src_r, src_r + 320, p0r);
    vu::s3(2, 8, st, st, src_r, src_r + 320, p1r);
    vu::a3(2, 8, st, st, src_r + r2, src_r + 320 + r2, p2r);
    vu::s3(2, 8, st, st, src_r + r2, src_r + 320 + r2, p3r);
    vu::a3(2, 8, st, st, src_i, src_i + 320, p0i);
    vu::s3(2, 8, st, st, src_i, src_i + 320, p1i);
    vu::a3(2, 8, st, st, src_i + r2, src_i + 320 + r2, p2i);
    vu::s3b(2, 8, st, st, src_i + r2, src_i + 320 + r2, p3i);

    vu::a3(4, 8, 8, 8, p0r, p2r, e0r);
    vu::s3(4, 8, 8, 8, p0r, p2r, e2r);
    vu::a3(1, 8, 8, 8, p1r + 64, p3i + 64, o1r);
    vu::s3(1, 8, 8, 8, p1r + 64, p3i + 64, o3r);
    vu::s3(1, 8, 8, 8, p1i + 64, p3r + 64, o1i);
    vu::a3(1, 8, 8, 8, p1i + 64, p3r + 64, o3i);
    vu::a3(2, 36, 0, 0, p1r, p3i, dst_r + 1 * out_s);
    vu::s3(2, 36, 0, 0, p1r, p3i, dst_r + 3 * out_s);
    vu::s3(2, 36, 0, 0, p1i, p3r, dst_i + 1 * out_s);
    vu::a3b(2, 36, 0, 0, p1i, p3r, dst_i + 3 * out_s);
    vol8_s8_tail(dst_r, dst_i, ws, do_scl, kNorm);
}

static __aicore__ inline void vol8_init_va(
    __ubuf__ float* reA, __ubuf__ float* imA,
    __ubuf__ float* reB, __ubuf__ float* imB, __ubuf__ float* io, bool is_inv)
{
    uint64_t vs[16];
    uint64_t vd[16];
    #pragma unroll
    for (int32_t r = 0; r < 8; ++r) {
        vs[r] = reinterpret_cast<uint64_t>(reB + r * 72);
        vs[8 + r] = reinterpret_cast<uint64_t>(imB + r * 72);
        vd[2 * r] = reinterpret_cast<uint64_t>(reA + r * 8);
        vd[2 * r + 1] = reinterpret_cast<uint64_t>(imA + r * 8);
    }
    load_va_regs(vd, vs, false);
    __ubuf__ float* out_r = is_inv ? imB : reB;
    __ubuf__ float* out_i = is_inv ? reB : imB;
    #pragma unroll
    for (int32_t z = 0; z < 8; ++z) {
        vs[2 * z] = reinterpret_cast<uint64_t>(out_r + z * 72);
        vs[2 * z + 1] = reinterpret_cast<uint64_t>(out_i + z * 72);
        vd[2 * z] = reinterpret_cast<uint64_t>(io + z * 16);
        vd[2 * z + 1] = reinterpret_cast<uint64_t>(io + z * 16 + 8);
    }
    load_va_regs(vd, vs, true);
}

template<bool Solo>
static __aicore__ inline void do_vol8(
    __gm__ float* gIn, __gm__ float* gOut, int32_t nB, uint32_t cBits, float kNorm)
{
    const int32_t cid = Solo ? 0 : static_cast<int32_t>(get_block_idx());
    const int32_t ncores = Solo ? 1 : static_cast<int32_t>(get_block_num());
    if (!Solo && cid >= nB) { return; }
    const bool is_inv = (cBits & 8u) != 0u;
    const bool do_scl = (cBits & 16u) != 0u;
    __ubuf__ float* ws = ub_f32(0);
    __ubuf__ float* reB = ub_f32(8192);
    __ubuf__ float* imB = ub_f32(11008);
    __ubuf__ float* reA = ub_f32(13824);
    __ubuf__ float* imA = ub_f32(16640);
    __ubuf__ float* io = ub_f32(19968);
    vu::ld(1, 128, 0, 0, gIn + static_cast<int64_t>(cid) * 1024, io);
    vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    vol8_init_va(reA, imA, reB, imB, io, is_inv);
    vu::vmk(~0ULL, 0);
    for (int32_t b = cid; b < nB; b += ncores) {
        if (b > cid) {
            vu::ld(1, 128, 0, 0, gIn + static_cast<int64_t>(b) * 1024, io);
            vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        }
        vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        __ubuf__ uint32_t* ur = reinterpret_cast<__ubuf__ uint32_t*>(is_inv ? imA : reA);
        __ubuf__ uint32_t* ui = reinterpret_cast<__ubuf__ uint32_t*>(is_inv ? reA : imA);
        __ubuf__ uint32_t* us = reinterpret_cast<__ubuf__ uint32_t*>(io);
        vreducev2(ur, us, ur, 8, 1, 1, 8, 0);
        vreducev2(ur + 320, us + 512, ur, 8, 1, 1, 8, 0);
        vreducev2(ui, us, ui, 8, 1, 2, 8, 0);
        vreducev2(ui + 320, us + 512, ui, 8, 1, 2, 8, 0);
        vu::bv();
        #pragma nounroll
        for (int32_t ax = 0; ax < 3; ++ax) {
            vol8_s8(reB, imB, reA, imA, ws, ax == 0, (ax == 2) && do_scl, kNorm);
            vu::bv();
            if (ax < 2) { scatter_vnchwconv_b32(VA0, VA2, 8, 10, 1); vu::bv(); }
        }
        scatter_vnchwconv_b32(VA4, VA6, 8, 16, 1);
        vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID0);
        vu::st(1, 128, 0, 0, io, gOut + static_cast<int64_t>(b) * 1024);
        if (b + ncores < nB) { vu::sy<PIPE_MTE3, PIPE_MTE2>(EVENT_ID0); }
    }
}

static __aicore__ inline void vol4_init_va(
    __ubuf__ float* ws, __ubuf__ float* reA, __ubuf__ float* imA, __ubuf__ float* io, bool is_inv)
{
    uint64_t vd[16];
    uint64_t vs[16];
    for (int32_t m = 0; m < 16; ++m) { vs[m] = reinterpret_cast<uint64_t>(ws + m * 8); }
    for (int32_t z = 0; z < 4; ++z) {
        vd[2 * z] = reinterpret_cast<uint64_t>(reA + z * 8);
        vd[2 * z + 1] = reinterpret_cast<uint64_t>(imA + z * 8);
        vd[8 + 2 * z] = reinterpret_cast<uint64_t>(reA + 32 + z * 8);
        vd[8 + 2 * z + 1] = reinterpret_cast<uint64_t>(imA + 32 + z * 8);
    }
    load_va_regs(vd, vs, false);
    __ubuf__ float* out_r = is_inv ? imA : reA;
    __ubuf__ float* out_i = is_inv ? reA : imA;
    for (int32_t z = 0; z < 4; ++z) {
        vs[2 * z] = reinterpret_cast<uint64_t>(out_r + z * 16);
        vs[2 * z + 1] = reinterpret_cast<uint64_t>(out_i + z * 16);
        vs[8 + 2 * z] = reinterpret_cast<uint64_t>(out_r + z * 16 + 8);
        vs[8 + 2 * z + 1] = reinterpret_cast<uint64_t>(out_i + z * 16 + 8);
    }
    for (int32_t c = 0; c < 8; ++c) {
        const int32_t ylo = c >> 2;
        const int32_t xx = c & 3;
        vd[2 * c] = reinterpret_cast<uint64_t>(io + (xx * 4 + ylo) * 8);
        vd[2 * c + 1] = reinterpret_cast<uint64_t>(io + (xx * 4 + ylo + 2) * 8);
    }
    load_va_regs(vd, vs, true);
}

static __aicore__ inline void vol4_one_body(
    __ubuf__ float* reA, __ubuf__ float* imA,
    __ubuf__ float* reB, __ubuf__ float* imB, __ubuf__ float* ws, bool do_scl, float kNorm)
{
    rad4_packed<16, 8>(reA, ws, 0xFFFFULL);
    vu::vmk(0xFFFFFFFFULL, 0);
    vadd(ws + 0, reA, reA + 8, 2, 1, 2, 2, 8, 8, 8);
    vsub(ws + 32, reA, reA + 8, 2, 1, 2, 2, 8, 8, 8);
    vu::bv();
    scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
    vu::bv();
    vu::vmk(0x0F0F0F0FULL, 0);
    vadd(reB + 0, reA, reA + 32, 2, 2, 1, 1, 8, 8, 8);
    vsub(reB + 8, reA, reA + 32, 2, 2, 1, 1, 8, 8, 8);
    vu::vmk(0xF0F0F0F0ULL, 0);
    vadd(reB + 0, reA, imA + 32, 1, 2, 1, 1, 8, 8, 8);
    vsub(reB + 8, reA, imA + 32, 1, 2, 1, 1, 8, 8, 8);
    vsub(imB + 0, imA, reA + 32, 1, 2, 1, 1, 8, 8, 8);
    vadd(imB + 8, imA, reA + 32, 1, 2, 1, 1, 8, 8, 8);
    vu::bv();
    vu::vmk(0xFFFFULL, 0);
    __ubuf__ float* u0 = ws + 0;
    __ubuf__ float* u1 = ws + 128;
    __ubuf__ float* v0 = ws + 320;
    __ubuf__ float* v1 = ws + 448;
    vu::a3(2, 8, 8, 8, reB, reB + 32, u0);
    vu::a3(2, 8, 8, 8, reB + 16, reB + 48, v0);
    vu::s3(2, 8, 8, 8, reB, reB + 32, u1);
    vu::s3b(2, 8, 8, 8, reB + 16, reB + 48, v1);
    vu::a3(2, 8, 8, 8, u0, v0, reA + 0);
    vu::s3(2, 8, 8, 8, u0, v0, reA + 32);
    vu::a3(1, 8, 8, 8, u1, v1 + 64, reA + 16);
    vu::s3(1, 8, 8, 8, u1, v1 + 64, reA + 48);
    vu::s3(1, 8, 8, 8, u1 + 64, v1, imA + 16);
    vu::a3b(1, 8, 8, 8, u1 + 64, v1, imA + 48);
    if (do_scl) { vu::vmk(~0ULL, 0); vu::ms(2, 8, 8, kNorm, reA, reA); vu::bv(); }
}

template<bool Solo>
static __aicore__ inline void do_vol4_one(
    __gm__ float* gIn, __gm__ float* gOut, int32_t nB, uint32_t cBits, float kNorm)
{
    const int32_t cid = Solo ? 0 : static_cast<int32_t>(get_block_idx());
    const int32_t ncores = Solo ? 1 : static_cast<int32_t>(get_block_num());
    if (!Solo && cid >= nB) { return; }
    const bool is_inv = (cBits & 8u) != 0u;
    const bool do_scl = (cBits & 16u) != 0u;
    __ubuf__ float* ws = ub_f32(0);
    __ubuf__ float* reB = ub_f32(3072);
    __ubuf__ float* imB = ub_f32(3328);
    __ubuf__ float* reA = ub_f32(3584);
    __ubuf__ float* imA = ub_f32(3840);
    __ubuf__ float* io = ub_f32(4096);
    vu::ld(1, 16, 0, 0, gIn + static_cast<int64_t>(cid) * 128, io);
    vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    vol4_init_va(ws, reA, imA, io, is_inv);
    for (int32_t b = cid; b < nB; b += ncores) {
        if (b > cid) {
            vu::ld(1, 16, 0, 0, gIn + static_cast<int64_t>(b) * 128, io);
            vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        }
        vu::vmk(~0ULL, 0);
        vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        auto* ur = reinterpret_cast<__ubuf__ uint32_t*>(is_inv ? imA : reA);
        auto* ui = reinterpret_cast<__ubuf__ uint32_t*>(is_inv ? reA : imA);
        auto* us = reinterpret_cast<__ubuf__ uint32_t*>(io);
        vreducev2(ur, us, reinterpret_cast<__ubuf__ uint32_t*>(reA), 2, 1, 1, 8, 0);
        vreducev2(ui, us, reinterpret_cast<__ubuf__ uint32_t*>(imA), 2, 1, 2, 8, 0);
        vu::bv();
        vol4_one_body(reA, imA, reB, imB, ws, do_scl, kNorm);
        scatter_vnchwconv_b32(VA4, VA6, 1, 0, 0);
        vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID0);
        vu::st(1, 16, 0, 0, io, gOut + static_cast<int64_t>(b) * 128);
        if (b + ncores < nB) { vu::sy<PIPE_MTE3, PIPE_MTE2>(EVENT_ID0); }
    }
}

static __aicore__ inline void vol4_pair_s4(__ubuf__ float* dst_p, __ubuf__ float* src_p, __ubuf__ float* ws) {
    __ubuf__ float* dst_im = dst_p + 64;
    __ubuf__ float* u0 = ws + 0;
    __ubuf__ float* u1 = ws + 256;
    __ubuf__ float* v0 = ws + 576;
    __ubuf__ float* v1 = ws + 832;
    vu::vmk(0xFFFFULL, 0);
    vu::a3(4, 8, 8, 8, src_p, src_p + 32, u0);
    vu::a3(4, 8, 8, 8, src_p + 16, src_p + 48, v0);
    vu::s3(4, 8, 8, 8, src_p, src_p + 32, u1);
    vu::s3b(4, 8, 8, 8, src_p + 16, src_p + 48, v1);
    vu::a3(4, 8, 8, 8, u0, v0, dst_p + 0);
    vu::s3(4, 8, 8, 8, u0, v0, dst_p + 32);
    vu::a3(2, 16, 16, 16, u1, v1 + 64, dst_p + 16);
    vu::s3(2, 16, 16, 16, u1, v1 + 64, dst_p + 48);
    vu::s3(2, 16, 16, 16, u1 + 64, v1, dst_im + 16);
    vu::a3b(2, 16, 16, 16, u1 + 64, v1, dst_im + 48);
}

static __aicore__ inline void vol4_pair_body(
    __ubuf__ float* reA, __ubuf__ float* imA,
    __ubuf__ float* reB, __ubuf__ float* imB, __ubuf__ float* ws, bool do_scl, float kNorm)
{
    vol4_pair_s4(reA, reA, ws);
    vu::vmk(0xFFFFFFFFULL, 0);
    vadd(ws + 0, reA, reA + 8, 4, 1, 2, 2, 8, 8, 8);
    vsub(ws + 32, reA, reA + 8, 4, 1, 2, 2, 8, 8, 8);
    vu::bv();
    scatter_vnchwconv_b32(VA0, VA2, 2, 16, 16);
    vu::bv();
    vu::vmk(0x0F0F0F0FULL, 0);
    vadd(reB + 0, reA, reA + 32, 4, 2, 1, 1, 8, 8, 8);
    vsub(reB + 8, reA, reA + 32, 4, 2, 1, 1, 8, 8, 8);
    vu::vmk(0xF0F0F0F0ULL, 0);
    vadd(reB + 0, reA, imA + 32, 2, 2, 1, 1, 16, 16, 16);
    vsub(reB + 8, reA, imA + 32, 2, 2, 1, 1, 16, 16, 16);
    vsub(imB + 0, imA, reA + 32, 2, 2, 1, 1, 16, 16, 16);
    vadd(imB + 8, imA, reA + 32, 2, 2, 1, 1, 16, 16, 16);
    vu::bv();
    vol4_pair_s4(reA, reB, ws);
    if (do_scl) { vu::vmk(~0ULL, 0); vu::ms(4, 8, 8, kNorm, reA, reA); vu::bv(); }
}

static __aicore__ inline void do_vol4_pair(
    __gm__ float* gIn, __gm__ float* gOut, int32_t nB, uint32_t cBits, float kNorm)
{
    const int32_t cid = static_cast<int32_t>(get_block_idx());
    const int32_t ncores = static_cast<int32_t>(get_block_num());
    const int32_t pairs = nB >> 1;
    if (cid >= pairs) { return; }
    const bool is_inv = (cBits & 8u) != 0u;
    const bool do_scl = (cBits & 16u) != 0u;
    __ubuf__ float* ws = ub_f32(0);
    __ubuf__ float* reB = ub_f32(4608);
    __ubuf__ float* imB = reB + 64;
    __ubuf__ float* reA = ub_f32(6144);
    __ubuf__ float* imA = reA + 64;
    __ubuf__ float* io = ub_f32(7680);
    vu::ld(1, 32, 0, 0, gIn + static_cast<int64_t>(cid) * 256, io);
    vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    vol4_init_va(ws, reA, imA, io, is_inv);
    for (int32_t p = cid; p < pairs; p += ncores) {
        if (p > cid) {
            vu::ld(1, 32, 0, 0, gIn + static_cast<int64_t>(p) * 256, io);
            vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        }
        vu::vmk(~0ULL, 0);
        vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        auto* ur = reinterpret_cast<__ubuf__ uint32_t*>(is_inv ? imA : reA);
        auto* ui = reinterpret_cast<__ubuf__ uint32_t*>(is_inv ? reA : imA);
        auto* us = reinterpret_cast<__ubuf__ uint32_t*>(io);
        vreducev2(ur, us, ur, 2, 1, 1, 8, 0);
        vreducev2(ur + 128, us + 128, ur, 2, 1, 1, 8, 0);
        vreducev2(ui, us, ui, 2, 1, 2, 8, 0);
        vreducev2(ui + 128, us + 128, ui, 2, 1, 2, 8, 0);
        vu::bv();
        vol4_pair_body(reA, imA, reB, imB, ws, do_scl, kNorm);
        scatter_vnchwconv_b32(VA4, VA6, 2, 16, 16);
        vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID0);
        vu::st(1, 32, 0, 0, io, gOut + static_cast<int64_t>(p) * 256);
        if (p + ncores < pairs) { vu::sy<PIPE_MTE3, PIPE_MTE2>(EVENT_ID0); }
    }
}

#endif  // __DAV_C220_VEC__

}  // namespace SmallVolUnit
}  // namespace ls_fft156

#endif  // FFT3D_SMALL_A_H
