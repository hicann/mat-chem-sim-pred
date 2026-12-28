/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_VEC_MM_D16_H
#define MESH_MP_VEC_MM_D16_H

#include "mesh_mp_vu_act.h"

namespace ls82_core {

#ifdef __DAV_C220_VEC__

static __aicore__ inline void ls82_bdup16(__ubuf__ float* dst, __ubuf__ const float* src, uint8_t rep8) {
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(dst),
          reinterpret_cast<__ubuf__ uint32_t*>(const_cast<__ubuf__ float*>(src)), 2, 16, rep8);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(dst + 8),
          reinterpret_cast<__ubuf__ uint32_t*>(const_cast<__ubuf__ float*>(src)), 2, 16, rep8);
}

static __aicore__ inline void ls82_gath16(
    __ubuf__ float* dst, __ubuf__ const uint32_t* offs, __ubuf__ const float* base, int32_t count) {
    const uint32_t addr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(base));
    const uint8_t rep = static_cast<uint8_t>((count + 7) >> 3);
    m82_vu::vmk(~0ULL, ~0ULL);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(dst), const_cast<__ubuf__ uint32_t*>(offs), addr, 16, 2, rep);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(dst + 8),
             const_cast<__ubuf__ uint32_t*>(offs), addr + 32, 16, 2, rep);
}

static __aicore__ inline void ls82_fold256(__ubuf__ float* dst, __ubuf__ float* acc, __ubuf__ const float* bias) {
    m82_vu::a3b(2, 1, 1, 1, 8, 8, 8, acc, acc + 128, acc);
    m82_vu::a3b(1, 1, 1, 1, 8, 8, 8, acc, acc + 64, acc);
    ls82_lmask(32);
    m82_vu::a3b(1, 1, 1, 1, 8, 8, 8, acc, acc + 32, acc);
    ls82_lmask(16);
    m82_vu::a3b(1, 1, 1, 1, 2, 2, 2, acc, acc + 16, dst);
    if (bias != nullptr) {
        m82_vu::a3b(1, 1, 1, 1, 2, 2, 0, dst, const_cast<__ubuf__ float*>(bias), dst);
    }
    m82_vu::vmk(~0ULL, ~0ULL);
}

static __aicore__ inline void ls82_fold64(
    __ubuf__ float* dst, __ubuf__ float* acc, __ubuf__ const float* bias, int32_t M) {
    const uint8_t mRep = static_cast<uint8_t>(M);
    ls82_lmask(32);
    m82_vu::a3b(mRep, 1, 1, 1, 8, 8, 8, acc, acc + 32, acc);
    ls82_lmask(16);
    m82_vu::a3b(mRep, 1, 1, 1, 2, 8, 8, acc, acc + 16, dst);
    if (bias != nullptr) {
        m82_vu::a3b(mRep, 1, 1, 1, 2, 2, 0, dst, const_cast<__ubuf__ float*>(bias), dst);
    }
    m82_vu::vmk(~0ULL, ~0ULL);
}

static __aicore__ inline void ls82_mv16(
    __ubuf__ float* dst, __ubuf__ const float* x, __ubuf__ const float* w,
    __ubuf__ const float* bias, __ubuf__ float* bx, __ubuf__ float* acc) {
    m82_vu::vmk(~0ULL, ~0ULL);
    ls82_bdup16(bx, x, 2);
    m82_vu::bv();
    m82_vu::m3b(4, 1, 1, 1, 8, 8, 8, bx, const_cast<__ubuf__ float*>(w), acc);
    ls82_fold256(dst, acc, bias);
}

static __aicore__ inline void ls82_proj16_m4(
    uint8_t mRep, __ubuf__ const float* bx, __ubuf__ const float* w,
    __ubuf__ float* acc, int32_t stride64, bool accum) {
    __ubuf__ float* p0 = acc;
    __ubuf__ float* p1 = acc + stride64;
    __ubuf__ float* p2 = acc + 2 * stride64;
    __ubuf__ float* p3 = acc + 3 * stride64;
    if (!accum) {
        m82_vu::m3(mRep, 1, 1, 1, 8, 32, 0, bx, const_cast<__ubuf__ float*>(w), p0);
        m82_vu::m3(mRep, 1, 1, 1, 8, 32, 0, bx + 64, const_cast<__ubuf__ float*>(w + 64), p1);
        m82_vu::m3(mRep, 1, 1, 1, 8, 32, 0, bx + 128, const_cast<__ubuf__ float*>(w + 128), p2);
        m82_vu::m3b(mRep, 1, 1, 1, 8, 32, 0, bx + 192, const_cast<__ubuf__ float*>(w + 192), p3);
        return;
    }
    m82_vu::f3(mRep, 1, 1, 1, 8, 32, 0, bx, const_cast<__ubuf__ float*>(w), p0);
    m82_vu::f3(mRep, 1, 1, 1, 8, 32, 0, bx + 64, const_cast<__ubuf__ float*>(w + 64), p1);
    m82_vu::f3(mRep, 1, 1, 1, 8, 32, 0, bx + 128, const_cast<__ubuf__ float*>(w + 128), p2);
    m82_vu::f3b(mRep, 1, 1, 1, 8, 32, 0, bx + 192, const_cast<__ubuf__ float*>(w + 192), p3);
}

static __aicore__ inline void ls82_proj16_reduce(
    __ubuf__ float* dst, __ubuf__ float* acc, __ubuf__ const float* bias, int32_t M) {
    const uint8_t mRep = static_cast<uint8_t>(M);
    const int32_t stride64 = M << 6;
    __ubuf__ float* p0 = acc;
    __ubuf__ float* p1 = acc + stride64;
    __ubuf__ float* p2 = acc + 2 * stride64;
    __ubuf__ float* p3 = acc + 3 * stride64;
    m82_vu::a3(mRep, 1, 1, 1, 8, 8, 8, p0, p1, p0);
    m82_vu::a3b(mRep, 1, 1, 1, 8, 8, 8, p2, p3, p2);
    m82_vu::a3b(mRep, 1, 1, 1, 8, 8, 8, p0, p2, p0);
    ls82_fold64(dst, p0, bias, M);
}

static __aicore__ inline void ls82_proj16(
    __ubuf__ float* dst, __ubuf__ const float* x, __ubuf__ const float* w,
    __ubuf__ const float* bias, __ubuf__ float* bx, __ubuf__ float* acc, int32_t M) {
    if (M <= 0) {
        return;
    }
    m82_vu::vmk(~0ULL, ~0ULL);
    ls82_bdup16(bx, x, static_cast<uint8_t>(M * 2));
    m82_vu::bv();
    ls82_proj16_m4(static_cast<uint8_t>(M), bx, w, acc, M << 6, false);
    ls82_proj16_reduce(dst, acc, bias, M);
}

static __aicore__ inline void ls82_proj16_dual(
    __ubuf__ float* dst,
    __ubuf__ const float* x0Base, const int32_t* idx0, __ubuf__ const float* w0,
    __ubuf__ const float* x1Base, const int32_t* idx1, __ubuf__ const float* w1,
    __ubuf__ const float* pdstBase, const int32_t* locU,
    __ubuf__ float* bx0, __ubuf__ float* bx1, __ubuf__ float* acc, int32_t M) {
    if (M <= 0) {
        return;
    }
    const uint8_t mRep = static_cast<uint8_t>(M);
    const int32_t stride64 = M << 6;
    m82_vu::vmk(~0ULL, ~0ULL);
    for (int32_t b = 0; b < M; ++b) {
        ls82_bdup16(bx0 + b * 256, x0Base + idx0[b] * 16, 2);
        ls82_bdup16(bx1 + b * 256, x1Base + idx1[b] * 16, 2);
    }
    m82_vu::bv();
    ls82_proj16_m4(mRep, bx0, w0, acc, stride64, false);
    ls82_proj16_m4(mRep, bx1, w1, acc, stride64, true);
    ls82_proj16_reduce(dst, acc, nullptr, M);
    if (pdstBase != nullptr) {
        ls82_lmask(16);
        for (int32_t i = 0; i < M; ++i) {
            m82_vu::a3(1, 1, 1, 1, 2, 2, 2, dst + i * 16,
                       const_cast<__ubuf__ float*>(pdstBase + locU[i] * 16), dst + i * 16);
        }
        m82_vu::bv();
        m82_vu::vmk(~0ULL, ~0ULL);
    }
}

static __aicore__ inline void ls82_tr5x16() {
    alignas(512) static constexpr uint64_t kSrcLo[16] = {
        81920, 81984, 82048, 82112, 82176, 82240, 82304, 82368,
        82432, 82496, 82560, 82624, 82688, 82752, 82816, 82880
    };
    alignas(512) static constexpr uint64_t kDstLo[16] = {
        1024, 1056, 1088, 1120, 1152, 1184, 1216, 1248,
        1280, 1312, 1344, 1376, 1408, 1440, 1472, 1504
    };
    alignas(512) static constexpr uint64_t kSrcHi[16] = {
        81952, 82016, 82080, 82144, 82208, 82272, 82336, 82400,
        82464, 82528, 82592, 82656, 82720, 82784, 82848, 82912
    };
    alignas(512) static constexpr uint64_t kDstHi[16] = {
        1536, 1568, 1600, 1632, 1664, 1696, 1728, 1760,
        1792, 1824, 1856, 1888, 1920, 1952, 1984, 2016
    };
    set_va_reg_sb(VA0, const_cast<uint64_t*>(kDstLo));
    set_va_reg_sb(VA1, const_cast<uint64_t*>(kDstLo) + 8);
    set_va_reg_sb(VA2, const_cast<uint64_t*>(kSrcLo));
    set_va_reg_sb(VA3, const_cast<uint64_t*>(kSrcLo) + 8);
    scatter_vnchwconv_b32(VA0, VA2, 5, 32, 32);
    set_va_reg_sb(VA4, const_cast<uint64_t*>(kDstHi));
    set_va_reg_sb(VA5, const_cast<uint64_t*>(kDstHi) + 8);
    set_va_reg_sb(VA6, const_cast<uint64_t*>(kSrcHi));
    set_va_reg_sb(VA7, const_cast<uint64_t*>(kSrcHi) + 8);
    scatter_vnchwconv_b32(VA4, VA6, 5, 32, 32);
    m82_vu::bv();
}

static __aicore__ inline void ls82_t16to64(__ubuf__ float* dst, __ubuf__ const float* src, int32_t rows) {
    const uint8_t rep = static_cast<uint8_t>(rows);
    ls82_lmask(16);
    m82_vu::as(rep, 1, 1, 8, 2, 0.0f, const_cast<__ubuf__ float*>(src), dst);
    m82_vu::asb(rep, 1, 1, 8, 2, 0.0f, const_cast<__ubuf__ float*>(src), dst + 16);
    ls82_lmask(32);
    m82_vu::asb(rep, 1, 1, 8, 8, 0.0f, dst, dst + 32);
}

static __aicore__ inline void ls82_dot16p(
    __ubuf__ float* out,
    __ubuf__ float* dup0, __ubuf__ const float* w0T,
    __ubuf__ float* dup1, __ubuf__ const float* w1T,
    __ubuf__ float* prod, __ubuf__ float* red, int32_t rows) {
    m82_vu::vmk(~0ULL, ~0ULL);
    #pragma clang loop unroll(disable)
    for (int32_t r = 0; r < rows; ++r) {
        m82_vu::m3(4, 1, 1, 1, 8, 0, 8, dup0 + (r << 6), const_cast<__ubuf__ float*>(w0T), prod + (r << 8));
    }
    m82_vu::bv();
    if (w1T != nullptr) {
        #pragma clang loop unroll(disable)
        for (int32_t r = 0; r < rows; ++r) {
            m82_vu::f3(4, 1, 1, 1, 8, 0, 8, dup1 + (r << 6), const_cast<__ubuf__ float*>(w1T), prod + (r << 8));
        }
        m82_vu::bv();
    }
    vcgadd(red, prod, static_cast<uint8_t>(rows << 2), 1, 1, 8);
    m82_vu::bv();
    vcpadd(out, red, static_cast<uint8_t>((rows + 1) >> 1), 1, 1, 8);
    m82_vu::bv();
}

#endif

}  // namespace ls82_core

#endif  // MESH_MP_VEC_MM_D16_H
