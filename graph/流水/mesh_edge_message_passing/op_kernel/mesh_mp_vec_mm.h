/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_VEC_MM_H
#define MESH_MP_VEC_MM_H

#include "mesh_mp_vu_act.h"

namespace ls82_core {

#ifdef __DAV_C220_VEC__

static __aicore__ inline void ls82_bpack(__ubuf__ float* dst, __ubuf__ const float* src, int32_t rows, int32_t width) {
    if (rows <= 0) {
        return;
    }
    m82_vu::vmk(~0ULL, ~0ULL);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(dst),
          reinterpret_cast<__ubuf__ uint32_t*>(const_cast<__ubuf__ float*>(src)),
          1, 8, static_cast<uint8_t>(rows * (width >> 3)));
    m82_vu::bv();
}

static __aicore__ inline void ls82_mm_k_small(
    __ubuf__ float* dst, __ubuf__ const float* brcb, __ubuf__ const float* wMat,
    uint8_t mRep, uint8_t nBlk, uint8_t kBlk, int32_t K, int32_t N, bool overwrite) {
    for (int32_t k = 0; k < K; ++k) {
        __ubuf__ float* bPtr = const_cast<__ubuf__ float*>(brcb + k * 8);
        __ubuf__ float* wPtr = const_cast<__ubuf__ float*>(wMat + k * N);
        if (k == 0 && overwrite) {
            m82_vu::m3(mRep, 1, 0, 1, nBlk, kBlk, 0, bPtr, wPtr, dst);
        } else {
            m82_vu::f3(mRep, 1, 0, 1, nBlk, kBlk, 0, bPtr, wPtr, dst);
        }
        m82_vu::bv();
    }
    m82_vu::vmk(~0ULL, ~0ULL);
}

static __aicore__ inline void ls82_mm_k4_init(
    uint8_t mRep, uint8_t nBlk, uint8_t kBlk,
    __ubuf__ const float* brcb, __ubuf__ const float* wMat, int32_t N,
    __ubuf__ float* p0, __ubuf__ float* p1, __ubuf__ float* p2, __ubuf__ float* p3, bool overwrite) {
    if (overwrite) {
        m82_vu::m3(mRep, 1, 0, 1, nBlk, kBlk, 0,
                   const_cast<__ubuf__ float*>(brcb), const_cast<__ubuf__ float*>(wMat), p0);
    } else {
        m82_vu::f3(mRep, 1, 0, 1, nBlk, kBlk, 0,
                   const_cast<__ubuf__ float*>(brcb), const_cast<__ubuf__ float*>(wMat), p0);
    }
    m82_vu::m3(mRep, 1, 0, 1, nBlk, kBlk, 0,
               const_cast<__ubuf__ float*>(brcb + 8), const_cast<__ubuf__ float*>(wMat + N), p1);
    m82_vu::m3(mRep, 1, 0, 1, nBlk, kBlk, 0,
               const_cast<__ubuf__ float*>(brcb + 16), const_cast<__ubuf__ float*>(wMat + 2 * N), p2);
    m82_vu::m3b(mRep, 1, 0, 1, nBlk, kBlk, 0,
                const_cast<__ubuf__ float*>(brcb + 24), const_cast<__ubuf__ float*>(wMat + 3 * N), p3);
}

static __aicore__ inline void ls82_mm_k4_step(
    uint8_t mRep, uint8_t nBlk, uint8_t kBlk,
    __ubuf__ const float* brcb, __ubuf__ const float* wMat, int32_t k, int32_t N,
    __ubuf__ float* p0, __ubuf__ float* p1, __ubuf__ float* p2, __ubuf__ float* p3) {
    m82_vu::f3(mRep, 1, 0, 1, nBlk, kBlk, 0,
               const_cast<__ubuf__ float*>(brcb + (k + 0) * 8), const_cast<__ubuf__ float*>(wMat + (k + 0) * N), p0);
    m82_vu::f3(mRep, 1, 0, 1, nBlk, kBlk, 0,
               const_cast<__ubuf__ float*>(brcb + (k + 1) * 8), const_cast<__ubuf__ float*>(wMat + (k + 1) * N), p1);
    m82_vu::f3(mRep, 1, 0, 1, nBlk, kBlk, 0,
               const_cast<__ubuf__ float*>(brcb + (k + 2) * 8), const_cast<__ubuf__ float*>(wMat + (k + 2) * N), p2);
    m82_vu::f3b(mRep, 1, 0, 1, nBlk, kBlk, 0,
                const_cast<__ubuf__ float*>(brcb + (k + 3) * 8), const_cast<__ubuf__ float*>(wMat + (k + 3) * N), p3);
}

static __aicore__ inline void ls82_mm_k4(
    __ubuf__ float* dst, __ubuf__ const float* brcb, __ubuf__ const float* wMat,
    __ubuf__ float* acc, int32_t M, int32_t K, int32_t KStr, int32_t N, bool overwrite) {
    if (M <= 0 || K <= 0) {
        return;
    }
    const uint8_t mRep = static_cast<uint8_t>(M);
    const uint8_t nBlk = static_cast<uint8_t>(N >> 3);
    const uint8_t kBlk = static_cast<uint8_t>(KStr);
    const int32_t mn = M * N;
    ls82_lmask(N);
    if (K < 4) {
        ls82_mm_k_small(dst, brcb, wMat, mRep, nBlk, kBlk, K, N, overwrite);
        return;
    }
    __ubuf__ float* p0 = overwrite ? acc : dst;
    __ubuf__ float* p1 = acc + mn;
    __ubuf__ float* p2 = acc + 2 * mn;
    __ubuf__ float* p3 = acc + 3 * mn;
    ls82_mm_k4_init(mRep, nBlk, kBlk, brcb, wMat, N, p0, p1, p2, p3, overwrite);
    int32_t k = 4;
    for (; k + 3 < K; k += 4) {
        ls82_mm_k4_step(mRep, nBlk, kBlk, brcb, wMat, k, N, p0, p1, p2, p3);
    }
    for (; k < K; ++k) {
        m82_vu::f3b(mRep, 1, 0, 1, nBlk, kBlk, 0,
                    const_cast<__ubuf__ float*>(brcb + k * 8), const_cast<__ubuf__ float*>(wMat + k * N), p0);
    }
    m82_vu::vmk(~0ULL, ~0ULL);
    ls82_vadd_lin(p0, p0, p1, mn);
    ls82_vadd_lin(p2, p2, p3, mn);
    m82_vu::bv();
    ls82_vadd_lin(dst, p0, p2, mn);
    m82_vu::bv();
}

static __aicore__ inline void ls82_mm_k8_init(
    uint8_t mRep, uint8_t nBlk, uint8_t kBlk,
    __ubuf__ const float* brcb, __ubuf__ const float* wMat, int32_t N,
    __ubuf__ float* const* p, bool overwrite) {
    if (overwrite) {
        m82_vu::m3(mRep, 1, 0, 1, nBlk, kBlk, 0,
                   const_cast<__ubuf__ float*>(brcb), const_cast<__ubuf__ float*>(wMat), p[0]);
    } else {
        m82_vu::f3(mRep, 1, 0, 1, nBlk, kBlk, 0,
                   const_cast<__ubuf__ float*>(brcb), const_cast<__ubuf__ float*>(wMat), p[0]);
    }
    #pragma unroll
    for (int32_t s = 1; s < 8; ++s) {
        m82_vu::m3(mRep, 1, 0, 1, nBlk, kBlk, 0,
                   const_cast<__ubuf__ float*>(brcb + s * 8), const_cast<__ubuf__ float*>(wMat + s * N), p[s]);
    }
    m82_vu::bv();
}

static __aicore__ inline void ls82_mm_k8_reduce(__ubuf__ float* dst, __ubuf__ float* const* p, int32_t mn) {
    m82_vu::vmk(~0ULL, ~0ULL);
    ls82_vadd_lin(p[0], p[0], p[1], mn);
    ls82_vadd_lin(p[2], p[2], p[3], mn);
    ls82_vadd_lin(p[4], p[4], p[5], mn);
    ls82_vadd_lin(p[6], p[6], p[7], mn);
    m82_vu::bv();
    ls82_vadd_lin(p[0], p[0], p[2], mn);
    ls82_vadd_lin(p[4], p[4], p[6], mn);
    m82_vu::bv();
    ls82_vadd_lin(dst, p[0], p[4], mn);
    m82_vu::bv();
}

static __aicore__ inline void ls82_mm_k8_body(
    uint8_t mRep, uint8_t nBlk, uint8_t kBlk,
    __ubuf__ const float* brcb, __ubuf__ const float* wMat, int32_t K, int32_t N, __ubuf__ float* const* p) {
    int32_t k = 8;
    for (; k + 7 < K; k += 8) {
        #pragma unroll
        for (int32_t s = 0; s < 8; ++s) {
            m82_vu::f3(mRep, 1, 0, 1, nBlk, kBlk, 0, const_cast<__ubuf__ float*>(brcb + (k + s) * 8),
                       const_cast<__ubuf__ float*>(wMat + (k + s) * N), p[s]);
        }
        m82_vu::bv();
    }
    if (k + 3 < K) {
        #pragma unroll
        for (int32_t s = 0; s < 4; ++s) {
            m82_vu::f3(mRep, 1, 0, 1, nBlk, kBlk, 0, const_cast<__ubuf__ float*>(brcb + (k + s) * 8),
                       const_cast<__ubuf__ float*>(wMat + (k + s) * N), p[s]);
        }
        m82_vu::bv();
        k += 4;
    }
    for (; k < K; ++k) {
        m82_vu::f3b(mRep, 1, 0, 1, nBlk, kBlk, 0,
                    const_cast<__ubuf__ float*>(brcb + k * 8), const_cast<__ubuf__ float*>(wMat + k * N), p[0]);
    }
}

static __aicore__ inline void ls82_mm_k8(
    __ubuf__ float* dst, __ubuf__ const float* brcb, __ubuf__ const float* wMat,
    __ubuf__ float* acc, int32_t M, int32_t K, int32_t KStr, int32_t N, bool overwrite, int32_t accLimit) {
    if (M <= 0 || K <= 0) {
        return;
    }
    const int32_t mn = M * N;
    if (K < 8 || mn * 8 > accLimit) {
        ls82_mm_k4(dst, brcb, wMat, acc, M, K, KStr, N, overwrite);
        return;
    }
    const uint8_t mRep = static_cast<uint8_t>(M);
    const uint8_t nBlk = static_cast<uint8_t>(N >> 3);
    const uint8_t kBlk = static_cast<uint8_t>(KStr);
    __ubuf__ float* p[8];
    p[0] = overwrite ? acc : dst;
    for (int32_t s = 1; s < 8; ++s) {
        p[s] = acc + s * mn;
    }
    ls82_lmask(N);
    ls82_mm_k8_init(mRep, nBlk, kBlk, brcb, wMat, N, p, overwrite);
    ls82_mm_k8_body(mRep, nBlk, kBlk, brcb, wMat, K, N, p);
    ls82_mm_k8_reduce(dst, p, mn);
}

static __aicore__ inline void ls82_mm32_acc8(
    uint8_t mRep, __ubuf__ const float* brcb, __ubuf__ const float* wMat, __ubuf__ float* const* a, bool initFirst) {
    ls82_lmask(32);
    int32_t kStart = 0;
    if (initFirst) {
        #pragma unroll
        for (int32_t s = 0; s < 8; ++s) {
            m82_vu::m3(mRep, 1, 0, 1, 4, 32, 0,
                       const_cast<__ubuf__ float*>(brcb + s * 8), const_cast<__ubuf__ float*>(wMat + s * 32), a[s]);
        }
        m82_vu::bv();
        kStart = 8;
    }
    for (int32_t k = kStart; k < 32; k += 8) {
        #pragma unroll
        for (int32_t s = 0; s < 8; ++s) {
            m82_vu::f3(mRep, 1, 0, 1, 4, 32, 0, const_cast<__ubuf__ float*>(brcb + (k + s) * 8),
                       const_cast<__ubuf__ float*>(wMat + (k + s) * 32), a[s]);
        }
        m82_vu::bv();
    }
    m82_vu::vmk(~0ULL, ~0ULL);
}

static __aicore__ inline void ls82_mm32_oct(
    __ubuf__ float* dst, __ubuf__ const float* brcb, __ubuf__ const float* wMat,
    __ubuf__ float* acc, int32_t M, bool addDst) {
    if (M <= 0) {
        return;
    }
    const uint8_t mRep = static_cast<uint8_t>(M);
    const int32_t mn = M << 5;
    __ubuf__ float* a[8];
    for (int32_t s = 0; s < 8; ++s) {
        a[s] = acc + s * mn;
    }
    ls82_mm32_acc8(mRep, brcb, wMat, a, true);
    ls82_vadd_lin(a[0], a[0], a[4], mn << 2);
    m82_vu::bv();
    ls82_vadd_lin(a[0], a[0], a[2], mn << 1);
    m82_vu::bv();
    if (addDst) {
        ls82_vadd_lin(a[0], a[0], a[1], mn);
        m82_vu::bv();
        ls82_vadd_lin(dst, dst, a[0], mn);
    } else {
        ls82_vadd_lin(dst, a[0], a[1], mn);
    }
    m82_vu::bv();
}

static __aicore__ inline void ls82_mm32_dual(
    __ubuf__ float* dst,
    __ubuf__ const float* nodeBase, const int32_t* srcIdx, __ubuf__ const float* wSrc,
    __ubuf__ const float* eaContig, __ubuf__ const float* wEa,
    __ubuf__ const float* pdstBase, const int32_t* locIdx,
    __ubuf__ float* brcb, __ubuf__ float* acc, int32_t M) {
    if (M <= 0) {
        return;
    }
    const uint8_t mRep = static_cast<uint8_t>(M);
    const int32_t mn = M << 5;
    __ubuf__ float* a[8];
    for (int32_t s = 0; s < 8; ++s) {
        a[s] = acc + s * mn;
    }
    m82_vu::vmk(~0ULL, ~0ULL);
    for (int32_t b = 0; b < M; ++b) {
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcb + (b << 8)),
              reinterpret_cast<__ubuf__ uint32_t*>(const_cast<__ubuf__ float*>(nodeBase + (srcIdx[b] << 5))), 1, 8, 4);
    }
    m82_vu::bv();
    ls82_mm32_acc8(mRep, brcb, wSrc, a, true);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcb),
          reinterpret_cast<__ubuf__ uint32_t*>(const_cast<__ubuf__ float*>(eaContig)),
          1, 8, static_cast<uint8_t>(M << 2));
    m82_vu::bv();
    ls82_mm32_acc8(mRep, brcb, wEa, a, false);
    ls82_vadd_lin(a[0], a[0], a[4], mn << 2);
    m82_vu::bv();
    ls82_vadd_lin(a[0], a[0], a[2], mn << 1);
    m82_vu::bv();
    ls82_vadd_lin(dst, a[0], a[1], mn);
    m82_vu::bv();
    if (pdstBase != nullptr) {
        ls82_lmask(32);
        for (int32_t i = 0; i < M; ++i) {
            m82_vu::a3(1, 1, 1, 1, 4, 4, 4, dst + (i << 5),
                       const_cast<__ubuf__ float*>(pdstBase + (locIdx[i] << 5)), dst + (i << 5));
        }
        m82_vu::bv();
        m82_vu::vmk(~0ULL, ~0ULL);
    }
}

#endif

}  // namespace ls82_core

#include "mesh_mp_vec_mm_d16.h"

#endif  // MESH_MP_VEC_MM_H
