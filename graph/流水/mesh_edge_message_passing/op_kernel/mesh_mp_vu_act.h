/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_VU_ACT_H
#define MESH_MP_VU_ACT_H

#include "mesh_mp_vu_base.h"

namespace ls82_core {

#ifdef __DAV_C220_VEC__

static __aicore__ inline float ls82_expp(float x) {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2A = 0.693145751953125f;
    constexpr float kLn2B = 1.428606765330187e-6f;
    float scaled = x * kLog2E;
    const int32_t n = static_cast<int32_t>((scaled >= 0.0f) ? (scaled + 0.5f) : (scaled - 0.5f));
    float fn = static_cast<float>(n);
    float r = (x - fn * kLn2A) - fn * kLn2B;
    float poly = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
        r * (0.041666668f + r * (0.008333334f + r * 0.0013888889f)))));
    union {
        uint32_t bits;
        float val;
    } pow2;
    pow2.bits = static_cast<uint32_t>(n + 127) << 23;
    return poly * pow2.val;
}

static __aicore__ __attribute__((always_inline)) inline float ls82_sact(float v, int32_t act) {
    if (act == 0) {
        return (v > 0.0f) ? v : 0.0f;
    }
    float mag = (v < 0.0f) ? -v : v;
    float sign = (v < 0.0f) ? -1.0f : 1.0f;
    if (mag >= 10.0f) {
        return sign;
    }
    float e = ls82_expp(-2.0f * mag);
    const float denom = 1.0f + e;
    if (denom == 0.0f) {
        return 0.0f;
    }
    return sign * ((1.0f - e) / denom);
}

static __aicore__ inline void ls82_vtanh_blk(
    __ubuf__ float* data, __ubuf__ float* scratchA, __ubuf__ float* scratchB, uint8_t rep) {
    vmins(scratchA, data, 10.0f, rep, 1, 1, 8, 8);
    m82_vu::bv();
    vmaxs(scratchA, scratchA, -10.0f, rep, 1, 1, 8, 8);
    m82_vu::bv();
    m82_vu::msb(rep, 1, 1, 8, 8, 2.0f, scratchA, scratchA);
    vexp(scratchA, scratchA, rep, 1, 1, 8, 8);
    m82_vu::bv();
    m82_vu::asb(rep, 1, 1, 8, 8, 1.0f, scratchA, scratchB);
    m82_vu::asb(rep, 1, 1, 8, 8, -1.0f, scratchA, scratchA);
    vdiv(data, scratchA, scratchB, rep, 1, 1, 1, 8, 8, 8);
    m82_vu::bv();
}

static __aicore__ inline void ls82_vact_f32(
    __ubuf__ float* data, __ubuf__ float* sA, __ubuf__ float* sB,
    int32_t n, int32_t act, int32_t scratchCap = 1024) {
    if (act == 0) {
        int32_t p = 0;
        for (; p + 64 <= n; ) {
            int32_t rep = (n - p) >> 6;
            if (rep > 255) {
                rep = 255;
            }
            m82_vu::rl(static_cast<uint8_t>(rep), 1, 1, 8, 8, data + p, data + p);
            p += rep * 64;
        }
        const int32_t tail = n - p;
        if (tail > 0) {
            ls82_lmask(tail);
            m82_vu::rl(1, 1, 1, 8, 8, data + p, data + p);
            m82_vu::vmk(~0ULL, ~0ULL);
        }
        m82_vu::bv();
        return;
    }
    for (int32_t p = 0; p < n; p += scratchCap) {
        const int32_t len = (n - p < scratchCap) ? (n - p) : scratchCap;
        const int32_t full = len >> 6;
        const int32_t rem = len & 63;
        if (full > 0) {
            ls82_vtanh_blk(data + p, sA, sB, static_cast<uint8_t>(full));
        }
        if (rem > 0) {
            ls82_lmask(rem);
            ls82_vtanh_blk(data + p + full * 64, sA, sB, 1);
            m82_vu::vmk(~0ULL, ~0ULL);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void ls82_vact_pad(
    __ubuf__ float* data, __ubuf__ float* sA, __ubuf__ float* sB, int32_t n, int32_t act, int32_t cap) {
    m82_vu::vmk(~0ULL, ~0ULL);
    for (int32_t p = 0; p < n; p += cap) {
        const int32_t chunk = (n - p < cap) ? (n - p) : cap;
        const uint8_t rep = static_cast<uint8_t>((chunk + 63) >> 6);
        if (rep == 0) {
            break;
        }
        if (act == 0) {
            m82_vu::rlb(rep, 1, 1, 8, 8, data + p, data + p);
        } else {
            ls82_vtanh_blk(data + p, sA, sB, rep);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void ls82_kahan64(
    __ubuf__ float* sum, __ubuf__ float* comp, __ubuf__ const float* val, __ubuf__ float* work5) {
    __ubuf__ float* t = work5;
    __ubuf__ float* v = work5 + 64;
    __ubuf__ float* w1 = work5 + 128;
    __ubuf__ float* w2 = work5 + 192;
    m82_vu::a3b(1, 1, 1, 1, 8, 8, 8, sum, const_cast<__ubuf__ float*>(val), t);
    m82_vu::s3b(1, 1, 1, 1, 8, 8, 8, t, sum, v);
    m82_vu::s3(1, 1, 1, 1, 8, 8, 8, t, v, w1);
    m82_vu::s3b(1, 1, 1, 1, 8, 8, 8, const_cast<__ubuf__ float*>(val), v, w2);
    m82_vu::s3b(1, 1, 1, 1, 8, 8, 8, sum, w1, w1);
    m82_vu::a3b(1, 1, 1, 1, 8, 8, 8, w1, w2, w1);
    m82_vu::a3(1, 1, 1, 1, 8, 8, 8, comp, w1, comp);
    m82_vu::asb(1, 1, 1, 8, 8, 0.0f, t, sum);
}

static __aicore__ inline int32_t ls82_maxabs_abs(__ubuf__ const float* src, __ubuf__ float* work, int32_t count) {
    int32_t padded = count;
    int32_t p = 0;
    for (; p + 64 <= padded; ) {
        int32_t rep = (padded - p) >> 6;
        if (rep > 255) {
            rep = 255;
        }
        m82_vu::ab(static_cast<uint8_t>(rep), 1, 1, 8, 8, const_cast<__ubuf__ float*>(src + p), work + p);
        p += rep * 64;
    }
    const int32_t tail = padded - p;
    if (tail > 0) {
        ls82_lmask(tail);
        m82_vu::ab(1, 1, 1, 8, 8, const_cast<__ubuf__ float*>(src + p), work + p);
        m82_vu::vmk(~0ULL, ~0ULL);
        if (p > 0) {
            m82_vu::vmk(~((1ULL << tail) - 1ULL), 0ULL);
            vector_dup(work + p, 0.0f, 1, 1, 1, 8, 0);
            m82_vu::vmk(~0ULL, ~0ULL);
            padded = p + 64;
        }
    }
    m82_vu::bv();
    return padded;
}

static __aicore__ inline float ls82_maxabs(__ubuf__ const float* src, __ubuf__ float* work, int32_t count) {
    const int32_t padded = ls82_maxabs_abs(src, work, count);
    for (int32_t vecs = (padded + 63) >> 6; vecs > 1; ) {
        const int32_t half = vecs >> 1;
        for (int32_t done = 0; done < half; ) {
            const int32_t step = (half - done > 255) ? 255 : (half - done);
            m82_vu::mx(static_cast<uint8_t>(step), 1, 1, 1, 8, 8, 8,
                       work + done * 64, work + (done + half) * 64, work + done * 64);
            done += step;
        }
        m82_vu::bv();
        if ((vecs & 1) != 0) {
            m82_vu::mx(1, 1, 1, 1, 8, 8, 8, work, work + (vecs - 1) * 64, work);
            m82_vu::bv();
        }
        vecs = half;
    }
    const int32_t lanes = (count < 64) ? count : 64;
    if (lanes >= 64) {
        for (int32_t step = 32; step >= 8; step >>= 1) {
            ls82_lmask(step);
            m82_vu::mx(1, 1, 1, 1, 8, 8, 8, work, work + step, work);
            m82_vu::bv();
        }
        m82_vu::vmk(~0ULL, ~0ULL);
    }
    m82_vu::sy<PIPE_V, PIPE_S>(EVENT_ID3);
    const int32_t lim = (lanes >= 64) ? 8 : lanes;
    float best = 0.0f;
    for (int32_t i = 0; i < lim; ++i) {
        if (work[i] > best) {
            best = work[i];
        }
    }
    return best;
}

static __aicore__ inline void ls82_sminmax(__ubuf__ const int32_t* src, int32_t n, int32_t& outLo, int32_t& outHi) {
    int32_t lo = src[0];
    int32_t hi = src[0];
    for (int32_t i = 1; i < n; ++i) {
        const int32_t cur = src[i];
        lo = (cur < lo) ? cur : lo;
        hi = (cur > hi) ? cur : hi;
    }
    outLo = lo;
    outHi = hi;
}

static __aicore__ inline void ls82_vminmax_finish(
    __ubuf__ int32_t* wMin, __ubuf__ int32_t* wMax, int32_t& outLo, int32_t& outHi) {
    for (int32_t step = 32; step >= 8; step >>= 1) {
        ls82_lmask(step);
        m82_vu::mn(1, 1, 1, 1, 8, 8, 8, wMin, wMin + step, wMin);
        m82_vu::mx(1, 1, 1, 1, 8, 8, 8, wMax, wMax + step, wMax);
        m82_vu::bv();
    }
    m82_vu::vmk(~0ULL, ~0ULL);
    m82_vu::sy<PIPE_V, PIPE_S>(EVENT_ID3);
    int32_t lo = wMin[0];
    int32_t hi = wMax[0];
    for (int32_t i = 1; i < 8; ++i) {
        lo = (wMin[i] < lo) ? wMin[i] : lo;
        hi = (wMax[i] > hi) ? wMax[i] : hi;
    }
    outLo = lo;
    outHi = hi;
}

static __aicore__ inline void ls82_vminmax(
    __ubuf__ const int32_t* src, __ubuf__ int32_t* wMin, __ubuf__ int32_t* wMax,
    int32_t n, int32_t& outLo, int32_t& outHi) {
    if (n <= 0) {
        outLo = 0;
        outHi = 0;
        return;
    }
    if (n < 16) {
        ls82_sminmax(src, n, outLo, outHi);
        return;
    }
    const int32_t seed = src[0];
    m82_vu::vmk(~0ULL, ~0ULL);
    vector_dup(wMin, seed, 1, 1, 1, 8, 0);
    vector_dup(wMax, seed, 1, 1, 1, 8, 0);
    m82_vu::bv();
    const int32_t fullVecs = n >> 6;
    for (int32_t v = 0; v < fullVecs; ++v) {
        __ubuf__ int32_t* chunk = const_cast<__ubuf__ int32_t*>(src + (v << 6));
        m82_vu::mn(1, 1, 1, 1, 8, 8, 8, wMin, chunk, wMin);
        m82_vu::mx(1, 1, 1, 1, 8, 8, 8, wMax, chunk, wMax);
        m82_vu::bv();
    }
    const int32_t rem = n & 63;
    if (rem != 0) {
        ls82_lmask(rem);
        __ubuf__ int32_t* tail = const_cast<__ubuf__ int32_t*>(src + (fullVecs << 6));
        m82_vu::mn(1, 1, 1, 1, 8, 8, 8, wMin, tail, wMin);
        m82_vu::mx(1, 1, 1, 1, 8, 8, 8, wMax, tail, wMax);
        m82_vu::bv();
        m82_vu::vmk(~0ULL, ~0ULL);
    }
    ls82_vminmax_finish(wMin, wMax, outLo, outHi);
}

#endif

}  // namespace ls82_core

#endif  // MESH_MP_VU_ACT_H
