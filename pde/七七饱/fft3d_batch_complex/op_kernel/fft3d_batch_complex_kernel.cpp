/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>

#include "kernel_operator.h"

namespace fft3d_impl
{

using namespace AscendC;

constexpr uint32_t kMaxRadixLen = 1024U;
constexpr float kPiHi = 3.1415927410F;
constexpr float kPiLo = -8.7422776573e-8F;
constexpr float kQuarterPi = 0.7853981634F;

struct KernelTiling
{
    uint32_t batch, nx, ny, nz;
    uint32_t inverse, normMode, axesMask, scaleBits;
    uint32_t blockDim, reserved;
};

union F32Bits
{
    float f;
    uint32_t u;
};

__aicore__ inline float BitsToFloat(uint32_t u)
{
    F32Bits b{};
    b.u = u;
    return b.f;
}

__aicore__ inline bool IsPow2(uint32_t n)
{
    return (n != 0U) && ((n & (n - 1U)) == 0U);
}

__aicore__ inline uint32_t NextPow2(uint32_t n)
{
    uint32_t m = 1U;
    while (m < n)
    {
        m <<= 1;
    }
    return m;
}

__aicore__ inline void PolySinCos(float r, float* outSin, float* outCos)
{
    const float r2 = r * r;
    const float s = r * (1.0F + r2 * (-1.66666667e-1F + r2 * (8.33333333e-3F - r2 * 1.98412698e-4F)));
    const float c = 1.0F + r2 * (-0.5F + r2 * (4.16666667e-2F + r2 * (-1.38888889e-3F + r2 * 2.48015873e-5F)));
    *outSin = s;
    *outCos = c;
}

__aicore__ inline void CosSinPiFrac(int64_t num, uint32_t den, float* outCos, float* outSin)
{
    const int64_t twoDen = static_cast<int64_t>(den) * 2LL;
    int64_t m = num % twoDen;
    if (m < 0LL)
    {
        m += twoDen;
    }
    const float qf = (den > 0U) ? (static_cast<float>(m) / static_cast<float>(static_cast<int32_t>(den))) : 0.0F;
    const float halfPi = 1.5707963268F;
    const float ang = qf * kPiHi + qf * kPiLo;
    int32_t oct = static_cast<int32_t>((ang + 0.3926990817F) / kQuarterPi);
    if (ang < 0.0F)
    {
        oct = 0;
    }
    const float r = ang - static_cast<float>(oct) * kQuarterPi;
    float s = 0.0F;
    float c = 0.0F;
    PolySinCos(r, &s, &c);
    (void)halfPi;
    const float kInvSqrt2 = 0.7071067812F;
    const float cosOct[8] = {1.0F, kInvSqrt2, 0.0F, -kInvSqrt2, -1.0F, -kInvSqrt2, 0.0F, kInvSqrt2};
    const float sinOct[8] = {0.0F, kInvSqrt2, 1.0F, kInvSqrt2, 0.0F, -kInvSqrt2, -1.0F, -kInvSqrt2};
    const uint32_t idx = static_cast<uint32_t>(oct) & 7U;
    *outCos = cosOct[idx] * c - sinOct[idx] * s;
    *outSin = sinOct[idx] * c + cosOct[idx] * s;
}

__aicore__ inline KernelTiling LoadKernelTiling(const __gm__ KernelTiling* raw)
{
    KernelTiling plan{};
    plan.batch = raw->batch;
    plan.nx = raw->nx;
    plan.ny = raw->ny;
    plan.nz = raw->nz;
    plan.inverse = raw->inverse;
    plan.normMode = raw->normMode;
    plan.axesMask = raw->axesMask;
    plan.scaleBits = raw->scaleBits;
    plan.blockDim = raw->blockDim;
    plan.reserved = raw->reserved;
    return plan;
}

#ifdef __DAV_C220_VEC__

__aicore__ inline void LoadF32(__ubuf__ float* dst, __gm__ float* src, uint32_t count)
{
    if (count == 0U)
    {
        return;
    }
    copy_gm_to_ubuf_align_b32(dst, src, 0, 1, count * 4U, 0, 0, 0, 0);
}

__aicore__ inline void StoreF32(__gm__ float* dst, __ubuf__ float* src, uint32_t count)
{
    if (count == 0U)
    {
        return;
    }
    copy_ubuf_to_gm_align_b32(dst, src, 0, 1, count * 4U, 0, 0, 0, 0);
}

__aicore__ inline void BitReversePermute(__ubuf__ float* re, __ubuf__ float* im, uint32_t m)
{
    uint32_t j = 0U;
    for (uint32_t i = 1U; i < m; ++i)
    {
        uint32_t bit = m >> 1;
        while ((j & bit) != 0U)
        {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j)
        {
            const float tr = re[i];
            const float ti = im[i];
            re[i] = re[j];
            im[i] = im[j];
            re[j] = tr;
            im[j] = ti;
        }
    }
}

__aicore__ inline void Radix2FftInUb(__ubuf__ float* re, __ubuf__ float* im, uint32_t m, bool inverse)
{
    BitReversePermute(re, im, m);
    const int64_t sign = inverse ? 1LL : -1LL;
    for (uint32_t len = 2U; len <= m; len <<= 1)
    {
        const uint32_t half = len >> 1;
        for (uint32_t j = 0U; j < half; ++j)
        {
            float wr = 0.0F;
            float wi = 0.0F;
            CosSinPiFrac(sign * 2LL * static_cast<int64_t>(j), len, &wr, &wi);
            for (uint32_t i = j; i < m; i += len)
            {
                const uint32_t k = i + half;
                const float ur = re[i];
                const float ui = im[i];
                const float vr = re[k] * wr - im[k] * wi;
                const float vi = re[k] * wi + im[k] * wr;
                re[i] = ur + vr;
                im[i] = ui + vi;
                re[k] = ur - vr;
                im[k] = ui - vi;
            }
        }
    }
    if (inverse)
    {
        const float invM = (m > 0U) ? (1.0F / static_cast<float>(static_cast<int32_t>(m))) : 1.0F;
        for (uint32_t i = 0U; i < m; ++i)
        {
            re[i] *= invM;
            im[i] *= invM;
        }
    }
}

__aicore__ inline void PrecomputeBluesteinChirp(__ubuf__ float* chRe, __ubuf__ float* chIm, uint32_t n, bool inverse)
{
    const uint64_t twoN = static_cast<uint64_t>(n) * 2ULL;
    const int64_t sign = inverse ? 1LL : -1LL;
    for (uint32_t k = 0U; k < n; ++k)
    {
        const uint64_t sq = (twoN > 0ULL) ? ((static_cast<uint64_t>(k) * static_cast<uint64_t>(k)) % twoN) : 0ULL;
        float c = 0.0F;
        float s = 0.0F;
        CosSinPiFrac(sign * static_cast<int64_t>(sq), n, &c, &s);
        chRe[k] = c;
        chIm[k] = s;
    }
}

__aicore__ inline void Bluestein1dInUb(__ubuf__ float* xRe, __ubuf__ float* xIm, __ubuf__ float* aRe,
                                       __ubuf__ float* aIm, __ubuf__ float* bRe, __ubuf__ float* bIm,
                                       __ubuf__ float* chRe, __ubuf__ float* chIm, uint32_t n, bool inverse)
{
    const uint32_t m = NextPow2(2U * n - 1U);
    PrecomputeBluesteinChirp(chRe, chIm, n, inverse);
    for (uint32_t i = 0U; i < m; ++i)
    {
        aRe[i] = 0.0F;
        aIm[i] = 0.0F;
        bRe[i] = 0.0F;
        bIm[i] = 0.0F;
    }
    for (uint32_t i = 0U; i < n; ++i)
    {
        aRe[i] = xRe[i] * chRe[i] - xIm[i] * chIm[i];
        aIm[i] = xRe[i] * chIm[i] + xIm[i] * chRe[i];
        bRe[i] = chRe[i];
        bIm[i] = -chIm[i];
        if (i > 0U)
        {
            bRe[m - i] = bRe[i];
            bIm[m - i] = bIm[i];
        }
    }
    Radix2FftInUb(aRe, aIm, m, false);
    Radix2FftInUb(bRe, bIm, m, false);
    for (uint32_t i = 0U; i < m; ++i)
    {
        const float tr = aRe[i] * bRe[i] - aIm[i] * bIm[i];
        const float ti = aRe[i] * bIm[i] + aIm[i] * bRe[i];
        aRe[i] = tr;
        aIm[i] = ti;
    }
    Radix2FftInUb(aRe, aIm, m, true);
    for (uint32_t k = 0U; k < n; ++k)
    {
        xRe[k] = aRe[k] * chRe[k] - aIm[k] * chIm[k];
        xIm[k] = aRe[k] * chIm[k] + aIm[k] * chRe[k];
    }
}

__aicore__ inline void TransformLine1d(__ubuf__ float* xRe, __ubuf__ float* xIm, __ubuf__ float* aRe,
                                       __ubuf__ float* aIm, __ubuf__ float* bRe, __ubuf__ float* bIm,
                                       __ubuf__ float* chRe, __ubuf__ float* chIm, uint32_t n, bool inverse, float scale)
{
    if (n > 1U)
    {
        if (IsPow2(n))
        {
            Radix2FftInUb(xRe, xIm, n, inverse);
            if (inverse)
            {
                const float nf = static_cast<float>(static_cast<int32_t>(n));
                for (uint32_t i = 0U; i < n; ++i)
                {
                    xRe[i] *= nf;
                    xIm[i] *= nf;
                }
            }
        }
        else
        {
            Bluestein1dInUb(xRe, xIm, aRe, aIm, bRe, bIm, chRe, chIm, n, inverse);
        }
    }
    if (scale != 1.0F)
    {
        for (uint32_t i = 0U; i < n; ++i)
        {
            xRe[i] *= scale;
            xIm[i] *= scale;
        }
    }
}

__aicore__ inline void LoadLine(__gm__ float* src, uint64_t base, uint64_t stride, uint32_t len, __ubuf__ float* re,
                                __ubuf__ float* im, __ubuf__ float* ioBuf)
{
    if (stride == 1ULL)
    {
        LoadF32(ioBuf, src + base * 2ULL, len * 2U);
        pipe_barrier(PIPE_ALL);
        for (uint32_t i = 0U; i < len; ++i)
        {
            re[i] = ioBuf[i * 2U];
            im[i] = ioBuf[i * 2U + 1U];
        }
        return;
    }
    for (uint32_t i = 0U; i < len; ++i)
    {
        LoadF32(ioBuf, src + (base + static_cast<uint64_t>(i) * stride) * 2ULL, 2U);
        pipe_barrier(PIPE_ALL);
        re[i] = ioBuf[0];
        im[i] = ioBuf[1];
    }
}

__aicore__ inline void StoreLine(__gm__ float* dst, uint64_t base, uint64_t stride, uint32_t len, __ubuf__ float* re,
                                 __ubuf__ float* im, __ubuf__ float* ioBuf)
{
    if (stride == 1ULL)
    {
        for (uint32_t i = 0U; i < len; ++i)
        {
            ioBuf[i * 2U] = re[i];
            ioBuf[i * 2U + 1U] = im[i];
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        StoreF32(dst + base * 2ULL, ioBuf, len * 2U);
        pipe_barrier(PIPE_ALL);
        return;
    }
    for (uint32_t i = 0U; i < len; ++i)
    {
        ioBuf[0] = re[i];
        ioBuf[1] = im[i];
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        StoreF32(dst + (base + static_cast<uint64_t>(i) * stride) * 2ULL, ioBuf, 2U);
        pipe_barrier(PIPE_ALL);
    }
}

__aicore__ inline void CopyVolume(__gm__ float* dst, __gm__ float* src, uint64_t floats, __ubuf__ float* buf)
{
    for (uint64_t p = 0ULL; p < floats; p += 2048ULL)
    {
        const uint32_t chunk = static_cast<uint32_t>((floats - p < 2048ULL) ? (floats - p) : 2048ULL);
        LoadF32(buf, src + p, chunk);
        pipe_barrier(PIPE_ALL);
        StoreF32(dst + p, buf, chunk);
        pipe_barrier(PIPE_ALL);
    }
}

__aicore__ inline void RunAxisPass(__gm__ float* src, __gm__ float* dst, uint32_t axis, const KernelTiling& plan,
                                   float scale, __ubuf__ float* xRe, __ubuf__ float* xIm, __ubuf__ float* aRe,
                                   __ubuf__ float* aIm, __ubuf__ float* bRe, __ubuf__ float* bIm, __ubuf__ float* chRe,
                                   __ubuf__ float* chIm, __ubuf__ float* ioBuf)
{
    const uint32_t nx = plan.nx;
    const uint32_t ny = plan.ny;
    const uint32_t nz = plan.nz;
    const uint64_t bStride = static_cast<uint64_t>(nx) * ny * nz;
    const uint32_t len = (axis == 0U) ? nx : ((axis == 1U) ? ny : nz);
    const uint64_t elemStride = (axis == 0U) ? (static_cast<uint64_t>(ny) * nz) : ((axis == 1U) ? nz : 1ULL);
    const bool inv = (plan.inverse != 0U);
    for (uint32_t b = 0U; b < plan.batch; ++b)
    {
        const uint64_t bOff = static_cast<uint64_t>(b) * bStride;
        const uint32_t outer = (axis == 0U) ? ny : nx;
        const uint32_t inner = (axis == 2U) ? ny : nz;
        for (uint32_t u = 0U; u < outer; ++u)
        {
            for (uint32_t v = 0U; v < inner; ++v)
            {
                uint64_t base = bOff;
                if (axis == 0U)
                {
                    base += static_cast<uint64_t>(u) * nz + v;
                }
                else if (axis == 1U)
                {
                    base += static_cast<uint64_t>(u) * ny * nz + v;
                }
                else
                {
                    base += static_cast<uint64_t>(u) * ny * nz + static_cast<uint64_t>(v) * nz;
                }
                LoadLine(src, base, elemStride, len, xRe, xIm, ioBuf);
                TransformLine1d(xRe, xIm, aRe, aIm, bRe, bIm, chRe, chIm, len, inv, scale);
                StoreLine(dst, base, elemStride, len, xRe, xIm, ioBuf);
            }
        }
    }
}

__aicore__ inline void RunSelectedAxes(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, const KernelTiling& plan)
{
    __ubuf__ float* xRe = reinterpret_cast<__ubuf__ float*>(0U);
    __ubuf__ float* xIm = reinterpret_cast<__ubuf__ float*>(4096U);
    __ubuf__ float* aRe = reinterpret_cast<__ubuf__ float*>(8192U);
    __ubuf__ float* aIm = reinterpret_cast<__ubuf__ float*>(12288U);
    __ubuf__ float* bRe = reinterpret_cast<__ubuf__ float*>(16384U);
    __ubuf__ float* bIm = reinterpret_cast<__ubuf__ float*>(20480U);
    __ubuf__ float* chRe = reinterpret_cast<__ubuf__ float*>(24576U);
    __ubuf__ float* chIm = reinterpret_cast<__ubuf__ float*>(28672U);
    __ubuf__ float* ioBuf = reinterpret_cast<__ubuf__ float*>(32768U);

    uint32_t axes[3];
    uint32_t nAxes = 0U;
    for (uint32_t a = 0U; a < 3U; ++a)
    {
        if ((plan.axesMask & (1U << a)) != 0U)
        {
            axes[nAxes++] = a;
        }
    }
    __gm__ float* xGm = reinterpret_cast<__gm__ float*>(x);
    __gm__ float* yGm = reinterpret_cast<__gm__ float*>(y);
    __gm__ float* wsGm = reinterpret_cast<__gm__ float*>(workspace);
    const uint64_t totalFloats = static_cast<uint64_t>(plan.batch) * plan.nx * plan.ny * plan.nz * 2ULL;
    if (nAxes == 0U)
    {
        CopyVolume(yGm, xGm, totalFloats, ioBuf);
        return;
    }
    const float finalScale = BitsToFloat(plan.scaleBits);
    __gm__ float* prevDst = xGm;
    for (uint32_t i = 0U; i < nAxes; ++i)
    {
        __gm__ float* src = prevDst;
        __gm__ float* dst = ((nAxes - i) % 2U == 1U) ? yGm : wsGm;
        const float sc = (i + 1U == nAxes) ? finalScale : 1.0F;
        RunAxisPass(src, dst, axes[i], plan, sc, xRe, xIm, aRe, aIm, bRe, bIm, chRe, chIm, ioBuf);
        prevDst = dst;
    }
}

#endif

__aicore__ inline void ExecuteFft3dBatchComplex(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    const KernelTiling plan = LoadKernelTiling(reinterpret_cast<const __gm__ KernelTiling*>(tiling));
    if (GetBlockIdx() == 0U)
    {
        RunSelectedAxes(x, y, workspace, plan);
    }
#else
    (void)x;
    (void)y;
    (void)workspace;
    (void)tiling;
#endif
}

}  // namespace fft3d_impl

#ifndef FFT3D_BATCH_COMPLEX_OPP
extern "C" __global__ __aicore__ void fft3d_batch_complex_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR workspace,
                                                                 GM_ADDR tiling)
{
    fft3d_impl::ExecuteFft3dBatchComplex(x, y, workspace, tiling);
}

#ifndef __CCE_KT_TEST__
extern "C" void fft3d_batch_complex_do(uint32_t blockDim, void* stream, uint8_t* x, uint8_t* y, uint8_t* workspace,
                                       uint8_t* tiling)
{
    fft3d_batch_complex_kernel<<<blockDim, nullptr, stream>>>(x, y, workspace, tiling);
}
#endif
#endif
