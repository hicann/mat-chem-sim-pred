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

namespace revin_impl
{

using namespace AscendC;

constexpr uint32_t kPathLen1 = 0U;
constexpr uint32_t kPathContigC1 = 1U;
constexpr uint32_t kPathWideC64 = 2U;
constexpr uint32_t kMaxChannels = 64U;
constexpr uint32_t kQNaNBits = 0x7FC00000U;

union FloatBits
{
    float f;
    uint32_t u;
};

struct KernelTiling
{
    uint32_t batch, length, channels, affine;
    uint32_t epsBits, pathKey, blockDim, tileRows;
};

__aicore__ inline float BitsToFloat(uint32_t u)
{
    FloatBits b{};
    b.u = u;
    return b.f;
}

__aicore__ inline uint32_t FloatToBits(float f)
{
    FloatBits b{};
    b.f = f;
    return b.u;
}

__aicore__ inline bool IsNanF32(float v) { return (FloatToBits(v) & 0x7FFFFFFFU) > 0x7F800000U; }

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

__aicore__ inline KernelTiling LoadKernelTiling(const __gm__ KernelTiling* raw)
{
    KernelTiling plan{};
    plan.batch = raw->batch;
    plan.length = raw->length;
    plan.channels = raw->channels;
    plan.affine = raw->affine;
    plan.epsBits = raw->epsBits;
    plan.pathKey = raw->pathKey;
    plan.blockDim = raw->blockDim;
    plan.tileRows = raw->tileRows;
    return plan;
}

#ifdef __DAV_C220_VEC__

__aicore__ inline void LoadFloats(__ubuf__ float* dst, __gm__ float* src, uint32_t count)
{
    if (count == 0U)
    {
        return;
    }
    copy_gm_to_ubuf_align_b32(dst, src, 0, 1, count * 4U, 0, 0, 0, 0);
}

__aicore__ inline void StoreFloats(__gm__ float* dst, __ubuf__ float* src, uint32_t count)
{
    if (count == 0U)
    {
        return;
    }
    copy_ubuf_to_gm_align_b32(dst, src, 0, 1, count * 4U, 0, 0, 0, 0);
}

__aicore__ inline float HardwareSqrt(float val, __ubuf__ float* scratch)
{
    if (val <= 0.0F)
    {
        return 0.0F;
    }
    scratch[0] = val;
    set_flag(PIPE_S, PIPE_V, EVENT_ID6);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
    set_mask_norm();
    set_vector_mask(0ULL, 1ULL);
    vsqrt(scratch, scratch, 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
    float root = scratch[0];
    if (root > 0.0F)
    {
        root = 0.5F * (root + val / root);
    }
    return root;
}

__aicore__ inline void LoadAffineParams(GM_ADDR gamma, GM_ADDR beta, uint32_t channels, uint32_t affine,
                                        __ubuf__ float* gUb, __ubuf__ float* bUb)
{
    if (affine == 0U)
    {
        return;
    }
    LoadFloats(gUb, reinterpret_cast<__gm__ float*>(gamma), channels);
    LoadFloats(bUb, reinterpret_cast<__gm__ float*>(beta), channels);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
}

__aicore__ inline void RunLen1(GM_ADDR x, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR stdev,
                               const KernelTiling& plan)
{
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    if (cores == 0U || plan.channels == 0U)
    {
        return;
    }
    const uint32_t total = plan.batch * plan.channels;
    const uint32_t i0 = (cores > 0U) ? static_cast<uint32_t>((static_cast<uint64_t>(total) * core) / cores) : 0U;
    const uint32_t i1 =
        (cores > 0U) ? static_cast<uint32_t>((static_cast<uint64_t>(total) * (core + 1U)) / cores) : 0U;
    __ubuf__ float* xUb = reinterpret_cast<__ubuf__ float*>(0U);
    __ubuf__ float* yUb = reinterpret_cast<__ubuf__ float*>(4096U);
    __ubuf__ float* sUb = reinterpret_cast<__ubuf__ float*>(8192U);
    __ubuf__ float* bUb = reinterpret_cast<__ubuf__ float*>(12288U);
    if (plan.affine != 0U)
    {
        LoadFloats(bUb, reinterpret_cast<__gm__ float*>(beta), plan.channels);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    }
    for (uint32_t pos = i0; pos < i1; pos += 1024U)
    {
        const uint32_t n = MinU32(1024U, i1 - pos);
        LoadFloats(xUb, reinterpret_cast<__gm__ float*>(x) + pos, n);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (uint32_t k = 0U; k < n; ++k)
        {
            const float v = xUb[k];
            const bool isNan = IsNanF32(v);
            sUb[k] = isNan ? v : 0.0F;
            const uint32_t c = (plan.channels > 0U) ? ((pos + k) % plan.channels) : 0U;
            yUb[k] = isNan ? v : ((plan.affine != 0U) ? bUb[c] : 0.0F);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        StoreFloats(reinterpret_cast<__gm__ float*>(mean) + pos, xUb, n);
        StoreFloats(reinterpret_cast<__gm__ float*>(stdev) + pos, sUb, n);
        StoreFloats(reinterpret_cast<__gm__ float*>(y) + pos, yUb, n);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
}

__aicore__ inline uint32_t ComputeColumnMeanScalar(__ubuf__ float* xUb, uint32_t length, uint32_t channels, uint32_t c,
                                                   float* outSum, float* outFirst, bool* outAllEq)
{
    uint32_t cnt = 0U;
    float sum = 0.0F;
    float comp = 0.0F;
    float firstVal = 0.0F;
    bool allEq = true;
    for (uint32_t t = 0U; t < length; ++t)
    {
        const float v = xUb[t * channels + c];
        if (IsNanF32(v))
        {
            continue;
        }
        if (cnt == 0U)
        {
            firstVal = v;
        }
        else if (v != firstVal)
        {
            allEq = false;
        }
        const float yv = v - comp;
        const float tt = sum + yv;
        comp = (tt - sum) - yv;
        sum = tt;
        ++cnt;
    }
    *outSum = sum;
    *outFirst = firstVal;
    *outAllEq = allEq;
    return cnt;
}

__aicore__ inline void ComputeColumnStatsScalar(__ubuf__ float* xUb, uint32_t length, uint32_t channels, uint32_t c,
                                                __ubuf__ float* sqScratch, float* outMean, float* outStd)
{
    float sum = 0.0F;
    float firstVal = 0.0F;
    bool allEq = true;
    const uint32_t cnt = ComputeColumnMeanScalar(xUb, length, channels, c, &sum, &firstVal, &allEq);
    if (cnt == 0U)
    {
        *outMean = BitsToFloat(kQNaNBits);
        *outStd = BitsToFloat(kQNaNBits);
        return;
    }
    if (allEq)
    {
        *outMean = firstVal;
        *outStd = 0.0F;
        return;
    }
    const float cntF = static_cast<float>(static_cast<int32_t>(cnt));
    const float mn = (cntF > 0.0F) ? (sum / cntF) : 0.0F;
    float vsum = 0.0F;
    float vcomp = 0.0F;
    for (uint32_t t = 0U; t < length; ++t)
    {
        const float v = xUb[t * channels + c];
        if (IsNanF32(v))
        {
            continue;
        }
        const float d = v - mn;
        const float yv = (d * d) - vcomp;
        const float tt = vsum + yv;
        vcomp = (tt - vsum) - yv;
        vsum = tt;
    }
    *outMean = mn;
    *outStd = HardwareSqrt((cntF > 0.0F) ? (vsum / cntF) : 0.0F, sqScratch);
}

__aicore__ inline void NormalizeColumnInUb(__ubuf__ float* xUb, __ubuf__ float* yUb, uint32_t length, uint32_t channels,
                                           uint32_t c, float mn, float sd, float eps, uint32_t affine, float gVal,
                                           float bVal)
{
    const float den = sd + eps;
    const bool zeroOut = (sd == 0.0F || den == 0.0F);
    const float inv = (den != 0.0F && !zeroOut) ? (1.0F / den) : 0.0F;
    for (uint32_t t = 0U; t < length; ++t)
    {
        const float v = xUb[t * channels + c];
        if (IsNanF32(v))
        {
            yUb[t * channels + c] = v;
            continue;
        }
        const float nv = zeroOut ? 0.0F : ((v - mn) * inv);
        yUb[t * channels + c] = (affine != 0U) ? (nv * gVal + bVal) : nv;
    }
}

__aicore__ inline void VectorizeContigC1(__ubuf__ float* xUb, __ubuf__ float* yUb, uint32_t length, float mn, float sd,
                                         float eps, uint32_t affine, float gVal, float bVal)
{
    const uint32_t aligned = (length + 63U) & ~63U;
    const float den = sd + eps;
    float inv = (sd != 0.0F && den != 0.0F) ? (1.0F / den) : 0.0F;
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    const uint8_t rep = static_cast<uint8_t>(aligned >> 6);
    vadds(yUb, xUb, -mn, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(yUb, yUb, inv, rep, 1, 1, 8, 8);
    if (affine != 0U)
    {
        pipe_barrier(PIPE_V);
        vmuls(yUb, yUb, gVal, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(yUb, yUb, bVal, rep, 1, 1, 8, 8);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
}

__aicore__ inline void RunContigC1Batch(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR stdev, uint32_t b, uint32_t length,
                                        float eps, uint32_t affine, float gVal, float bVal)
{
    __ubuf__ float* xUb = reinterpret_cast<__ubuf__ float*>(0U);
    __ubuf__ float* yUb = reinterpret_cast<__ubuf__ float*>(16384U);
    __ubuf__ float* mUb = reinterpret_cast<__ubuf__ float*>(32768U);
    __ubuf__ float* sUb = reinterpret_cast<__ubuf__ float*>(33024U);
    __ubuf__ float* sqUb = reinterpret_cast<__ubuf__ float*>(33280U);
    const uint64_t off = static_cast<uint64_t>(b) * length;
    LoadFloats(xUb, reinterpret_cast<__gm__ float*>(x) + off, length);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    float mn = 0.0F;
    float sd = 0.0F;
    ComputeColumnStatsScalar(xUb, length, 1U, 0U, sqUb, &mn, &sd);
    mUb[0] = mn;
    sUb[0] = sd;
    if (IsNanF32(mn))
    {
        for (uint32_t t = 0U; t < length; ++t)
        {
            yUb[t] = xUb[t];
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    }
    else
    {
        VectorizeContigC1(xUb, yUb, length, mn, sd, eps, affine, gVal, bVal);
    }
    StoreFloats(reinterpret_cast<__gm__ float*>(y) + off, yUb, length);
    StoreFloats(reinterpret_cast<__gm__ float*>(mean) + b, mUb, 1U);
    StoreFloats(reinterpret_cast<__gm__ float*>(stdev) + b, sUb, 1U);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
}

__aicore__ inline void RunContigC1(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR stdev,
                                   const KernelTiling& plan)
{
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    if (cores == 0U)
    {
        return;
    }
    __ubuf__ float* gUb = reinterpret_cast<__ubuf__ float*>(33536U);
    __ubuf__ float* bUb = reinterpret_cast<__ubuf__ float*>(33792U);
    LoadAffineParams(gamma, beta, 1U, plan.affine, gUb, bUb);
    const float gVal = (plan.affine != 0U) ? gUb[0] : 1.0F;
    const float bVal = (plan.affine != 0U) ? bUb[0] : 0.0F;
    const float eps = BitsToFloat(plan.epsBits);
    const uint32_t b0 = (cores > 0U) ? ((plan.batch * core) / cores) : 0U;
    const uint32_t b1 = (cores > 0U) ? ((plan.batch * (core + 1U)) / cores) : 0U;
    for (uint32_t b = b0; b < b1; ++b)
    {
        RunContigC1Batch(x, y, mean, stdev, b, plan.length, eps, plan.affine, gVal, bVal);
    }
}

__aicore__ inline void AccumulateWide64Mean(__gm__ float* gx, uint32_t length, __ubuf__ float* buf, __ubuf__ float* cln,
                                            __ubuf__ float* val, __ubuf__ float* zero, __ubuf__ float* one,
                                            __ubuf__ float* sum64, __ubuf__ float* cnt64)
{
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    vector_dup(zero, 0.0F, 1, 1, 1, 8, 8);
    vector_dup(one, 1.0F, 1, 1, 1, 8, 8);
    vector_dup(sum64, 0.0F, 1, 1, 1, 8, 8);
    vector_dup(cnt64, 0.0F, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    for (uint32_t r = 0U; r < length; r += 64U)
    {
        const uint32_t n = MinU32(64U, length - r);
        copy_gm_to_ubuf(buf, gx + static_cast<uint64_t>(r) * 64ULL, 0, 1, static_cast<uint16_t>(n * 8U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        for (uint32_t k = 0U; k < n; ++k)
        {
            vcmp_eq(buf + k * 64U, buf + k * 64U, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vsel(cln, buf + k * 64U, zero, 1, 1, 1, 1, 8, 8, 8);
            vsel(val, one, zero, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(sum64, sum64, cln, 1, 1, 1, 1, 8, 8, 8);
            vadd(cnt64, cnt64, val, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }
}

__aicore__ inline void AccumulateWide64Var(__gm__ float* gx, uint32_t length, __ubuf__ float* buf, __ubuf__ float* cln,
                                           __ubuf__ float* zero, __ubuf__ float* mn64, __ubuf__ float* var64)
{
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    vector_dup(var64, 0.0F, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    for (uint32_t r = 0U; r < length; r += 64U)
    {
        const uint32_t n = MinU32(64U, length - r);
        copy_gm_to_ubuf(buf, gx + static_cast<uint64_t>(r) * 64ULL, 0, 1, static_cast<uint16_t>(n * 8U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        for (uint32_t k = 0U; k < n; ++k)
        {
            vsub(cln, buf + k * 64U, mn64, 1, 1, 1, 1, 8, 8, 8);
            vcmp_eq(buf + k * 64U, buf + k * 64U, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vsel(cln, cln, zero, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(var64, cln, cln, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }
}

__aicore__ inline void EmitWide64Batch(__gm__ float* gx, __gm__ float* gy, uint32_t length, __ubuf__ float* buf,
                                       __ubuf__ float* mn64, __ubuf__ float* inv64, __ubuf__ float* g64,
                                       __ubuf__ float* b64, uint32_t affine)
{
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    for (uint32_t r = 0U; r < length; r += 64U)
    {
        const uint32_t n = MinU32(64U, length - r);
        copy_gm_to_ubuf(buf, gx + static_cast<uint64_t>(r) * 64ULL, 0, 1, static_cast<uint16_t>(n * 8U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vsub(buf, buf, mn64, static_cast<uint8_t>(n), 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vmul(buf, buf, inv64, static_cast<uint8_t>(n), 1, 1, 1, 8, 8, 0);
        if (affine != 0U)
        {
            pipe_barrier(PIPE_V);
            vmul(buf, buf, g64, static_cast<uint8_t>(n), 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            vadd(buf, buf, b64, static_cast<uint8_t>(n), 1, 1, 1, 8, 8, 0);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        copy_ubuf_to_gm(gy + static_cast<uint64_t>(r) * 64ULL, buf, 0, 1, static_cast<uint16_t>(n * 8U), 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
}

__aicore__ inline void RunWideC64Batch(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR stdev, uint32_t b, float eps,
                                       const KernelTiling& plan)
{
    __ubuf__ float* buf = reinterpret_cast<__ubuf__ float*>(0U);
    __ubuf__ float* cln = reinterpret_cast<__ubuf__ float*>(16384U);
    __ubuf__ float* val = reinterpret_cast<__ubuf__ float*>(16640U);
    __ubuf__ float* zero = reinterpret_cast<__ubuf__ float*>(16896U);
    __ubuf__ float* one = reinterpret_cast<__ubuf__ float*>(17152U);
    __ubuf__ float* sum64 = reinterpret_cast<__ubuf__ float*>(17408U);
    __ubuf__ float* cnt64 = reinterpret_cast<__ubuf__ float*>(17664U);
    __ubuf__ float* mn64 = reinterpret_cast<__ubuf__ float*>(17920U);
    __ubuf__ float* var64 = reinterpret_cast<__ubuf__ float*>(18176U);
    __ubuf__ float* sd64 = reinterpret_cast<__ubuf__ float*>(18432U);
    __ubuf__ float* inv64 = reinterpret_cast<__ubuf__ float*>(18688U);
    __ubuf__ float* g64 = reinterpret_cast<__ubuf__ float*>(18944U);
    __ubuf__ float* b64 = reinterpret_cast<__ubuf__ float*>(19200U);
    const uint64_t bOff = static_cast<uint64_t>(b) * plan.length * 64ULL;
    __gm__ float* gx = reinterpret_cast<__gm__ float*>(x) + bOff;
    __gm__ float* gy = reinterpret_cast<__gm__ float*>(y) + bOff;
    AccumulateWide64Mean(gx, plan.length, buf, cln, val, zero, one, sum64, cnt64);
    vdiv(mn64, sum64, cnt64, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    AccumulateWide64Var(gx, plan.length, buf, cln, zero, mn64, var64);
    vdiv(var64, var64, cnt64, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsqrt(sd64, var64, 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ float*>(mean) + b * 64U, mn64, 0, 1, 8, 0, 0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ float*>(stdev) + b * 64U, sd64, 0, 1, 8, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    vadds(inv64, sd64, eps, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(inv64, one, inv64, 1, 1, 1, 1, 8, 8, 8);
    vcmp_eq(sd64, zero, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(inv64, zero, inv64, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    EmitWide64Batch(gx, gy, plan.length, buf, mn64, inv64, g64, b64, plan.affine);
}

__aicore__ inline void RunWideC64(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR stdev,
                                  const KernelTiling& plan)
{
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    if (cores == 0U)
    {
        return;
    }
    if (plan.affine != 0U)
    {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ float*>(18944U), reinterpret_cast<__gm__ float*>(gamma), 0, 1, 8, 0,
                        0);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ float*>(19200U), reinterpret_cast<__gm__ float*>(beta), 0, 1, 8, 0,
                        0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    }
    const float eps = BitsToFloat(plan.epsBits);
    const uint32_t b0 = (cores > 0U) ? ((plan.batch * core) / cores) : 0U;
    const uint32_t b1 = (cores > 0U) ? ((plan.batch * (core + 1U)) / cores) : 0U;
    for (uint32_t b = b0; b < b1; ++b)
    {
        RunWideC64Batch(x, y, mean, stdev, b, eps, plan);
    }
}

__aicore__ inline void RunGeneralResidentBatch(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR stdev, uint32_t b,
                                               __ubuf__ float* gUb, __ubuf__ float* bUb, const KernelTiling& plan)
{
    __ubuf__ float* xUb = reinterpret_cast<__ubuf__ float*>(0U);
    __ubuf__ float* yUb = reinterpret_cast<__ubuf__ float*>(16384U);
    __ubuf__ float* mUb = reinterpret_cast<__ubuf__ float*>(32768U);
    __ubuf__ float* sUb = reinterpret_cast<__ubuf__ float*>(33024U);
    __ubuf__ float* sqUb = reinterpret_cast<__ubuf__ float*>(33280U);
    const uint32_t batchF = plan.length * plan.channels;
    const uint64_t off = static_cast<uint64_t>(b) * batchF;
    LoadFloats(xUb, reinterpret_cast<__gm__ float*>(x) + off, batchF);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const float eps = BitsToFloat(plan.epsBits);
    for (uint32_t c = 0U; c < plan.channels; ++c)
    {
        float mn = 0.0F;
        float sd = 0.0F;
        ComputeColumnStatsScalar(xUb, plan.length, plan.channels, c, sqUb, &mn, &sd);
        mUb[c] = mn;
        sUb[c] = sd;
        const float gVal = (plan.affine != 0U) ? gUb[c] : 1.0F;
        const float bVal = (plan.affine != 0U) ? bUb[c] : 0.0F;
        NormalizeColumnInUb(xUb, yUb, plan.length, plan.channels, c, mn, sd, eps, plan.affine, gVal, bVal);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    StoreFloats(reinterpret_cast<__gm__ float*>(y) + off, yUb, batchF);
    StoreFloats(reinterpret_cast<__gm__ float*>(mean) + static_cast<uint64_t>(b) * plan.channels, mUb, plan.channels);
    StoreFloats(reinterpret_cast<__gm__ float*>(stdev) + static_cast<uint64_t>(b) * plan.channels, sUb, plan.channels);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
}

__aicore__ inline void AccumulateStreamMean(__gm__ float* gx, uint32_t length, uint32_t channels, uint32_t tileRows,
                                            __ubuf__ float* xUb, uint32_t cnt[kMaxChannels], float sum[kMaxChannels],
                                            float firstVal[kMaxChannels], bool allEq[kMaxChannels])
{
    for (uint32_t c = 0U; c < channels; ++c)
    {
        cnt[c] = 0U;
        sum[c] = 0.0F;
        firstVal[c] = 0.0F;
        allEq[c] = true;
    }
    for (uint32_t r0 = 0U; r0 < length; r0 += tileRows)
    {
        const uint32_t rows = MinU32(tileRows, length - r0);
        LoadFloats(xUb, gx + static_cast<uint64_t>(r0) * channels, rows * channels);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (uint32_t t = 0U; t < rows; ++t)
        {
            for (uint32_t c = 0U; c < channels; ++c)
            {
                const float v = xUb[t * channels + c];
                if (IsNanF32(v))
                {
                    continue;
                }
                if (cnt[c] == 0U)
                {
                    firstVal[c] = v;
                }
                else if (v != firstVal[c])
                {
                    allEq[c] = false;
                }
                sum[c] += v;
                ++cnt[c];
            }
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
}

__aicore__ inline void LoadTileSync(__ubuf__ float* dst, __gm__ float* src, uint32_t count)
{
    LoadFloats(dst, src, count);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
}

__aicore__ inline void AccumulateStreamVar(__gm__ float* gx, uint32_t length, uint32_t channels, uint32_t tileRows,
                                           __ubuf__ float* xUb, __ubuf__ float* mUb, const bool allEq[kMaxChannels],
                                           float vsum[kMaxChannels])
{
    for (uint32_t c = 0U; c < channels; ++c)
    {
        vsum[c] = 0.0F;
    }
    for (uint32_t r0 = 0U; r0 < length; r0 += tileRows)
    {
        const uint32_t rows = MinU32(tileRows, length - r0);
        LoadTileSync(xUb, gx + static_cast<uint64_t>(r0) * channels, rows * channels);
        for (uint32_t t = 0U; t < rows; ++t)
        {
            for (uint32_t c = 0U; c < channels; ++c)
            {
                const float v = xUb[t * channels + c];
                if (!IsNanF32(v) && !allEq[c])
                {
                    const float d = v - mUb[c];
                    vsum[c] += d * d;
                }
            }
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
}

__aicore__ inline void EmitStreamNormalized(__gm__ float* gx, __gm__ float* gy, __ubuf__ float* xUb,
                                            __ubuf__ float* yUb, __ubuf__ float* mUb, __ubuf__ float* sUb,
                                            __ubuf__ float* gUb, __ubuf__ float* bUb, const KernelTiling& plan)
{
    const float eps = BitsToFloat(plan.epsBits);
    for (uint32_t r0 = 0U; r0 < plan.length; r0 += plan.tileRows)
    {
        const uint32_t rows = MinU32(plan.tileRows, plan.length - r0);
        LoadTileSync(xUb, gx + static_cast<uint64_t>(r0) * plan.channels, rows * plan.channels);
        for (uint32_t c = 0U; c < plan.channels; ++c)
        {
            const float gVal = (plan.affine != 0U) ? gUb[c] : 1.0F;
            const float bVal = (plan.affine != 0U) ? bUb[c] : 0.0F;
            NormalizeColumnInUb(xUb, yUb, rows, plan.channels, c, mUb[c], sUb[c], eps, plan.affine, gVal, bVal);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        StoreFloats(gy + static_cast<uint64_t>(r0) * plan.channels, yUb, rows * plan.channels);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
}

__aicore__ inline void RunGeneralStreamBatch(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR stdev, uint32_t b,
                                             __ubuf__ float* gUb, __ubuf__ float* bUb, const KernelTiling& plan)
{
    __ubuf__ float* xUb = reinterpret_cast<__ubuf__ float*>(0U);
    __ubuf__ float* yUb = reinterpret_cast<__ubuf__ float*>(16384U);
    __ubuf__ float* mUb = reinterpret_cast<__ubuf__ float*>(32768U);
    __ubuf__ float* sUb = reinterpret_cast<__ubuf__ float*>(33024U);
    __ubuf__ float* sqUb = reinterpret_cast<__ubuf__ float*>(33280U);
    const uint64_t bOff = static_cast<uint64_t>(b) * plan.length * plan.channels;
    __gm__ float* gx = reinterpret_cast<__gm__ float*>(x) + bOff;
    __gm__ float* gy = reinterpret_cast<__gm__ float*>(y) + bOff;

    uint32_t cnt[kMaxChannels];
    float sum[kMaxChannels];
    float firstVal[kMaxChannels];
    bool allEq[kMaxChannels];
    AccumulateStreamMean(gx, plan.length, plan.channels, plan.tileRows, xUb, cnt, sum, firstVal, allEq);
    for (uint32_t c = 0U; c < plan.channels; ++c)
    {
        const float cntF = static_cast<float>(static_cast<int32_t>(cnt[c]));
        mUb[c] = (cntF > 0.0F) ? (allEq[c] ? firstVal[c] : (sum[c] / cntF)) : BitsToFloat(kQNaNBits);
    }
    float vsum[kMaxChannels];
    AccumulateStreamVar(gx, plan.length, plan.channels, plan.tileRows, xUb, mUb, allEq, vsum);
    for (uint32_t c = 0U; c < plan.channels; ++c)
    {
        const float cntF = static_cast<float>(static_cast<int32_t>(cnt[c]));
        sUb[c] = (cntF > 0.0F) ? (allEq[c] ? 0.0F : HardwareSqrt(vsum[c] / cntF, sqUb)) : BitsToFloat(kQNaNBits);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    StoreFloats(reinterpret_cast<__gm__ float*>(mean) + static_cast<uint64_t>(b) * plan.channels, mUb, plan.channels);
    StoreFloats(reinterpret_cast<__gm__ float*>(stdev) + static_cast<uint64_t>(b) * plan.channels, sUb, plan.channels);
    EmitStreamNormalized(gx, gy, xUb, yUb, mUb, sUb, gUb, bUb, plan);
}

__aicore__ inline void RunGeneral(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR stdev,
                                  const KernelTiling& plan)
{
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    if (cores == 0U || plan.tileRows == 0U)
    {
        return;
    }
    __ubuf__ float* gUb = reinterpret_cast<__ubuf__ float*>(33536U);
    __ubuf__ float* bUb = reinterpret_cast<__ubuf__ float*>(33792U);
    LoadAffineParams(gamma, beta, plan.channels, plan.affine, gUb, bUb);
    const uint32_t b0 = (cores > 0U) ? ((plan.batch * core) / cores) : 0U;
    const uint32_t b1 = (cores > 0U) ? ((plan.batch * (core + 1U)) / cores) : 0U;
    const bool resident = (plan.length * plan.channels <= 4096U);
    for (uint32_t b = b0; b < b1; ++b)
    {
        if (resident)
        {
            RunGeneralResidentBatch(x, y, mean, stdev, b, gUb, bUb, plan);
        }
        else
        {
            RunGeneralStreamBatch(x, y, mean, stdev, b, gUb, bUb, plan);
        }
    }
}

#endif  // __DAV_C220_VEC__

__aicore__ inline void ExecuteRevINNorm(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR stdev,
                                        const KernelTiling& plan)
{
#ifdef __DAV_C220_VEC__
    if (plan.pathKey == kPathLen1)
    {
        RunLen1(x, beta, y, mean, stdev, plan);
        return;
    }
    if (plan.pathKey == kPathContigC1)
    {
        RunContigC1(x, gamma, beta, y, mean, stdev, plan);
        return;
    }
    if (plan.pathKey == kPathWideC64)
    {
        RunWideC64(x, gamma, beta, y, mean, stdev, plan);
        return;
    }
    RunGeneral(x, gamma, beta, y, mean, stdev, plan);
#else
    (void)x;
    (void)gamma;
    (void)beta;
    (void)y;
    (void)mean;
    (void)stdev;
    (void)plan;
#endif
}

}  // namespace revin_impl

#ifndef REVIN_NORM_OPP

extern "C" __global__ __aicore__ void revin_norm_kernel(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean,
                                                        GM_ADDR stdev, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const revin_impl::KernelTiling plan =
        revin_impl::LoadKernelTiling(reinterpret_cast<const __gm__ revin_impl::KernelTiling*>(tiling));
    revin_impl::ExecuteRevINNorm(x, gamma, beta, y, mean, stdev, plan);
}

extern "C" void revin_norm_kernel_do(uint32_t blockDim, void* stream, const uint8_t* x, const uint8_t* gamma,
                                     const uint8_t* beta, uint8_t* y, uint8_t* mean, uint8_t* stdev,
                                     const uint8_t* tiling)
{
    revin_norm_kernel<<<blockDim, nullptr, stream>>>(const_cast<uint8_t*>(x), const_cast<uint8_t*>(gamma),
                                                     const_cast<uint8_t*>(beta), y, mean, stdev,
                                                     const_cast<uint8_t*>(tiling));
}

#endif  // REVIN_NORM_OPP
