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

namespace rbb_impl
{

using namespace AscendC;

constexpr uint32_t kChunkEdges = 256U;
constexpr float kPiHi = 3.141592502593994140625F;
constexpr float kPiLo = 1.5099579909783764e-7F;
constexpr float kPiF = 3.14159265358979323846F;

struct KernelTiling
{
    uint32_t totalEdges, nb, pOrder, isHalf;
    uint32_t rcBits, rminBits, c0Bits, blockDim;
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

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

__aicore__ inline float SinPiExact(float x)
{
    const int32_t k = static_cast<int32_t>(x + ((x >= 0.0F) ? 0.5F : -0.5F));
    const float frac = x - static_cast<float>(k);
    const float t = frac * kPiHi + frac * kPiLo;
    const float t2 = t * t;
    float p = -2.5052108e-8F;
    p = p * t2 + 2.7557319e-6F;
    p = p * t2 - 1.9841270e-4F;
    p = p * t2 + 8.3333338e-3F;
    p = p * t2 - 1.6666667e-1F;
    const float s = t + t * t2 * p;
    return ((k & 1) != 0) ? -s : s;
}

__aicore__ inline KernelTiling LoadKernelTiling(const __gm__ KernelTiling* raw)
{
    KernelTiling plan{};
    plan.totalEdges = raw->totalEdges;
    plan.nb = raw->nb;
    plan.pOrder = raw->pOrder;
    plan.isHalf = raw->isHalf;
    plan.rcBits = raw->rcBits;
    plan.rminBits = raw->rminBits;
    plan.c0Bits = raw->c0Bits;
    plan.blockDim = raw->blockDim;
    return plan;
}

#ifdef __DAV_C220_VEC__

template <typename T>
__aicore__ inline void LoadB32(__ubuf__ T* dst, __gm__ T* src, uint32_t cnt)
{
    if (cnt == 0U)
    {
        return;
    }
    if ((cnt & 7U) == 0U && ((reinterpret_cast<uint64_t>(src) & 31ULL) == 0ULL))
    {
        copy_gm_to_ubuf(dst, src, 0, 1, static_cast<uint16_t>(cnt >> 3), 0, 0);
        return;
    }
    copy_gm_to_ubuf_align_b32(dst, src, 0, 1, cnt * 4U, 0, 0, 0, 0);
}

__aicore__ inline void LoadF32(__ubuf__ float* dst, __gm__ float* src, uint32_t cnt)
{
    LoadB32<float>(dst, src, cnt);
}

__aicore__ inline void LoadI32(__ubuf__ int32_t* dst, __gm__ int32_t* src, uint32_t cnt)
{
    LoadB32<int32_t>(dst, src, cnt);
}

__aicore__ inline void LoadF16(__ubuf__ half* dst, __gm__ half* src, uint32_t cnt)
{
    if (cnt == 0U)
    {
        return;
    }
    if ((cnt & 15U) == 0U && ((reinterpret_cast<uint64_t>(src) & 31ULL) == 0ULL))
    {
        copy_gm_to_ubuf(dst, src, 0, 1, static_cast<uint16_t>(cnt >> 4), 0, 0);
        return;
    }
    copy_gm_to_ubuf_align_b16(dst, src, 0, 1, cnt * 2U, 0, 0, 0, 0);
}

__aicore__ inline void StoreF32(__gm__ float* dst, __ubuf__ float* src, uint32_t cnt)
{
    if (cnt == 0U)
    {
        return;
    }
    if ((cnt & 7U) == 0U && ((reinterpret_cast<uint64_t>(dst) & 31ULL) == 0ULL))
    {
        copy_ubuf_to_gm(dst, src, 0, 1, static_cast<uint16_t>(cnt >> 3), 0, 0);
        return;
    }
    copy_ubuf_to_gm_align_b32(dst, src, 0, 1, cnt * 4U, 0, 0, 0, 0);
}

__aicore__ inline void StoreF16(__gm__ half* dst, __ubuf__ half* src, uint32_t cnt)
{
    if (cnt == 0U)
    {
        return;
    }
    if ((cnt & 15U) == 0U && ((reinterpret_cast<uint64_t>(dst) & 31ULL) == 0ULL))
    {
        copy_ubuf_to_gm(dst, src, 0, 1, static_cast<uint16_t>(cnt >> 4), 0, 0);
        return;
    }
    copy_ubuf_to_gm_align_b16(dst, src, 0, 1, cnt * 2U, 0, 0, 0, 0);
}

__aicore__ inline void EvalEdge(__ubuf__ float* outRow, float distVal, int32_t idxVal, float rc, float rmin, float c0,
                                uint32_t nb, uint32_t pOrder)
{
    if (idxVal == -1 || distVal >= rc)
    {
        for (uint32_t j = 0U; j < nb; ++j)
        {
            outRow[j] = 0.0F;
        }
        return;
    }
    const float r = (distVal < rmin) ? rmin : distVal;
    const float span = rc - rmin;
    const float u = (rc > 0.0F) ? (1.0F - r / rc) : 0.0F;
    const float u2 = u * u;
    const float u4 = u2 * u2;
    const float env = (pOrder == 5U) ? (u4 * u) : u4;
    const float delta = r - rmin;
    if (delta <= 0.0F)
    {
        const float coeff = (span > 0.0F) ? ((c0 * kPiF / span) * env) : 0.0F;
        for (uint32_t j = 0U; j < nb; ++j)
        {
            outRow[j] = coeff * static_cast<float>(static_cast<int32_t>(j + 1U));
        }
        return;
    }
    const float x = (span > 0.0F) ? (delta / span) : 0.0F;
    const float scale = (delta > 0.0F) ? ((c0 / delta) * env) : 0.0F;
    for (uint32_t j = 0U; j < nb; ++j)
    {
        const float nf = static_cast<float>(static_cast<int32_t>(j + 1U));
        outRow[j] = scale * SinPiExact(nf * x);
    }
}

__aicore__ inline void LoadDistancesToF32(GM_ADDR d, uint32_t pos, uint32_t cnt, uint32_t isHalf, __ubuf__ float* dUb,
                                          __ubuf__ half* dHalfUb)
{
    if (isHalf == 0U)
    {
        LoadF32(dUb, reinterpret_cast<__gm__ float*>(d) + pos, cnt);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        return;
    }
    LoadF16(dHalfUb, reinterpret_cast<__gm__ half*>(d) + pos, cnt);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    const uint8_t rep = static_cast<uint8_t>((cnt + 63U) >> 6);
    vconv_f162f32(dUb, dHalfUb, rep, 1, 1, 8, 4);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
}

__aicore__ inline void StoreOutputsFromF32(GM_ADDR rbf, uint64_t elemOff, uint32_t outElems, uint32_t isHalf,
                                           __ubuf__ float* outUb, __ubuf__ half* outHalfUb)
{
    if (isHalf == 0U)
    {
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        StoreF32(reinterpret_cast<__gm__ float*>(rbf) + elemOff, outUb, outElems);
        return;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    const uint8_t rep = static_cast<uint8_t>((outElems + 63U) >> 6);
    vconv_f322f16o(outHalfUb, outUb, rep, 1, 1, 4, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    StoreF16(reinterpret_cast<__gm__ half*>(rbf) + elemOff, outHalfUb, outElems);
}

__aicore__ inline void RunRadialBasis(GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, const KernelTiling& plan)
{
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    if (cores == 0U)
    {
        return;
    }
    const uint32_t totalGroups = (plan.totalEdges + 31U) >> 5;
    const uint32_t g0 = (cores > 0U) ? ((totalGroups * core) / cores) : 0U;
    const uint32_t g1 = (cores > 0U) ? ((totalGroups * (core + 1U)) / cores) : 0U;
    const uint32_t e0 = MinU32(g0 << 5, plan.totalEdges);
    const uint32_t e1 = MinU32(g1 << 5, plan.totalEdges);

    __ubuf__ float* dUb = reinterpret_cast<__ubuf__ float*>(0U);
    __ubuf__ half* dHalfUb = reinterpret_cast<__ubuf__ half*>(2048U);
    __ubuf__ int32_t* idxUb = reinterpret_cast<__ubuf__ int32_t*>(4096U);
    __ubuf__ float* outUb = reinterpret_cast<__ubuf__ float*>(8192U);
    __ubuf__ half* outHalfUb = reinterpret_cast<__ubuf__ half*>(28672U);

    const float rc = BitsToFloat(plan.rcBits);
    const float rmin = BitsToFloat(plan.rminBits);
    const float c0 = BitsToFloat(plan.c0Bits);
    for (uint32_t pos = e0; pos < e1; pos += kChunkEdges)
    {
        const uint32_t cnt = MinU32(kChunkEdges, e1 - pos);
        LoadI32(idxUb, reinterpret_cast<__gm__ int32_t*>(idx) + pos, cnt);
        LoadDistancesToF32(d, pos, cnt, plan.isHalf, dUb, dHalfUb);
        for (uint32_t i = 0U; i < cnt; ++i)
        {
            EvalEdge(outUb + i * plan.nb, dUb[i], idxUb[i], rc, rmin, c0, plan.nb, plan.pOrder);
        }
        StoreOutputsFromF32(rbf, static_cast<uint64_t>(pos) * plan.nb, cnt * plan.nb, plan.isHalf, outUb, outHalfUb);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    }
}

#endif  // __DAV_C220_VEC__

__aicore__ inline void ExecuteRadialBasisBatch(GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, const KernelTiling& plan)
{
#ifdef __DAV_C220_VEC__
    RunRadialBasis(d, idx, rbf, plan);
#else
    (void)d;
    (void)idx;
    (void)rbf;
    (void)plan;
#endif
}

}  // namespace rbb_impl

#ifndef RADIAL_BASIS_BATCH_OPP

extern "C" __global__ __aicore__ void radial_basis_batch_kernel(GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const rbb_impl::KernelTiling plan =
        rbb_impl::LoadKernelTiling(reinterpret_cast<const __gm__ rbb_impl::KernelTiling*>(tiling));
    rbb_impl::ExecuteRadialBasisBatch(d, idx, rbf, plan);
}

extern "C" void radial_basis_batch_kernel_do(uint32_t blockDim, void* stream, const uint8_t* d, const uint8_t* idx,
                                             uint8_t* rbf, const uint8_t* tiling)
{
    radial_basis_batch_kernel<<<blockDim, nullptr, stream>>>(const_cast<uint8_t*>(d), const_cast<uint8_t*>(idx), rbf,
                                                             const_cast<uint8_t*>(tiling));
}

#endif  // RADIAL_BASIS_BATCH_OPP
