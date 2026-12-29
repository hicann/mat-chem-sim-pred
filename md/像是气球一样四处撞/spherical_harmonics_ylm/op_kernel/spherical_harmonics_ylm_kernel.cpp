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

namespace ylm_impl
{

using namespace AscendC;

constexpr uint32_t kMaxL = 4U;
constexpr uint32_t kChunkDirs = 256U;
constexpr float kFourPi = 12.56637061435917295385F;
constexpr float kSqrt2 = 1.41421356237309504880F;

struct KernelTiling
{
    uint32_t totalDirs, lmax, outDim, blockDim;
};

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

__aicore__ inline KernelTiling LoadKernelTiling(const __gm__ KernelTiling* raw)
{
    KernelTiling plan{};
    plan.totalDirs = raw->totalDirs;
    plan.lmax = raw->lmax;
    plan.outDim = raw->outDim;
    plan.blockDim = raw->blockDim;
    return plan;
}

#ifdef __DAV_C220_VEC__

__aicore__ inline void LoadF32(__ubuf__ float* dst, __gm__ float* src, uint32_t cnt)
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

__aicore__ inline void ComputeNormTable(uint32_t lmax, __ubuf__ float* sqUb, float norm[kMaxL + 1U][kMaxL + 1U])
{
    for (uint32_t l = 0U; l <= lmax; ++l)
    {
        const float pre = static_cast<float>(static_cast<int32_t>(2U * l + 1U)) / kFourPi;
        for (uint32_t m = 0U; m <= l; ++m)
        {
            float invFactRatio = 1.0F;
            for (uint32_t k = l - m + 1U; k <= l + m; ++k)
            {
                invFactRatio *= static_cast<float>(static_cast<int32_t>(k));
            }
            const float ratio = (invFactRatio > 0.0F) ? (pre / invFactRatio) : 0.0F;
            const float nlm = HardwareSqrt(ratio, sqUb);
            norm[l][m] = (m == 0U) ? nlm : (kSqrt2 * nlm);
        }
    }
}

__aicore__ inline void EmitYlmEntry(__ubuf__ float* outRow, uint32_t l, uint32_t m, float qVal, float nlm, float cm,
                                    float sm)
{
    const uint32_t base = l * l + l;
    const float val = nlm * qVal;
    if (m == 0U)
    {
        outRow[base] = val;
        return;
    }
    outRow[base + m] = val * cm;
    outRow[base - m] = val * sm;
}

__aicore__ inline void EvalDirection(__ubuf__ float* outRow, float dx, float dy, float dz, uint32_t lmax,
                                     const float norm[kMaxL + 1U][kMaxL + 1U], __ubuf__ float* sqUb)
{
    const float r = HardwareSqrt(dx * dx + dy * dy + dz * dz, sqUb);
    const float invR = (r > 0.0F) ? (1.0F / r) : 0.0F;
    const float x = dx * invR;
    const float y = dy * invR;
    const float z = dz * invR;

    float cs[kMaxL + 1U];
    float sn[kMaxL + 1U];
    cs[0] = 1.0F;
    sn[0] = 0.0F;
    for (uint32_t m = 1U; m <= lmax; ++m)
    {
        cs[m] = x * cs[m - 1U] - y * sn[m - 1U];
        sn[m] = y * cs[m - 1U] + x * sn[m - 1U];
    }

    float qmm = 1.0F;
    for (uint32_t m = 0U; m <= lmax; ++m)
    {
        if (m > 0U)
        {
            qmm *= static_cast<float>(static_cast<int32_t>(2U * m - 1U));
        }
        float qPrev2 = qmm;
        EmitYlmEntry(outRow, m, m, qPrev2, norm[m][m], cs[m], sn[m]);
        if (m + 1U > lmax)
        {
            continue;
        }
        float qPrev1 = static_cast<float>(static_cast<int32_t>(2U * m + 1U)) * z * qPrev2;
        EmitYlmEntry(outRow, m + 1U, m, qPrev1, norm[m + 1U][m], cs[m], sn[m]);
        for (uint32_t l = m + 2U; l <= lmax; ++l)
        {
            const float c1 = static_cast<float>(static_cast<int32_t>(2U * l - 1U));
            const float c2 = static_cast<float>(static_cast<int32_t>(l + m - 1U));
            const float den = static_cast<float>(static_cast<int32_t>(l - m));
            const float qCur = (den > 0.0F) ? ((c1 * z * qPrev1 - c2 * qPrev2) / den) : 0.0F;
            EmitYlmEntry(outRow, l, m, qCur, norm[l][m], cs[m], sn[m]);
            qPrev2 = qPrev1;
            qPrev1 = qCur;
        }
    }
}

__aicore__ inline void RunSphericalHarmonics(GM_ADDR direction, GM_ADDR ylm, const KernelTiling& plan)
{
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    if (cores == 0U)
    {
        return;
    }
    const uint32_t totalGroups = (plan.totalDirs + 7U) >> 3;
    const uint32_t g0 = (cores > 0U) ? ((totalGroups * core) / cores) : 0U;
    const uint32_t g1 = (cores > 0U) ? ((totalGroups * (core + 1U)) / cores) : 0U;
    const uint32_t d0 = MinU32(g0 << 3, plan.totalDirs);
    const uint32_t d1 = MinU32(g1 << 3, plan.totalDirs);

    __ubuf__ float* dirUb = reinterpret_cast<__ubuf__ float*>(0U);
    __ubuf__ float* outUb = reinterpret_cast<__ubuf__ float*>(4096U);
    __ubuf__ float* sqUb = reinterpret_cast<__ubuf__ float*>(32768U);

    float norm[kMaxL + 1U][kMaxL + 1U];
    ComputeNormTable(plan.lmax, sqUb, norm);
    for (uint32_t pos = d0; pos < d1; pos += kChunkDirs)
    {
        const uint32_t cnt = MinU32(kChunkDirs, d1 - pos);
        LoadF32(dirUb, reinterpret_cast<__gm__ float*>(direction) + static_cast<uint64_t>(pos) * 3U, cnt * 3U);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (uint32_t i = 0U; i < cnt; ++i)
        {
            EvalDirection(outUb + i * plan.outDim, dirUb[i * 3U], dirUb[i * 3U + 1U], dirUb[i * 3U + 2U], plan.lmax,
                          norm, sqUb);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        StoreF32(reinterpret_cast<__gm__ float*>(ylm) + static_cast<uint64_t>(pos) * plan.outDim, outUb,
                 cnt * plan.outDim);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    }
}

#endif  // __DAV_C220_VEC__

__aicore__ inline void ExecuteSphericalHarmonicsYlm(GM_ADDR direction, GM_ADDR ylm, const KernelTiling& plan)
{
#ifdef __DAV_C220_VEC__
    RunSphericalHarmonics(direction, ylm, plan);
#else
    (void)direction;
    (void)ylm;
    (void)plan;
#endif
}

}  // namespace ylm_impl

#ifndef SPHERICAL_HARMONICS_YLM_OPP

extern "C" __global__ __aicore__ void spherical_harmonics_ylm_kernel(GM_ADDR direction, GM_ADDR ylm, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const ylm_impl::KernelTiling plan =
        ylm_impl::LoadKernelTiling(reinterpret_cast<const __gm__ ylm_impl::KernelTiling*>(tiling));
    ylm_impl::ExecuteSphericalHarmonicsYlm(direction, ylm, plan);
}

extern "C" void spherical_harmonics_ylm_kernel_do(uint32_t blockDim, void* stream, const uint8_t* direction,
                                                  uint8_t* ylm, const uint8_t* tiling)
{
    spherical_harmonics_ylm_kernel<<<blockDim, nullptr, stream>>>(const_cast<uint8_t*>(direction), ylm,
                                                                  const_cast<uint8_t*>(tiling));
}

#endif  // SPHERICAL_HARMONICS_YLM_OPP
