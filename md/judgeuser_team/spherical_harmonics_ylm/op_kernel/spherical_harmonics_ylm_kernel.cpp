/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef YLM_OPP_BUILD
#include "acl/acl.h"
#pragma STDC FP_CONTRACT OFF
#include <cstdint>
#include "kernel_operator.h"
#include "../op_host/ylm_common_types.h"
#include "regime_tiny.h"
#include "regime_vec.h"

#if defined(__DAV_C220_CUBE__)
#define YLM_TINY_AIC_ATTR  __attribute__((aligned(512)))
#define YLM_TINY_MIX_2K    __attribute__((aligned(128)))
#else
#define YLM_TINY_AIC_ATTR  __attribute__((aligned(128)))
#define YLM_TINY_MIX_2K    __attribute__((aligned(2048)))
#endif
#define YLM_VEC_L3_ATTR    __attribute__((aligned(256)))
#define YLM_VEC_L4_ATTR    __attribute__((aligned(512)))
#define YLM_COLD_ATTR

__global__ __schedmode__(1) __mix__(1, 1) YLM_TINY_AIC_ATTR void ylm_l0_m1_kernel(GM_ADDR ylm)
{
#if defined(__DAV_C220_CUBE__)
    constexpr NsSphericalHarmonicsYlm::DynamicYlmCoeffs cf = NsSphericalHarmonicsYlm::DynCoeffsHolder<0U>::val;
    constexpr uint32_t kY00Bits = __builtin_bit_cast(uint32_t, cf.sp[0][0][0]);
    __cbuf__ uint32_t* cBias = reinterpret_cast<__cbuf__ uint32_t*>(0U);
    __ca__ uint32_t* l0aU = reinterpret_cast<__ca__ uint32_t*>(0U);
    __cb__ uint32_t* l0bU = reinterpret_cast<__cb__ uint32_t*>(0U);
    __cc__ int32_t* l0c = reinterpret_cast<__cc__ int32_t*>(0U);
    create_cbuf_matrix(cBias, (2LL << 16) | 1LL, kY00Bits);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    create_ca_matrix(l0aU, (1LL << 16) | 1LL, 0U);
    create_cb_matrix(l0bU, (1LL << 16) | 1LL, 0U);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    copy_cbuf_to_bt(0ULL, cBias, 0U, 1U, 1U, 0U, 0U);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(l0c, reinterpret_cast<__ca__ int8_t*>(l0aU), reinterpret_cast<__cb__ int8_t*>(l0bU),
        1, 1, 16, 3, 0, 1, 0);
    copy_matrix_cc_to_gm(reinterpret_cast<__gm__ int32_t*>(ylm), l0c, 0, 1, 1, 1, 16, 3, NoQuant, 0, false, true);
#else
    (void)ylm;
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) YLM_TINY_MIX_2K void ylm_tiny16_l2_kernel(
    GM_ADDR direction, GM_ADDR ylm, uint32_t totalDirs)
{
#if defined(__DAV_C220_CUBE__)
    (void)ylm;
    copy_gm_to_cbuf(reinterpret_cast<__cbuf__ uint32_t*>(0U), reinterpret_cast<__gm__ uint32_t*>(direction),
                    0, 1U, static_cast<uint16_t>((totalDirs * 3U) >> 3U), 0U, 0U, PAD_NONE);
#elif defined(__DAV_C220_VEC__)
    NsSphericalHarmonicsYlm::EvalTiny16L2<true>(direction, ylm, totalDirs);
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) YLM_TINY_MIX_2K void ylm_tiny16_l1_aligned_kernel(
    GM_ADDR direction, GM_ADDR ylm, uint32_t totalDirs)
{
#if defined(__DAV_C220_CUBE__)
    (void)ylm;
    copy_gm_to_cbuf(reinterpret_cast<__cbuf__ uint32_t*>(0U), reinterpret_cast<__gm__ uint32_t*>(direction),
                    0, 1U, static_cast<uint16_t>((totalDirs * 3U) >> 3U), 0U, 0U, PAD_NONE);
#elif defined(__DAV_C220_VEC__)
    NsSphericalHarmonicsYlm::EvalTiny16L1<true>(direction, ylm, totalDirs);
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) YLM_TINY_MIX_2K void ylm_scalar_l3_1d_kernel(
    GM_ADDR direction, GM_ADDR ylm, uint32_t totalDirs)
{
#if defined(__DAV_C220_CUBE__)
    (void)ylm;
    const uint16_t cnt3 = static_cast<uint16_t>(totalDirs * 3U);
    copy_gm_to_cbuf_multi_nd2nz_b32s(reinterpret_cast<__cbuf__ uint32_t*>(0U),
                                     reinterpret_cast<__gm__ uint32_t*>(direction),
                                     0, 1U, 1U, cnt3, 0U, cnt3, 1U, 1U, 0U);
#elif defined(__DAV_C220_VEC__)
    NsSphericalHarmonicsYlm::EvalScalarL3Tiny2(direction, ylm, totalDirs);
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) YLM_TINY_MIX_2K void ylm_fast_l1_kernel(
    GM_ADDR direction, GM_ADDR ylm, uint64_t packedMeta)
{
#if defined(__DAV_C220_VEC__)
    const uint32_t totalDirs = static_cast<uint32_t>(packedMeta);
    const uint32_t chunk = static_cast<uint32_t>(packedMeta >> 32U);
    const uint32_t dirBegin = static_cast<uint32_t>(get_block_idx()) * chunk;
    if (dirBegin >= totalDirs) {
        return;
    }
    const uint32_t rem = totalDirs - dirBegin;
    NsSphericalHarmonicsYlm::EvalFastL1(
        direction + static_cast<uint64_t>(dirBegin) * 12ULL,
        ylm + static_cast<uint64_t>(dirBegin) * 16ULL, (rem < chunk) ? rem : chunk);
#else
    (void)direction;
    (void)ylm;
    (void)packedMeta;
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) YLM_TINY_MIX_2K void ylm_tiny16_l3_kernel(
    GM_ADDR direction, GM_ADDR ylm, uint32_t totalDirs)
{
#if defined(__DAV_C220_CUBE__)
    (void)ylm;
    const uint16_t blks = static_cast<uint16_t>((totalDirs * 3U) >> 3U);
    if (blks > 0U && blks <= 4U) {
        copy_gm_to_cbuf(reinterpret_cast<__cbuf__ uint32_t*>(0U), reinterpret_cast<__gm__ uint32_t*>(direction),
                        0, 1U, blks, 0U, 0U, PAD_NONE);
    }
#elif defined(__DAV_C220_VEC__)
    NsSphericalHarmonicsYlm::EvalTiny16L3(direction, ylm, totalDirs);
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) YLM_TINY_MIX_2K void ylm_fast_l3_kernel(
    GM_ADDR direction, GM_ADDR ylm, uint64_t packedMeta)
{
#if defined(__DAV_C220_VEC__)
    NsSphericalHarmonicsYlm::EvalFastL3(direction, ylm, packedMeta);
#else
    (void)direction;
    (void)ylm;
    (void)packedMeta;
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) YLM_TINY_MIX_2K void ylm_small_l4_1c_kernel(
    GM_ADDR direction, GM_ADDR ylm, uint32_t totalDirs)
{
#if defined(__DAV_C220_VEC__)
    NsSphericalHarmonicsYlm::EvalSmallL4Fast(direction, ylm, totalDirs);
#else
    (void)direction;
    (void)ylm;
    (void)totalDirs;
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) YLM_TINY_AIC_ATTR void ylm_m1_l1_kernel(GM_ADDR direction, GM_ADDR ylm)
{
#if defined(__DAV_C220_CUBE__)
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(direction), 0);
    AscendC::SetHF32Mode(false);
    constexpr NsSphericalHarmonicsYlm::DynamicYlmCoeffs cf = NsSphericalHarmonicsYlm::DynCoeffsHolder<1U>::val;
    __cbuf__ uint32_t* const cB = reinterpret_cast<__cbuf__ uint32_t*>(0U);
    create_cbuf_matrix(cB, (1LL << 16) | 1LL, __builtin_bit_cast(uint32_t, cf.sp[0][0][0]));
    create_ca_matrix(reinterpret_cast<__ca__ uint32_t*>(0U), (1LL << 16) | 1LL, 0x3e000000U);
    set_nd_para(1ULL);
    const __gm__ float* const inG = reinterpret_cast<const __gm__ float*>(direction);
    const float dx = inG[0], dy = inG[1], dz = inG[2];
    const float invR = NsSphericalHarmonicsYlm::ScalarRsqrtExact(dx * dx + dy * dy + dz * dz + 1.0e-30f);
    create_cbuf_matrix(cB + 8U, (1LL << 16) | 1LL, __builtin_bit_cast(uint32_t, (cf.s1 * dy) * invR));
    create_cbuf_matrix(cB + 16U, (1LL << 16) | 1LL, __builtin_bit_cast(uint32_t, (cf.s1 * dz) * invR));
    create_cbuf_matrix(cB + 24U, (1LL << 16) | 1LL, __builtin_bit_cast(uint32_t, (cf.s1 * dx) * invR));
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    load_cbuf_to_cb(reinterpret_cast<__cb__ float*>(0U), reinterpret_cast<__cbuf__ float*>(0U),
                    0, 1, 1, 0, 0, 0, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(reinterpret_cast<__cc__ float*>(0U), reinterpret_cast<__ca__ float*>(0U),
        reinterpret_cast<__cb__ float*>(0U), 1, 8, 16, 3, 0, 0, 1);
    copy_matrix_cc_to_gm(reinterpret_cast<__gm__ float*>(ylm), reinterpret_cast<__cc__ float*>(0U),
                         0, 4, 1, 4, 16, 3, QuantMode_t::NoQuant, 0, false, true);
#else
    (void)direction;
    (void)ylm;
#endif
}

__global__ __vector__ YLM_COLD_ATTR void ylm_l0_vec_kernel(
    GM_ADDR ylm, uint32_t totalDirs, uint32_t baseB8, uint32_t remB8)
{
    uint32_t dirBegin = 0U, dirEnd = 0U;
    if (!NsSphericalHarmonicsYlm::SplitDirsFast(totalDirs, baseB8, remB8, dirBegin, dirEnd)) {
        return;
    }
    constexpr NsSphericalHarmonicsYlm::DynamicYlmCoeffs cf = NsSphericalHarmonicsYlm::DynCoeffsHolder<0U>::val;
    constexpr uint32_t kTile = 4096U;
    NsSphericalHarmonicsYlm::DupR(0U, cf.sp[0][0][0], static_cast<uint8_t>(kTile >> 6U));
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    for (uint32_t pos = dirBegin; pos < dirEnd; pos += kTile) {
        const uint32_t cur = ((dirEnd - pos) < kTile) ? (dirEnd - pos) : kTile;
        NsSphericalHarmonicsYlm::RawStoreF32(ylm, static_cast<uint64_t>(pos), 0U, cur);
    }
}

__global__ __vector__ YLM_VEC_L3_ATTR void ylm_vec_l3_kernel(
    GM_ADDR direction, GM_ADDR ylm, uint32_t totalDirs, uint32_t baseB8, uint32_t remB8)
{
    NsSphericalHarmonicsYlm::EvalVecL3(direction, ylm, totalDirs, baseB8, remB8);
}

__global__ __vector__ YLM_VEC_L4_ATTR void ylm_vec_l4_kernel(
    GM_ADDR direction, GM_ADDR ylm, uint32_t totalDirs, uint32_t baseB8, uint32_t remB8)
{
    NsSphericalHarmonicsYlm::EvalVecL4(direction, ylm, totalDirs, baseB8, remB8);
}

__global__ __vector__ YLM_COLD_ATTR void ylm_vec_l12_kernel(
    GM_ADDR direction, GM_ADDR ylm, uint32_t totalDirs, uint32_t baseB8, uint32_t remB8, uint32_t isL2)
{
    NsSphericalHarmonicsYlm::EvalVecL12Compact(direction, ylm, totalDirs, baseB8, remB8, isL2);
}

static inline uint32_t ClampAc(uint32_t totalB8, uint32_t cap)
{
    const uint32_t ac = (totalB8 < cap) ? totalB8 : cap;
    return (ac > 0U) ? ac : 1U;
}

static inline void LaunchYlmL1(
    GM_ADDR direction, GM_ADDR ylm, aclrtStream stream, uint32_t totalDirs, uint32_t totalB8, uint32_t warmCapC)
{
    if (totalDirs == 1U && ((reinterpret_cast<uintptr_t>(ylm) & 31ULL) == 0ULL)) {
        ylm_m1_l1_kernel<<<1U, nullptr, stream>>>(direction, ylm);
    } else if (totalDirs <= 16U && (totalDirs & 7U) == 0U) {
        ylm_tiny16_l1_aligned_kernel<<<1U, nullptr, stream>>>(direction, ylm, totalDirs);
    } else if (totalDirs <= 512U) {
        const uint32_t ac = (totalDirs > 128U && warmCapC >= 2U) ? 2U : 1U;
        const uint32_t chunk = (ac > 1U) ? (((totalDirs + 31U) >> 5U) << 4U) : totalDirs;
        ylm_fast_l1_kernel<<<ac, nullptr, stream>>>(
            direction, ylm, static_cast<uint64_t>(totalDirs) | (static_cast<uint64_t>(chunk) << 32U));
    } else {
        const uint32_t ac = ClampAc(totalB8, warmCapC);
        ylm_vec_l12_kernel<<<ac, nullptr, stream>>>(direction, ylm, totalDirs, totalB8 / ac, totalB8 % ac, 0U);
    }
}

static inline void LaunchYlmL3(
    GM_ADDR direction, GM_ADDR ylm, aclrtStream stream, uint32_t totalDirs, uint32_t totalB8, uint32_t warmCapC)
{
    if (totalDirs <= 2U) {
        ylm_scalar_l3_1d_kernel<<<1U, nullptr, stream>>>(direction, ylm, totalDirs);
    } else if (totalDirs <= 16U) {
        ylm_tiny16_l3_kernel<<<1U, nullptr, stream>>>(direction, ylm, totalDirs);
    } else if (totalDirs <= 64U) {
        ylm_vec_l3_kernel<<<1U, nullptr, stream>>>(direction, ylm, totalDirs, totalB8, 0U);
    } else if (totalDirs <= 320U) {
        const uint32_t ac = ClampAc((totalDirs + 95U) / 96U, warmCapC);
        const uint32_t chunk = (ac == 1U) ? totalDirs : (((totalDirs + ac - 1U) / ac + 15U) & ~15U);
        ylm_fast_l3_kernel<<<ac, nullptr, stream>>>(
            direction, ylm, static_cast<uint64_t>(totalDirs) | (static_cast<uint64_t>(chunk) << 32U));
    } else {
        const uint32_t ac = ClampAc(totalB8, warmCapC);
        ylm_vec_l3_kernel<<<ac, nullptr, stream>>>(direction, ylm, totalDirs, totalB8 / ac, totalB8 % ac);
    }
}

static inline void LaunchYlmL4(
    GM_ADDR direction, GM_ADDR ylm, aclrtStream stream,
    uint32_t totalDirs, uint32_t totalB8, uint64_t workBytes, uint32_t maxC, uint32_t warmCapC)
{
    if (totalDirs <= 64U) {
        ylm_small_l4_1c_kernel<<<1U, nullptr, stream>>>(direction, ylm, totalDirs);
        return;
    }
    const uint32_t cap4 = (workBytes < (48ULL << 20U) && maxC > 20U) ? 20U : warmCapC;
    uint32_t ac = ClampAc(totalB8, cap4);
    if (totalDirs <= 512U && ac > 8U) {
        ac = 8U;
    } else if (totalDirs <= 1024U && ac > 16U) {
        ac = 16U;
    }
    ylm_vec_l4_kernel<<<ac, nullptr, stream>>>(direction, ylm, totalDirs, totalB8 / ac, totalB8 % ac);
}

static inline void DispatchYlm(
    GM_ADDR direction, GM_ADDR ylm, aclrtStream stream,
    uint32_t lm, uint32_t totalDirs, uint32_t totalB8, uint64_t workBytes, uint32_t maxC, uint32_t warmCapC)
{
    if (lm == 0U && totalDirs == 1U) {
        ylm_l0_m1_kernel<<<1U, nullptr, stream>>>(ylm);
    } else if (lm == 0U) {
        const uint32_t ac = (totalDirs <= 64U) ? 1U : ClampAc(totalB8, warmCapC);
        ylm_l0_vec_kernel<<<ac, nullptr, stream>>>(ylm, totalDirs, totalB8 / ac, totalB8 % ac);
    } else if (lm == 1U) {
        LaunchYlmL1(direction, ylm, stream, totalDirs, totalB8, warmCapC);
    } else if (lm == 2U && totalDirs <= 16U && (totalDirs & 7U) == 0U) {
        ylm_tiny16_l2_kernel<<<1U, nullptr, stream>>>(direction, ylm, totalDirs);
    } else if (lm == 2U) {
        const uint32_t ac = (totalDirs <= 256U) ? 1U : ClampAc(totalB8, warmCapC);
        ylm_vec_l12_kernel<<<ac, nullptr, stream>>>(direction, ylm, totalDirs, totalB8 / ac, totalB8 % ac, 1U);
    } else if (lm == 3U) {
        LaunchYlmL3(direction, ylm, stream, totalDirs, totalB8, warmCapC);
    } else {
        LaunchYlmL4(direction, ylm, stream, totalDirs, totalB8, workBytes, maxC, warmCapC);
    }
}

extern "C" void run_kernel(
    GM_ADDR direction, const TensorGroupInfo& info_direction,
    GM_ADDR ylm, const TensorGroupInfo& info_ylm,
    int64_t availableCoreNum, aclrtStream stream, int64_t lmax)
{
    (void)info_ylm;
    if (info_direction.numTensors <= 0 || info_direction.tensors == nullptr) {
        return;
    }
    const TensorInfo& dInfo = info_direction.tensors[0];
    if (dInfo.numDims < 4 || dInfo.shape == nullptr) {
        return;
    }
    const int64_t totalDirs64 = dInfo.shape[0] * dInfo.shape[1] * dInfo.shape[2];
    if (totalDirs64 <= 0 || lmax < 0 || lmax > 4) {
        return;
    }
    int64_t maxCores = (availableCoreNum > 0) ? availableCoreNum : 1;
#ifdef LOCAL_CAP_AIV
    maxCores = (maxCores > static_cast<int64_t>(LOCAL_CAP_AIV)) ? static_cast<int64_t>(LOCAL_CAP_AIV) : maxCores;
#endif
    maxCores = (maxCores > 48) ? 48 : maxCores;
    const uint32_t totalDirs = static_cast<uint32_t>(totalDirs64);
    const uint32_t lm = static_cast<uint32_t>(lmax);
    const uint32_t maxC = static_cast<uint32_t>(maxCores);
    const uint64_t outC = (static_cast<uint64_t>(lm) + 1ULL) * (static_cast<uint64_t>(lm) + 1ULL);
    const uint64_t workBytes = static_cast<uint64_t>(totalDirs) * (3ULL + outC) * 4ULL;
    const uint32_t warmCapC = (workBytes < (48ULL << 20U) && maxC > 24U) ? 24U : maxC;
    DispatchYlm(direction, ylm, stream, lm, totalDirs, (totalDirs + 7U) >> 3U, workBytes, maxC, warmCapC);
}
#else
#include "kernel_operator.h"
#include "regime_tiny.h"
#include "regime_vec.h"
#endif  // YLM_OPP_BUILD
