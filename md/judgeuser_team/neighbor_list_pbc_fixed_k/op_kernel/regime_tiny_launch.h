/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

__global__ __schedmode__(1) __mix__(1, 1) NL_TINY_AIC_ATTR void tiny_empty_1x1_f1_aic_kernel(
    GM_ADDR idxAddr, GM_ADDR distAddr, GM_ADDR numAddr, uint32_t K)
{
    NsTinyFast::RunEmpty1x1FixpipeAic<1U>(idxAddr, distAddr, numAddr, K);
}

__global__ __schedmode__(1) __mix__(1, 1) NL_TINY_AIC_ATTR void tiny_empty_1x1_f8_aic_kernel(
    GM_ADDR idxAddr, GM_ADDR distAddr, GM_ADDR numAddr, uint32_t K)
{
    NsTinyFast::RunEmpty1x1FixpipeAic<8U>(idxAddr, distAddr, numAddr, K);
}

__global__ __schedmode__(1) __mix__(1, 1) NL_TINY_ANCHOR_ATTR void tiny_micro8_k1_mix_kernel(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num, uint32_t packedNK, float r_cut)
{
#if defined(__DAV_C220_VEC__)
    NsTinyFast::RunMicroCoreFast<true, true, false, false, false, false, 0>(pos, box, idx, dist, num, packedNK, r_cut);
#else
    (void)pos; (void)box; (void)idx; (void)dist; (void)num; (void)packedNK; (void)r_cut;
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) NL_TINY_MIX_ACTIVE_ATTR void tiny_micro8_b1_mix_kernel(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num, uint32_t packedNK, float r_cut)
{
#if defined(__DAV_C220_CUBE__)
    NsTinyFast::PrewarmBatchL2<true>(pos, box, packedNK);
#elif defined(__DAV_C220_VEC__)
    NsTinyFast::RunMicroCoreFast<true, false, false, false, true, false, 0, true>(pos, box, idx, dist, num, packedNK, r_cut);
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) NL_TINY_MIX_ACTIVE_ATTR void tiny_micro16_mix_kernel(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num, uint32_t packedNK, float r_cut)
{
#if defined(__DAV_C220_CUBE__)
    NsTinyFast::PrewarmBatchL2<false>(pos, box, packedNK);
#elif defined(__DAV_C220_VEC__)
    NsTinyFast::RunMicroCoreFast<false, false, false, false, false, false, 2, true>(pos, box, idx, dist, num, packedNK, r_cut);
#endif
}

__global__ __schedmode__(1) __mix__(1, 2) NL_TINY_MIX_ACTIVE_ATTR void tiny_micro8_b1_dual_kernel(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num, uint32_t packedNK, float r_cut)
{
#if defined(__DAV_C220_CUBE__)
    (void)pos; (void)box; (void)idx; (void)dist; (void)num; (void)packedNK; (void)r_cut;
#elif defined(__DAV_C220_VEC__)
    NsTinyFast::RunMicroCoreFast<true, false, false, false, true, true, 2>(pos, box, idx, dist, num, packedNK, r_cut);
#endif
}

__global__ __schedmode__(1) __mix__(1, 2) NL_TINY_MIX_ACTIVE_ATTR void tiny_micro16_b1_dual_kernel(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num, uint32_t packedNK, float r_cut)
{
#if defined(__DAV_C220_CUBE__)
    NsTinyFast::PrewarmBatchL2<true>(pos, box, packedNK);
#elif defined(__DAV_C220_VEC__)
    NsTinyFast::RunMicroCoreFast<false, false, false, false, true, true, 2, true>(pos, box, idx, dist, num, packedNK, r_cut);
#endif
}

// Declared LAST after all five <2K hot kernels so b2_mix never shifts m16/b1d/m16d across 2K.
__global__ __schedmode__(1) __mix__(1, 1) NL_TINY_ATTR void tiny_micro8_b2_mix_kernel(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num, uint32_t packedNK, float r_cut)
{
#if defined(__DAV_C220_CUBE__)
    NsTinyFast::PrewarmBatchL2<false>(pos, box, packedNK);
#elif defined(__DAV_C220_VEC__)
    NsTinyFast::RunMicroCoreFast<true, false, true, true, false, false, 3>(pos, box, idx, dist, num, packedNK, r_cut);
#endif
}

__global__ __vector__ NL_TINY_COLD_ATTR void neighbor_list_micro_cold_kernel(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num,
    uint32_t B, uint64_t packedNKBlk, float r_cut)
{
    NsNeighborListPbc::NsMicro::RunMicroCold<false>(pos, box, idx, dist, num, B, packedNKBlk, r_cut);
}

__global__ __vector__ NL_TINY_COLD_ATTR void neighbor_list_tiny_empty_general_kernel(
    GM_ADDR idx, GM_ADDR dist, GM_ADDR num, uint32_t B, uint64_t packedNKBlk)
{
    NsNeighborListPbc::NsSmall::RunTinyEmptyFallbackCold(idx, dist, num, B, packedNKBlk);
}

namespace NsNeighborListPbc {

inline uint32_t ResolveMicroBlockNum(int64_t B64, int64_t maxAiv)
{
    int64_t blockNum = (B64 < maxAiv) ? B64 : maxAiv;
    if (blockNum < 1LL) blockNum = 1LL;
    return static_cast<uint32_t>(blockNum);
}

inline void LaunchTinyEmptyKernel(
    GM_ADDR idx, GM_ADDR dist, GM_ADDR num, int64_t B64, int64_t N64, int64_t K64, int64_t maxAiv, aclrtStream stream)
{
    const uintptr_t ptrOr = reinterpret_cast<uintptr_t>(idx) | reinterpret_cast<uintptr_t>(dist) | reinterpret_cast<uintptr_t>(num);
    if (B64 == 1LL && N64 == 1LL && K64 <= 128LL && (K64 & 7LL) == 0LL && ((ptrOr & 31U) == 0U)) {
        const uint32_t kU32 = static_cast<uint32_t>(K64);
        if (K64 <= 16LL) tiny_empty_1x1_f1_aic_kernel<<<1U, nullptr, stream>>>(idx, dist, num, kU32);
        else tiny_empty_1x1_f8_aic_kernel<<<1U, nullptr, stream>>>(idx, dist, num, kU32);
        return;
    }
    const uint32_t blockNum = ResolveMicroBlockNum(B64, maxAiv);
    const uint32_t packedNK = (static_cast<uint32_t>(N64) << 16U) | (static_cast<uint32_t>(K64) & 0xFFFFU);
    const uint64_t packedNKBlk = static_cast<uint64_t>(packedNK) | (static_cast<uint64_t>(blockNum) << 32U);
    neighbor_list_tiny_empty_general_kernel<<<blockNum, nullptr, stream>>>(idx, dist, num, static_cast<uint32_t>(B64), packedNKBlk);
}

inline void LaunchMicro8(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num,
    int64_t B64, uint32_t packedNK, int64_t K64, float r_cut, int64_t maxAiv, aclrtStream stream)
{
    if (B64 > 4LL || B64 > maxAiv || (K64 != 1LL && ((K64 & 7LL) != 0LL))) {
        const uint32_t blockNum = ResolveMicroBlockNum(B64, maxAiv);
        neighbor_list_micro_cold_kernel<<<blockNum, nullptr, stream>>>(
            pos, box, idx, dist, num, static_cast<uint32_t>(B64),
            static_cast<uint64_t>(packedNK) | (static_cast<uint64_t>(blockNum) << 32U), r_cut);
    } else if (K64 == 1LL) {
        tiny_micro8_k1_mix_kernel<<<static_cast<uint32_t>(B64), nullptr, stream>>>(pos, box, idx, dist, num, packedNK, r_cut);
    } else if (B64 >= 2LL) {
        tiny_micro8_b2_mix_kernel<<<static_cast<uint32_t>(B64), nullptr, stream>>>(pos, box, idx, dist, num, packedNK, r_cut);
    } else if (K64 > 8LL && maxAiv >= 2LL) {
        tiny_micro8_b1_dual_kernel<<<1U, nullptr, stream>>>(pos, box, idx, dist, num, packedNK, r_cut);
    } else if (K64 > 8LL) {
        neighbor_list_micro_cold_kernel<<<1U, nullptr, stream>>>(pos, box, idx, dist, num, 1U, static_cast<uint64_t>(packedNK) | (1ULL << 32U), r_cut);
    } else {
        tiny_micro8_b1_mix_kernel<<<1U, nullptr, stream>>>(pos, box, idx, dist, num, packedNK, r_cut);
    }
}

inline void LaunchMicroKernel(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num,
    int64_t B64, int64_t N64, int64_t K64, float r_cut, int64_t maxAiv, aclrtStream stream)
{
    const uint32_t packedNK = (static_cast<uint32_t>(N64) << 16U) | (static_cast<uint32_t>(K64) & 0xFFFFU);
    if (N64 <= 8LL) {
        LaunchMicro8(pos, box, idx, dist, num, B64, packedNK, K64, r_cut, maxAiv, stream);
        return;
    }
    if (B64 > 4LL || B64 > maxAiv || K64 != 8LL) {
        const uint32_t blockNum = ResolveMicroBlockNum(B64, maxAiv);
        neighbor_list_micro_cold_kernel<<<blockNum, nullptr, stream>>>(
            pos, box, idx, dist, num, static_cast<uint32_t>(B64),
            static_cast<uint64_t>(packedNK) | (static_cast<uint64_t>(blockNum) << 32U), r_cut);
    } else if (B64 == 1LL && maxAiv >= 2LL) {
        tiny_micro16_b1_dual_kernel<<<1U, nullptr, stream>>>(pos, box, idx, dist, num, packedNK, r_cut);
    } else {
        tiny_micro16_mix_kernel<<<static_cast<uint32_t>(B64), nullptr, stream>>>(pos, box, idx, dist, num, packedNK, r_cut);
    }
}

} // namespace NsNeighborListPbc
