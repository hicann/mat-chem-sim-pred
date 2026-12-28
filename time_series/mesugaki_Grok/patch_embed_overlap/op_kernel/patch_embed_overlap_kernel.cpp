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
#include "patch_embed_overlap_copy1d.h"
#include "patch_embed_overlap_pad.h"
#include "patch_embed_overlap_vcopy_kernels.h"
#include "patch_embed_overlap_gather_tiny.h"
#include "patch_embed_overlap_gather_multi.h"

extern "C" __global__ __aicore__ void patch_copy1d_tiny_a32_mdcci(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint32_t blks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    patch_v3::PeoRunCopy1dTinyA32Mdcci(x, z, mask, blks);
#endif
}

extern "C" __global__ __aicore__ void patch_copy1d_tiny_a32(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint32_t blks, uint32_t total_mask) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    patch_v3::PeoRunCopy1dTinyA32(x, z, mask, blks, total_mask);
#endif
}

extern "C" __global__ __aicore__ void patch_copy1d_tiny_gen(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t cfg) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    patch_v3::PeoRunCopy1dTinyGen(x, z, mask, cfg);
#endif
}

extern "C" __global__ __aicore__ void patch_copy1d_fast_a32_m64(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t cfg) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    patch_v3::PeoRunCopy1dFastA32Impl<true, 32u, false>(x, z, mask, cfg);
#endif
}

extern "C" __global__ __aicore__ void patch_copy1d_fast_a32(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t cfg) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    patch_v3::PeoRunCopy1dFastA32Impl<false, 40u, true>(x, z, mask, cfg);
#endif
}

extern "C" __global__ __aicore__ void patch_copy1d_med(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask,
    uint64_t total_z_bytes, uint64_t total_mask,
    uint32_t z_base, uint32_t z_rem, uint32_t m_base, uint32_t m_rem) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    patch_v3::PeoRunCopy1dMed(x, z, mask, total_z_bytes, total_mask, z_base, z_rem, m_base, m_rem);
#endif
}

extern "C" __global__ __aicore__ void patch_copy1d_large(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask,
    uint64_t total_z_bytes, uint64_t total_mask,
    uint32_t z_base, uint32_t z_rem, uint32_t m_base, uint32_t m_rem) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    patch_v3::PeoRunCopy1dLarge(x, z, mask, total_z_bytes, total_mask, z_base, z_rem, m_base, m_rem);
#endif
}

extern "C" __global__ __aicore__ void patch_pad_tiny_small(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint32_t L, uint32_t D, uint32_t is_last) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    patch_v3::PeoRunPadTinySmall(x, z, mask, L, D, is_last);
#endif
}

extern "C" __global__ __aicore__ void patch_pad_tiny_wide(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t cfg) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    patch_v3::PeoRunPadTinyWide(x, z, mask, cfg);
#endif
}

extern "C" __global__ __aicore__ void patch_pad_general(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask,
    uint32_t R, uint32_t L, uint32_t D, uint32_t is_last, uint32_t K,
    uint32_t r_base, uint32_t r_rem, uint32_t m_base, uint32_t m_rem, float invD) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    patch_v3::PeoRunPadGeneral(x, z, mask, R, L, D, is_last, K, r_base, r_rem, m_base, m_rem, invD);
#endif
}

extern "C" __global__ __aicore__ void patch_aligned_vcopy_oneshot_db48(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t cfg0, uint64_t cfg1) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    patch_v3::PeoRunAlignedVcopyOneshotDb48(x, z, mask, cfg0, cfg1);
#endif
}

extern "C" __global__ __aicore__ void patch_aligned_vcopy_stream_db2(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t cfg0, uint64_t cfg1) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    patch_v3::PeoRunAlignedVcopyStreamDb2(x, z, mask, cfg0, cfg1);
#endif
}

extern "C" __global__ __aicore__ void patch_aligned_vcopy_multirow(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask,
    uint32_t R, uint32_t L, uint32_t P, uint32_t D, uint32_t S, uint32_t K,
    uint32_t r_base, uint32_t r_rem, uint32_t m_base, uint32_t m_rem) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    patch_v3::PeoRunAlignedVcopyMultirow(x, z, mask, R, L, P, D, S, K, r_base, r_rem, m_base, m_rem);
#endif
}

extern "C" __global__ __aicore__ void patch_aligned_vcopy_subrow(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask,
    uint32_t R, uint32_t L, uint32_t P, uint32_t D, uint32_t S,
    uint32_t tileP, uint32_t chunks,
    uint32_t t_base, uint32_t t_rem, uint32_t m_base, uint32_t m_rem) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    patch_v3::PeoRunAlignedVcopySubrow(
        x, z, mask, R, L, P, D, S, tileP, chunks, t_base, t_rem, m_base, m_rem);
#endif
}

extern "C" __global__ __aicore__ void patch_gather_tiny_micro(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask,
    uint32_t R, uint32_t L, uint32_t P, uint32_t D, uint32_t S) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    patch_v3::PeoRunGatherTinyMicro(x, z, mask, R, L, P, D, S);
#endif
}

extern "C" __global__ __aicore__ void patch_gather_tiny_d8_p64(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t cfg) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    patch_v3::PeoRunGatherTinyD8P64(x, z, mask, cfg);
#endif
}

extern "C" __global__ __aicore__ void patch_gather_tiny_d8(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t cfg) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    patch_v3::PeoRunGatherTinyD8(x, z, mask, cfg);
#endif
}

extern "C" __global__ __aicore__ void patch_gather_tiny_pd8(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t cfg) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    patch_v3::PeoRunGatherTinyPd8(x, z, mask, cfg);
#endif
}

extern "C" __global__ __aicore__ void patch_gather_d8_oneshot_p64(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t cfg0, uint64_t cfg1) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    patch_v3::PeoRunGatherD8OneshotP64(x, z, mask, cfg0, cfg1);
#endif
}

extern "C" __global__ __aicore__ void patch_gather_d8_grouped_p64(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t cfg0, uint64_t cfg1) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    patch_v3::PeoRunGatherD8GroupedP64(x, z, mask, cfg0, cfg1);
#endif
}

extern "C" __global__ __aicore__ void patch_gather_d8_multirow(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask,
    uint32_t R, uint32_t L, uint32_t P, uint32_t D, uint32_t S, uint32_t K,
    uint32_t r_base, uint32_t r_rem, uint32_t m_base, uint32_t m_rem) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    patch_v3::PeoRunGatherMultirowImpl<false>(
        x, z, mask, R, L, P, D, S, K, r_base, r_rem, m_base, m_rem, 0.0f, 0.0f);
#endif
}

extern "C" __global__ __aicore__ void patch_gather_general(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask,
    uint32_t R, uint32_t L, uint32_t P, uint32_t D, uint32_t S,
    uint32_t K_or_tileP, uint32_t chunks,
    uint32_t t_base, uint32_t t_rem, uint32_t m_base, uint32_t m_rem,
    float invPD, float invD) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    if (chunks == 1u) {
        patch_v3::PeoRunGatherMultirowImpl<true>(
            x, z, mask, R, L, P, D, S, K_or_tileP, t_base, t_rem, m_base, m_rem, invPD, invD);
        return;
    }
    patch_v3::PeoRunGatherGeneralSubrow(
        x, z, mask, R, L, P, D, S, K_or_tileP, chunks, t_base, t_rem, m_base, m_rem, invPD, invD);
#endif
}
