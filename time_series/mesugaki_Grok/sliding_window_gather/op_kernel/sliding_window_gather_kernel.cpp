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
#if defined(__NPU_DEVICE__) && !defined(__DAV_C220_CUBE__)
#define L2_CACHE_HINT 1
#endif
#include "kernel_operator.h"

#include "swg_chunked_general.h"
#include "swg_contig_tiny.h"
#include "swg_d1_batch_reuse.h"
#include "swg_d1_ring_d2.h"
#include "swg_d1_ring_q2.h"
#include "swg_d1_vcopy.h"
#include "swg_micro.h"

extern "C" __global__ __aicore__ void sliding_noop_kernel()
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
}

extern "C" __global__ __aicore__ void sliding_micro_contig_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t totalPts, uint32_t outBytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sliding_v2::RunMicroContig(x, out, index, totalPts, outBytes);
#endif
}

extern "C" __global__ __aicore__ void sliding_micro_gather_c1_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint64_t cfg)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sliding_v2::RunMicroGatherC1(x, out, index, cfg);
#endif
}

extern "C" __global__ __aicore__ void sliding_micro_gather_c2w4_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint64_t cfg)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sliding_v2::RunMicroGatherC2W4(x, out, index, cfg);
#endif
}

extern "C" __global__ __aicore__ void sliding_micro_gather_gen_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t P, uint32_t W, uint32_t S, uint32_t D, uint32_t C)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sliding_v2::RunMicroGatherGen(x, out, index, P, W, S, D, C);
#endif
}

extern "C" __global__ __aicore__ void sliding_tiny_vcopy_w8_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint64_t cfg)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sliding_v2::RunTinyVcopyW8(x, out, index, cfg);
#endif
}

extern "C" __global__ __aicore__ void sliding_tiny_vcopy_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint64_t cfg)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sliding_v2::RunTinyVcopy(x, out, index, cfg);
#endif
}

extern "C" __global__ __aicore__ void sliding_contig_uniform_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t corePts, uint32_t C)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sliding_v2::RunContigUniform(x, out, index, corePts, C);
#endif
}

extern "C" __global__ __aicore__ void sliding_contig_oneshot_a32_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint64_t cfg)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sliding_v2::RunContigOneshotA32(x, out, index, cfg);
#endif
}

extern "C" __global__ __aicore__ void sliding_contig_oneshot_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t totalPts, uint32_t C, uint32_t unitPts, uint32_t uBase, uint32_t uRem, uint32_t aligned32)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sliding_v2::RunContigOneshot(x, out, index, totalPts, C, unitPts, uBase, uRem, aligned32);
#endif
}

extern "C" __global__ __aicore__ void sliding_contig_stream_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t totalPts, uint32_t C, uint32_t unitPts, uint32_t uBase, uint32_t uRem, uint32_t cacheMode)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sliding_v2::RunContigStream(x, out, index, totalPts, C, unitPts, uBase, uRem, cacheMode);
#endif
}

extern "C" __global__ __aicore__ void sliding_d1_batch_reuse_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t P, uint32_t W, uint32_t S, uint32_t C, uint32_t pBase, uint32_t pRem, uint32_t cacheMode)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sliding_v2::RunD1BatchReuse(x, out, index, P, W, S, C, pBase, pRem, cacheMode);
#endif
}

extern "C" __global__ __aicore__ void sliding_d1_vcopy_oneshot_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint64_t cfg)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sliding_v2::RunD1VcopyOneShot(x, out, index, cfg);
#endif
}

extern "C" __global__ __aicore__ void sliding_d1_vcopy_coal64_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t P, uint32_t W, uint32_t S, uint32_t C, uint32_t pBase, uint32_t pRem, uint32_t cacheMode)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sliding_v2::RunD1VcopyCoal64(x, out, index, P, W, S, C, pBase, pRem, cacheMode);
#endif
}

extern "C" __global__ __aicore__ void sliding_d1_ring_q2_stream_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t P, uint32_t W, uint32_t S, uint32_t C, uint32_t pBase, uint32_t pRem, uint32_t cacheMode)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sliding_v2::RunD1RingQ2Stream(x, out, index, P, W, S, C, pBase, pRem, cacheMode);
#endif
}

extern "C" __global__ __aicore__ void sliding_d1_ring_q2_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t P, uint32_t W, uint32_t S, uint32_t C, uint32_t pBase, uint32_t pRem, uint32_t cacheMode)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sliding_v2::RunD1RingQ2(x, out, index, P, W, S, C, pBase, pRem, cacheMode);
#endif
}

extern "C" __global__ __aicore__ void sliding_d1_ring_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t P, uint32_t W, uint32_t S, uint32_t C, uint32_t pBase, uint32_t pRem, uint32_t cacheMode)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sliding_v2::RunD1Ring(x, out, index, P, W, S, C, pBase, pRem, cacheMode);
#endif
}

extern "C" __global__ __aicore__ void sliding_d2_reuse_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t P, uint32_t W, uint32_t S, uint32_t K, uint32_t pBase, uint32_t pRem, uint32_t cacheMode)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sliding_v2::RunD2Reuse(x, out, index, P, W, S, K, pBase, pRem, cacheMode);
#endif
}

extern "C" __global__ __aicore__ void sliding_ub_vgather_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t P, uint32_t W, uint32_t S, uint32_t D, uint32_t C, uint32_t K,
    uint32_t pBase, uint32_t pRem, float invW, float invC)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sliding_v2::RunUbVgather(x, out, index, P, W, S, D, C, K, pBase, pRem, invW, invC);
#endif
}

extern "C" __global__ __aicore__ void sliding_chunked_general_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint64_t packWS, uint64_t packDC,
    uint32_t P, uint32_t chunkPts, uint32_t pieces, uint32_t tBase, uint32_t tRem, float invC)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sliding_v2::RunChunkedGeneral(x, out, index, packWS, packDC, P, chunkPts, pieces, tBase, tRem, invC);
#endif
}
