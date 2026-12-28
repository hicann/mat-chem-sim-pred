/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "body_slice_extract_tiny_smallx_impl.h"
#include "body_slice_extract_tiny_crop_pad_impl.h"
#include "body_slice_extract_m2a_impl.h"
#include "body_slice_extract_m3_vor_impl.h"
#include "body_slice_extract_m3_planes_impl.h"
#include "body_slice_extract_m3_rows_impl.h"
#include "body_slice_extract_gen_crop_impl.h"

extern "C" __global__ __aicore__ void body_slice_empty()
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
}

extern "C" __global__ __aicore__ void body_slice_tiny1_smallx_crop_f32(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012, uint32_t xBytesFlag, uint32_t outBytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#ifdef BODY_CPU_MODE
    (void)xBytesFlag; (void)outBytes;
    body_v6::CpuSimRunSingle(x, starts, steps, y, d012, s012, 1u, 0u);
#elif !defined(__DAV_C220_CUBE__)
    body_v6::Tiny1SmallXCropF32Impl(x, starts, steps, y, d012, s012, xBytesFlag, outBytes);
#endif
}

extern "C" __global__ __aicore__ void body_slice_tiny1_smallx_vgather_f32(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012, uint32_t xBlks, uint32_t yBlks)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#ifdef BODY_CPU_MODE
    (void)xBlks; (void)yBlks;
    body_v6::CpuSimRunSingle(x, starts, steps, y, d012, s012, 1u, 0u);
#elif !defined(__DAV_C220_CUBE__)
    body_v6::Tiny1SmallXVgatherF32Impl(x, starts, steps, y, d012, s012, xBlks, yBlks);
#endif
}

extern "C" __global__ __aicore__ void body_slice_tiny1_smallx_pad_f32(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint32_t s0, uint32_t xBytesFlag, uint32_t padWord)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#ifdef BODY_CPU_MODE
    (void)xBytesFlag;
    body_v6::CpuSimRunSingle(x, starts, steps, y, d012, static_cast<uint64_t>(s0) | (1ULL << 16) | (1ULL << 32), 0u, padWord);
#elif !defined(__DAV_C220_CUBE__)
    body_v6::Tiny1SmallXPadF32Impl(x, starts, steps, y, d012, s0, xBytesFlag, padWord);
#endif
}

extern "C" __global__ __aicore__ void body_slice_tiny_smallx_pad_gen(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint32_t padWord)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#ifdef BODY_CPU_MODE
    body_v6::CpuSimRunPacked(x, starts, steps, y, d012, s012bf, padWord, false);
#elif !defined(__DAV_C220_CUBE__)
    body_v6::TinySmallXPadGenImpl(x, starts, steps, y, d012, s012bf, padWord);
#endif
}

extern "C" __global__ __aicore__ void body_slice_tiny1_crop_2d_f32(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y, uint64_t d012, uint64_t s012)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#ifdef BODY_CPU_MODE
    body_v6::CpuSimRunSingle(x, starts, steps, y, d012, s012, 1u, 0u);
#elif !defined(__DAV_C220_CUBE__)
    body_v6::Tiny1Crop2DF32Impl(x, starts, steps, y, d012, s012);
#endif
}

extern "C" __global__ __aicore__ void body_slice_tiny_crop_nat32_2d_f32(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#ifdef BODY_CPU_MODE
    (void)work;
    body_v6::CpuSimRunPacked(x, starts, steps, y, d012, s012bf, 0u, true);
#elif !defined(__DAV_C220_CUBE__)
    body_v6::TinyCropNat322DF32Impl(x, starts, steps, y, d012, s012bf, work);
#endif
}

extern "C" __global__ __aicore__ void body_slice_tiny_crop_gen(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#ifdef BODY_CPU_MODE
    (void)work;
    body_v6::CpuSimRunPacked(x, starts, steps, y, d012, s012bf, 0u, true);
#elif !defined(__DAV_C220_CUBE__)
    body_v6::TinyCropGenImpl(x, starts, steps, y, d012, s012bf, work);
#endif
}

extern "C" __global__ __aicore__ void body_slice_tiny1_largex_pad_f32(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012, uint32_t nBlksReps, uint32_t padWord)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#ifdef BODY_CPU_MODE
    (void)nBlksReps;
    body_v6::CpuSimRunSingle(x, starts, steps, y, d012, s012, 0u, padWord);
#elif !defined(__DAV_C220_CUBE__)
    body_v6::Tiny1LargeXPadF32Impl(x, starts, steps, y, d012, s012, nBlksReps, padWord);
#endif
}

extern "C" __global__ __aicore__ void body_slice_tiny_largex_pad(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint32_t padWord)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#ifdef BODY_CPU_MODE
    body_v6::CpuSimRunPacked(x, starts, steps, y, d012, s012bf, padWord, false);
#elif !defined(__DAV_C220_CUBE__)
    body_v6::TinyLargeXPadImpl(x, starts, steps, y, d012, s012bf, padWord);
#endif
}

extern "C" __global__ __aicore__ void body_slice_main_m2a_full(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#ifdef BODY_CPU_MODE
    (void)work;
    if (AscendC::GetBlockIdx() != 0) return;
    body_v6::PackedDims d = body_v6::UnpackD012(d012);
    body_v6::CpuSimExecuteRaw(x, starts, steps, y, 1u, d.d0, d.d1, d.d2, d.d0, d.d1, d.d2, static_cast<uint32_t>(s012bf >> 56), 0u);
#elif !defined(__DAV_C220_CUBE__)
    body_v6::MainM2aFullImpl(x, starts, steps, y, d012, s012bf, work);
#endif
}

extern "C" __global__ __aicore__ void body_slice_main_m2a(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#ifdef BODY_CPU_MODE
    (void)work;
    body_v6::CpuSimRunPacked(x, starts, steps, y, d012, s012bf, 0u, true);
#elif !defined(__DAV_C220_CUBE__)
    body_v6::MainM2aImpl(x, starts, steps, y, d012, s012bf, work);
#endif
}

extern "C" __global__ __aicore__ void body_slice_main_m3_vor_planes(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#ifdef BODY_CPU_MODE
    (void)work;
    body_v6::CpuSimRunPacked(x, starts, steps, y, d012, s012bf, 0u, true);
#elif !defined(__DAV_C220_CUBE__)
    body_v6::MainM3VorPlanesImpl(x, starts, steps, y, d012, s012bf, work);
#endif
}

extern "C" __global__ __aicore__ void body_slice_main_m3_vor_rows(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work, uint64_t invPack)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#ifdef BODY_CPU_MODE
    (void)work; (void)invPack;
    body_v6::CpuSimRunPacked(x, starts, steps, y, d012, s012bf, 0u, true);
#elif !defined(__DAV_C220_CUBE__)
    body_v6::MainM3VorRowsImpl(x, starts, steps, y, d012, s012bf, work, invPack);
#endif
}

extern "C" __global__ __aicore__ void body_slice_main_m3_bulk_unaligned(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work, uint64_t invPack)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#ifdef BODY_CPU_MODE
    (void)work; (void)invPack;
    body_v6::CpuSimRunPacked(x, starts, steps, y, d012, s012bf, 0u, true);
#elif !defined(__DAV_C220_CUBE__)
    body_v6::MainM3BulkUnalignedImpl(x, starts, steps, y, d012, s012bf, work, invPack);
#endif
}

extern "C" __global__ __aicore__ void body_slice_main_m3_2d_planes(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#ifdef BODY_CPU_MODE
    (void)work;
    body_v6::CpuSimRunPacked(x, starts, steps, y, d012, s012bf, 0u, true);
#elif !defined(__DAV_C220_CUBE__)
    body_v6::MainM32DPlanesImpl(x, starts, steps, y, d012, s012bf, work);
#endif
}

extern "C" __global__ __aicore__ void body_slice_main_pad_vor(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work, uint32_t padWord)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#ifdef BODY_CPU_MODE
    (void)work;
    body_v6::CpuSimRunPacked(x, starts, steps, y, d012, s012bf, padWord, true);
#elif !defined(__DAV_C220_CUBE__)
    body_v6::MainPadVorImpl(x, starts, steps, y, d012, s012bf, work, padWord);
#endif
}

extern "C" __global__ __aicore__ void body_slice_main_m3_2d_rows(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work, uint64_t invPack)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#ifdef BODY_CPU_MODE
    (void)work; (void)invPack;
    body_v6::CpuSimRunPacked(x, starts, steps, y, d012, s012bf, 0u, true);
#elif !defined(__DAV_C220_CUBE__)
    body_v6::MainM32DRowsImpl(x, starts, steps, y, d012, s012bf, work, invPack);
#endif
}

extern "C" __global__ __aicore__ void body_slice_main_m3_unaligned(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work, uint64_t invPack)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#ifdef BODY_CPU_MODE
    (void)work; (void)invPack;
    body_v6::CpuSimRunPacked(x, starts, steps, y, d012, s012bf, 0u, true);
#elif !defined(__DAV_C220_CUBE__)
    body_v6::MainM3UnalignedImpl(x, starts, steps, y, d012, s012bf, work, invPack);
#endif
}

extern "C" __global__ __aicore__ void body_slice_main_gen(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y, MainPlan p)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#ifdef BODY_CPU_MODE
    if (AscendC::GetBlockIdx() != 0) return;
    body_v6::CpuSimExecuteRaw(x, starts, steps, y, p.B, p.D0, p.D1, p.D2, p.S0, p.S1, p.S2, p.flags, p.padWord);
#elif !defined(__DAV_C220_CUBE__)
    body_v6::MainGenImpl(x, starts, steps, y, p);
#endif
}
