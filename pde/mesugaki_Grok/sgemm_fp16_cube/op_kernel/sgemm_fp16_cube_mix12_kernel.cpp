/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sgemm_fp16_cube_impl.h"

extern "C" __global__ __aicore__ void sgemm_tiny_cube_ehi_v21_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, uint64_t p0, uint64_t p1, uint64_t p2)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    sgemm_v10::PrivFastArgs args = sgemm_v10::UnpackPriv(p0, p1, p2);
    if ASCEND_IS_AIV {
        sgemm_v10::RunTinyCubeEhiV21Aiv(
            reinterpret_cast<__gm__ const float*>(a),
            reinterpret_cast<__gm__ const float*>(b),
            reinterpret_cast<__gm__ float*>(c), ws, args);
    }
    if ASCEND_IS_AIC {
        sgemm_v10::RunTinyCubeEhiV21Aic(reinterpret_cast<__gm__ float*>(c), ws, args);
    }
}

extern "C" __global__ __aicore__ void sgemm_lean_k2_db_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, uint64_t p0, uint64_t p1, uint64_t p2)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    sgemm_v10::PrivFastArgs args = sgemm_v10::UnpackPriv(p0, p1, p2);
    if ASCEND_IS_AIV {
        sgemm_v10::RunLeanK2DbAiv(
            reinterpret_cast<__gm__ const float*>(a),
            reinterpret_cast<__gm__ const float*>(b),
            reinterpret_cast<__gm__ float*>(c), ws, args);
    }
    if ASCEND_IS_AIC {
        sgemm_v10::RunLeanK2DbAic(reinterpret_cast<__gm__ float*>(c), ws, args);
    }
}

extern "C" __global__ __aicore__ void sgemm_lean_1shot_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, uint64_t p0, uint64_t p1, uint64_t p2)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    sgemm_v10::PrivFastArgs args = sgemm_v10::UnpackPriv(p0, p1, p2);
    if ASCEND_IS_AIV {
        sgemm_v10::RunLean1ShotAiv(
            reinterpret_cast<__gm__ const float*>(a),
            reinterpret_cast<__gm__ const float*>(b),
            reinterpret_cast<__gm__ float*>(c), ws, args);
    }
    if ASCEND_IS_AIC {
        sgemm_v10::RunLean1ShotAic(reinterpret_cast<__gm__ float*>(c), ws, args);
    }
}

extern "C" __global__ __aicore__ void sgemm_atomic_sk_ehi_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, uint64_t p0, uint64_t p1, uint64_t p2)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    sgemm_v10::PrivFastArgs args = sgemm_v10::UnpackPriv(p0, p1, p2);
    sgemm_v10::RunAtomicSkEhi(
        reinterpret_cast<__gm__ const float*>(a),
        reinterpret_cast<__gm__ const float*>(b),
        reinterpret_cast<__gm__ float*>(c), ws, args);
}

extern "C" __global__ __aicore__ void sgemm_priv_fast_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, uint64_t p0, uint64_t p1, uint64_t p2)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    sgemm_v10::PrivFastArgs args = sgemm_v10::UnpackPriv(p0, p1, p2);
    if ASCEND_IS_AIV {
        sgemm_v10::RunPrivFastAiv<>(
            reinterpret_cast<__gm__ const float*>(a),
            reinterpret_cast<__gm__ const float*>(b),
            reinterpret_cast<__gm__ float*>(c), ws, args);
    }
    if ASCEND_IS_AIC {
        sgemm_v10::RunPrivFastAic<>(reinterpret_cast<__gm__ float*>(c), ws, args);
    }
}

extern "C" __global__ __aicore__ void sgemm_coop_kslice_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, uint64_t p0, uint64_t p1, uint64_t p2)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    sgemm_v10::CoopCubeArgs args = sgemm_v10::UnpackCoop(p0, p1, p2);
    if ASCEND_IS_AIV {
        sgemm_v10::RunCoopKSliceAiv(
            reinterpret_cast<__gm__ const float*>(a),
            reinterpret_cast<__gm__ const float*>(b),
            reinterpret_cast<__gm__ float*>(c), ws, args);
    }
    if ASCEND_IS_AIC {
        sgemm_v10::RunCoopKSliceAic(reinterpret_cast<__gm__ float*>(c), ws, args);
    }
}

extern "C" __global__ __aicore__ void sgemm_super_clean_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, uint64_t p0, uint64_t p1, uint64_t p2)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    sgemm_v10::MixArgs args = sgemm_v10::UnpackMix(p0, p1, p2);
    if ASCEND_IS_AIV {
        sgemm_v10::RunSuperCleanAiv(
            reinterpret_cast<__gm__ const float*>(a),
            reinterpret_cast<__gm__ const float*>(b),
            reinterpret_cast<__gm__ float*>(c), ws, args);
    }
    if ASCEND_IS_AIC {
        sgemm_v10::RunSuperCleanAic(reinterpret_cast<__gm__ float*>(c), ws, args);
    }
}

extern "C" __global__ __aicore__ void sgemm_super_general_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, uint64_t p0, uint64_t p1, uint64_t p2)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    sgemm_v10::MixArgs args = sgemm_v10::UnpackMix(p0, p1, p2);
    if ASCEND_IS_AIV {
        sgemm_v10::RunGeneralMixAiv<true>(
            reinterpret_cast<__gm__ const float*>(a),
            reinterpret_cast<__gm__ const float*>(b),
            reinterpret_cast<__gm__ float*>(c), ws, args);
    }
    if ASCEND_IS_AIC {
        sgemm_v10::RunGeneralMixAic<true>(reinterpret_cast<__gm__ float*>(c), ws, args);
    }
}

extern "C" __global__ __aicore__ void sgemm_general_mix_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, uint64_t p0, uint64_t p1, uint64_t p2)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    sgemm_v10::MixArgs args = sgemm_v10::UnpackMix(p0, p1, p2);
    if ASCEND_IS_AIV {
        sgemm_v10::RunGeneralMixAiv<false>(
            reinterpret_cast<__gm__ const float*>(a),
            reinterpret_cast<__gm__ const float*>(b),
            reinterpret_cast<__gm__ float*>(c), ws, args);
    }
    if ASCEND_IS_AIC {
        sgemm_v10::RunGeneralMixAic<false>(reinterpret_cast<__gm__ float*>(c), ws, args);
    }
}

extern "C" __global__ __aicore__ void sgemm_tiny_1blk64_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, uint64_t p0, uint64_t p1, uint64_t p2)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    sgemm_v10::PrivFastArgs args = sgemm_v10::UnpackPriv(p0, p1, p2);
    if ASCEND_IS_AIV {
        sgemm_v10::PreloadIcache(4);
        sgemm_v10::RunTiny1Blk64Aiv(
            reinterpret_cast<__gm__ const float*>(a),
            reinterpret_cast<__gm__ const float*>(b),
            reinterpret_cast<__gm__ float*>(c), ws, args);
    }
    if ASCEND_IS_AIC {
        sgemm_v10::PreloadIcache(4);
        sgemm_v10::RunTiny1Blk64Aic(reinterpret_cast<__gm__ float*>(c), ws, args);
    }
}

extern "C" __global__ __aicore__ void sgemm_narrow_ehi_4slot_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, uint64_t p0, uint64_t p1, uint64_t p2)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    sgemm_v10::PrivFastArgs args = sgemm_v10::UnpackPriv(p0, p1, p2);
    if ASCEND_IS_AIV {
        sgemm_v10::RunNarrowEhi4SlotAiv(
            reinterpret_cast<__gm__ const float*>(a),
            reinterpret_cast<__gm__ const float*>(b),
            reinterpret_cast<__gm__ float*>(c), ws, args);
    }
    if ASCEND_IS_AIC {
        sgemm_v10::RunNarrowEhi4SlotAic(reinterpret_cast<__gm__ float*>(c), ws, args);
    }
}

extern "C" __global__ __aicore__ void sgemm_priv_k64_db_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, uint64_t p0, uint64_t p1, uint64_t p2)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    sgemm_v10::PrivFastArgs args = sgemm_v10::UnpackPriv(p0, p1, p2);
    if ASCEND_IS_AIV {
        sgemm_v10::RunPrivK64DbAiv(
            reinterpret_cast<__gm__ const float*>(a),
            reinterpret_cast<__gm__ const float*>(b),
            reinterpret_cast<__gm__ float*>(c), ws, args);
    }
    if ASCEND_IS_AIC {
        sgemm_v10::RunPrivK64DbAic(reinterpret_cast<__gm__ float*>(c), ws, args);
    }
}
