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

extern "C" __global__ __aicore__ void sgemm_tiny_mix11_ehi_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, uint64_t p0, uint64_t p1, uint64_t p2)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    sgemm_v10::PrivFastArgs args = sgemm_v10::UnpackPriv(p0, p1, p2);
    if ASCEND_IS_AIV {
        sgemm_v10::RunTinyMix11EhiAiv(
            reinterpret_cast<__gm__ const float*>(a),
            reinterpret_cast<__gm__ const float*>(b),
            reinterpret_cast<__gm__ float*>(c), ws, args);
    }
    if ASCEND_IS_AIC {
        sgemm_v10::RunTinyMix11EhiAic(reinterpret_cast<__gm__ float*>(c), ws, args);
    }
}

extern "C" __global__ __aicore__ void sgemm_narrow_coop_mix11_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, uint64_t p0, uint64_t p1, uint64_t p2)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    sgemm_v10::PrivFastArgs args = sgemm_v10::UnpackPriv(p0, p1, p2);
    if ASCEND_IS_AIV {
        sgemm_v10::RunNarrowCoopMix11Aiv(
            reinterpret_cast<__gm__ const float*>(a),
            reinterpret_cast<__gm__ const float*>(b),
            reinterpret_cast<__gm__ float*>(c), ws, args);
    }
    if ASCEND_IS_AIC {
        sgemm_v10::RunNarrowCoopMix11Aic(reinterpret_cast<__gm__ float*>(c), ws, args);
    }
}

extern "C" __global__ __aicore__ void sgemm_coop_512_mix11_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, uint64_t p0, uint64_t p1, uint64_t p2)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    sgemm_v10::CoopCubeArgs args = sgemm_v10::UnpackCoop(p0, p1, p2);
    if ASCEND_IS_AIV {
        sgemm_v10::RunCoop512Mix11Aiv(
            reinterpret_cast<__gm__ const float*>(a),
            reinterpret_cast<__gm__ const float*>(b),
            reinterpret_cast<__gm__ float*>(c), ws, args);
    }
    if ASCEND_IS_AIC {
        sgemm_v10::RunCoop512W256B2Aic(reinterpret_cast<__gm__ float*>(c), ws, args);
    }
}

extern "C" __global__ __aicore__ void sgemm_coop_1024_s3_mix11_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, uint64_t p0, uint64_t p1, uint64_t p2)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    sgemm_v10::CoopCubeArgs args = sgemm_v10::UnpackCoop(p0, p1, p2);
    if ASCEND_IS_AIV {
        sgemm_v10::RunCoop1024S3Mix11Aiv(
            reinterpret_cast<__gm__ const float*>(a),
            reinterpret_cast<__gm__ const float*>(b),
            reinterpret_cast<__gm__ float*>(c), ws, args);
    }
    if ASCEND_IS_AIC {
        sgemm_v10::RunCoop1024S3Aic(reinterpret_cast<__gm__ float*>(c), ws, args);
    }
}

extern "C" __global__ __aicore__ void sgemm_splitk_16_mix11_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, uint64_t p0, uint64_t p1, uint64_t p2)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    sgemm_v10::PrivFastArgs args = sgemm_v10::UnpackPriv(p0, p1, p2);
    if ASCEND_IS_AIV {
        sgemm_v10::RunSplitK16Mix11Aiv(
            reinterpret_cast<__gm__ const float*>(a),
            reinterpret_cast<__gm__ const float*>(b),
            reinterpret_cast<__gm__ float*>(c), ws, args);
    }
    if ASCEND_IS_AIC {
        sgemm_v10::RunSplitK16L1B128Aic(reinterpret_cast<__gm__ float*>(c), ws, args);
    }
}
