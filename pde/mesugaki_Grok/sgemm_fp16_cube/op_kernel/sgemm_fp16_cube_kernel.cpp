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

extern "C" __global__ __aicore__ void sgemm_1x1x1_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, float sa, float sb, float sc)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sgemm_v10::RunScalar1x1(
        reinterpret_cast<__gm__ const float*>(a),
        reinterpret_cast<__gm__ const float*>(b),
        reinterpret_cast<__gm__ float*>(c),
        sa, sb, sc);
#else
    (void)a; (void)b; (void)c; (void)sa; (void)sb; (void)sc;
#endif
}

extern "C" __global__ __aicore__ void sgemm_k1_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, uint64_t p0, uint64_t p1)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sgemm_v10::TinyArgs args = sgemm_v10::UnpackTiny(p0, p1);
    sgemm_v10::RunK1Aiv(
        reinterpret_cast<__gm__ const float*>(a),
        reinterpret_cast<__gm__ const float*>(b),
        reinterpret_cast<__gm__ float*>(c),
        args);
#else
    (void)a; (void)b; (void)c; (void)p0; (void)p1;
#endif
}

extern "C" __global__ __aicore__ void sgemm_tiny_lean_nn_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, uint64_t p0, uint64_t p1)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    sgemm_v10::TinyArgs args = sgemm_v10::UnpackTiny(p0, p1);
    sgemm_v10::RunTinyLeanNNAiv(
        reinterpret_cast<__gm__ const float*>(a),
        reinterpret_cast<__gm__ const float*>(b),
        reinterpret_cast<__gm__ float*>(c),
        args);
#else
    (void)a; (void)b; (void)c; (void)p0; (void)p1;
#endif
}
