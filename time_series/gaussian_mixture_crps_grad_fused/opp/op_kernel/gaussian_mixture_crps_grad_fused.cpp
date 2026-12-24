/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#if __has_include("gaussian_mixture_crps_grad_kernel_impl.h")
#include "gaussian_mixture_crps_grad_kernel_impl.h"
#else
#include "../../op_kernel/gaussian_mixture_crps_grad_kernel_impl.h"
#endif

extern "C" __global__ __aicore__ void gaussian_mixture_crps_grad_fused(
    GM_ADDR yTarget, GM_ADDR weights, GM_ADDR means, GM_ADDR stds,
    GM_ADDR crpsOut, GM_ADDR gradWeightOut, GM_ADDR gradMeanOut, GM_ADDR gradStdOut,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(data, tiling);
    const GaussianMixtureCrpsGradTiling params{data.batch_size, data.num_comp, data.min_std};
    GaussianMixtureCrpsGradKernel kernel;
    kernel.Init(yTarget, weights, means, stds, crpsOut, gradWeightOut, gradMeanOut,
        gradStdOut, params);
    kernel.Process();
}
