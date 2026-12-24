/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#if __has_include("quantile_huber_monotonic_rearrange_grad_kernel_impl.h")
#include "quantile_huber_monotonic_rearrange_grad_kernel_impl.h"
#else
#include "../../op_kernel/quantile_huber_monotonic_rearrange_grad_kernel_impl.h"
#endif

extern "C" __global__ __aicore__ void quantile_huber_monotonic_rearrange_grad_fused(
    GM_ADDR rawQuantiles, GM_ADDR targets, GM_ADDR quantileLevels,
    GM_ADDR rearrangedOut, GM_ADDR gradRawOut, GM_ADDR rowLossOut,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(data, tiling);
    const QuantileHuberMonotonicRearrangeGradTiling params{data.num_rows, data.num_quantiles,
        data.huber_kappa};
    QuantileHuberMonotonicRearrangeGradKernel kernel;
    kernel.Init(rawQuantiles, targets, quantileLevels, rearrangedOut,
        gradRawOut, rowLossOut, params);
    kernel.Process();
}
