/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#if __has_include("ets_holt_winters_damped_scan_kernel_impl.h")
#include "ets_holt_winters_damped_scan_kernel_impl.h"
#else
#include "../../op_kernel/ets_holt_winters_damped_scan_kernel_impl.h"
#endif

extern "C" __global__ __aicore__ void ets_holt_winters_damped_scan_fused(
    GM_ADDR seriesY, GM_ADDR initLevel, GM_ADDR initTrend, GM_ADDR initSeason,
    GM_ADDR alphaParam, GM_ADDR betaParam, GM_ADDR gammaParam, GM_ADDR phiParam,
    GM_ADDR fittedOut, GM_ADDR forecastOut, GM_ADDR sseOut,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(data, tiling);
    const EtsHoltWintersDampedScanTiling params{data.seq_len, data.num_series, data.season_len,
        data.horizon};
    EtsHoltWintersDampedScanKernel kernel;
    kernel.Init(seriesY, initLevel, initTrend, initSeason, alphaParam, betaParam,
        gammaParam, phiParam, fittedOut, forecastOut, sseOut, params);
    kernel.Process();
}
