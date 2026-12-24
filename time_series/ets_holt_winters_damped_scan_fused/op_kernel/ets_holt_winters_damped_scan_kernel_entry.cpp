/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ets_holt_winters_damped_scan_kernel_impl.h"

extern "C" __global__ __aicore__ void ets_holt_winters_damped_scan_kernel(
    GM_ADDR seriesY, GM_ADDR initLevel, GM_ADDR initTrend, GM_ADDR initSeason,
    GM_ADDR alphaParam, GM_ADDR betaParam, GM_ADDR gammaParam, GM_ADDR phiParam,
    GM_ADDR fittedOut, GM_ADDR forecastOut, GM_ADDR sseOut,
    EtsHoltWintersDampedScanTiling tiling)
{
    EtsHoltWintersDampedScanKernel kernel;
    kernel.Init(
        seriesY, initLevel, initTrend, initSeason,
        alphaParam, betaParam, gammaParam, phiParam,
        fittedOut, forecastOut, sseOut, tiling);
    kernel.Process();
}
