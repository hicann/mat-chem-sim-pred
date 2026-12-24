/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "theta_ses_drift_scan_kernel_impl.h"

extern "C" __global__ __aicore__ void theta_ses_drift_scan_kernel(
    GM_ADDR ySeq, GM_ADDR lInit, GM_ADDR alpha, GM_ADDR driftSlope,
    GM_ADDR fittedOut, GM_ADDR forecastOut, GM_ADDR mseOut,
    ThetaSesDriftScanTiling tiling)
{
    ThetaSesDriftScanKernel kernel;
    kernel.Init(ySeq, lInit, alpha, driftSlope, fittedOut, forecastOut, mseOut, tiling);
    kernel.Process();
}
