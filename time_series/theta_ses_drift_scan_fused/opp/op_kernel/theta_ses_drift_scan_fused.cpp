/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#if __has_include("theta_ses_drift_scan_kernel_impl.h")
#include "theta_ses_drift_scan_kernel_impl.h"
#else
#include "../../op_kernel/theta_ses_drift_scan_kernel_impl.h"
#endif

extern "C" __global__ __aicore__ void theta_ses_drift_scan_fused(
    GM_ADDR ySeq, GM_ADDR lInit, GM_ADDR alpha, GM_ADDR driftSlope,
    GM_ADDR fittedOut, GM_ADDR forecastOut, GM_ADDR mseOut,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(data, tiling);
    const ThetaSesDriftScanTiling params{data.seq_len, data.channels, data.horizon, data.phi_damp,
        data.theta_weight, data.inv_seq_len};
    ThetaSesDriftScanKernel kernel;
    kernel.Init(ySeq, lInit, alpha, driftSlope, fittedOut, forecastOut, mseOut, params);
    kernel.Process();
}
