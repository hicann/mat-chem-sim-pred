/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define CUSUM_ALARM_OPP
#include "cusum_alarm_kernel.h"

extern "C" __global__ __aicore__ void cusum_alarm_batch_fused(
    GM_ADDR x, GM_ADDR mu, GM_ADDR driftK, GM_ADDR thresholdH,
    GM_ADDR sPos, GM_ADDR sNeg, GM_ADDR alarms,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(data, tiling);
    CusumAlarmKernel kernel;
    kernel.Init(x, mu, driftK, thresholdH, sPos, sNeg, alarms, data);
    kernel.Process();
}
