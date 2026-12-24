/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define PID_OPP
#include "pid_control_performance_metrics_kernel.h"

extern "C" __global__ __aicore__ void pid_control_performance_metrics(
    GM_ADDR pv, GM_ADDR sp, GM_ADDR lsl, GM_ADDR usl, GM_ADDR mv_variance, GM_ADDR metrics,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    pid_control_performance_metrics_kernel(pv, sp, lsl, usl, mv_variance, metrics, tiling);
}
