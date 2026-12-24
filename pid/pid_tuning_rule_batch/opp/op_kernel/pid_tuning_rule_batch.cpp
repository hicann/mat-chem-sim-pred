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
#include "pid_tuning_rule_batch_kernel.h"

extern "C" __global__ __aicore__ void pid_tuning_rule_batch(
    GM_ADDR process_gain, GM_ADDR time_constant, GM_ADDR dead_time, GM_ADDR lambda_value, GM_ADDR pid_params, GM_ADDR diagnostics,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    pid_tuning_rule_batch_kernel(process_gain, time_constant, dead_time, lambda_value, pid_params, diagnostics, tiling);
}
