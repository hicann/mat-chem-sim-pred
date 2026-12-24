/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../common/pid_residual_kernel.h"
#include "../../common/pid_scalar_tiling.h"

using namespace pid_scalar;

#ifdef PID_OPP
__aicore__ inline void pid_windowed_residual_diagnostics_kernel(
#else
extern "C" __global__ __aicore__ void pid_windowed_residual_diagnostics_kernel(
#endif
    GM_ADDR actual, GM_ADDR predicted, GM_ADDR metrics, GM_ADDR autocorr, GM_ADDR tiling)
{
    const __gm__ WindowedResidualDiagnosticsTilingData* tiling_data =
        reinterpret_cast<const __gm__ WindowedResidualDiagnosticsTilingData*>(tiling);
    const uint32_t batch = tiling_data->batch;
    const uint32_t sample_count = tiling_data->sample_count;
    const uint32_t window_size = tiling_data->window_size;
    const uint32_t stride = tiling_data->stride;
    const uint32_t max_lag = tiling_data->max_lag;
    const uint32_t window_count = tiling_data->window_count;
    const uint32_t core_num = tiling_data->core_num;
    const uint32_t total_windows = static_cast<uint32_t>(static_cast<uint64_t>(batch) * window_count);

    if (batch == 0U || sample_count <= 1U || window_size <= 1U || stride == 0U || max_lag == 0U ||
        max_lag >= window_size || window_count == 0U || core_num == 0U) {
        return;
    }

    ResidualDiagnostics diagnostics;
    diagnostics.Init(actual, predicted, metrics, autocorr);

    const TaskRange range = DistributeTasks(total_windows, core_num);
    for (uint32_t task = range.begin; task < range.end; ++task) {
        const uint32_t loop = task / window_count;
        const uint64_t window_start = static_cast<uint64_t>(task % window_count) * stride;
        const uint64_t input_base = static_cast<uint64_t>(loop) * static_cast<uint64_t>(sample_count) + window_start;

        diagnostics.Compute(input_base, window_size, max_lag, task);
    }
}
