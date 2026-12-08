/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_SCALAR_TILING_H_
#define PID_SCALAR_TILING_H_

#include <cstdint>

namespace pid_scalar {

struct ResidualDiagnosticsTilingData {
    uint32_t batch;
    uint32_t sample_count;
    uint32_t max_lag;
    uint32_t core_num;
    uint32_t metric_count;
};

struct WindowedResidualDiagnosticsTilingData {
    uint32_t batch;
    uint32_t sample_count;
    uint32_t window_size;
    uint32_t stride;
    uint32_t max_lag;
    uint32_t window_count;
    uint32_t core_num;
    uint32_t metric_count;
};

struct TuningRuleBatchTilingData {
    uint32_t batch;
    uint32_t core_num;
    uint32_t rule_count;
    uint32_t param_count;
    uint32_t diagnostic_count;
};

struct StepResponseFeaturesTilingData {
    uint32_t batch;
    uint32_t candidates;
    uint32_t sample_count;
    uint32_t total_tasks;
    uint32_t core_num;
    uint32_t feature_count;
    float sample_interval;
    float settle_band_ratio;
};

struct ControlPerformanceTilingData {
    uint32_t batch;
    uint32_t sample_count;
    uint32_t core_num;
    uint32_t metric_count;
    float sample_interval;
    float settle_band;
};

struct ProcessCapabilityTilingData {
    uint32_t batch;
    uint32_t sample_count;
    uint32_t core_num;
    uint32_t metric_count;
};

}  // namespace pid_scalar

#endif  // PID_SCALAR_TILING_H_
