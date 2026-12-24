/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "../../common/pid_acl_bench_utils.h"
#include "pid_process_capability_metrics_host.h"

namespace {

#define CHECK_ACL(expr) pid_bench::CheckAcl((expr), #expr)

int RunSmoke(int device_id)
{
    const int64_t batch = 2;
    const int64_t sample_count = 4;
    const std::vector<float> values = {
        49.0f, 50.0f, 51.0f, 54.0f,
        48.0f, 49.0f, 50.0f, 51.0f,
    };
    const std::vector<float> lsl = {47.0f, 47.0f};
    const std::vector<float> usl = {53.0f, 53.0f};
    std::vector<float> metrics(static_cast<size_t>(batch * PID_PROCESS_CAPABILITY_METRIC_COUNT), 0.0f);

    const pid_bench::AclSession acl(device_id);
    const auto stream = acl.stream();

    const auto d_values = pid_bench::AllocateDevice(values.size() * sizeof(float));
    const auto d_lsl = pid_bench::AllocateDevice(lsl.size() * sizeof(float));
    const auto d_usl = pid_bench::AllocateDevice(usl.size() * sizeof(float));
    const auto d_metrics = pid_bench::AllocateDevice(metrics.size() * sizeof(float));
    const uint64_t workspace_size = aclnnPidProcessCapabilityMetricsGetWorkspaceSize(batch, sample_count);
    const auto workspace = pid_bench::AllocateDevice(workspace_size);

    pid_bench::CopyToDevice(d_values.get(), values);
    pid_bench::CopyToDevice(d_lsl.get(), lsl);
    pid_bench::CopyToDevice(d_usl.get(), usl);

    const int32_t ret = aclnnPidProcessCapabilityMetrics(
        d_values.get(), d_lsl.get(), d_usl.get(), d_metrics.get(), batch, sample_count, workspace.get(), workspace_size, stream);
    CHECK_ACL(static_cast<aclError>(ret));
    CHECK_ACL(aclrtSynchronizeStream(stream));
    pid_bench::CopyFromDevice(metrics, d_metrics.get());

    const float mean0 = metrics[0];
    const float out_count0 = metrics[10];
    const float mean1 = metrics[PID_PROCESS_CAPABILITY_METRIC_COUNT];
    const float min1 = metrics[PID_PROCESS_CAPABILITY_METRIC_COUNT + 11];
    const float max1 = metrics[PID_PROCESS_CAPABILITY_METRIC_COUNT + 12];
    const bool passed = std::fabs(mean0 - 51.0f) < 1.0e-3f && std::fabs(out_count0 - 1.0f) < 1.0e-3f &&
                        std::fabs(metrics[6] - 2.0f / std::sqrt(42.0f)) < 1.0e-3f &&
                        std::fabs(mean1 - 49.5f) < 1.0e-3f &&
                        std::fabs(min1 - 48.0f) < 1.0e-3f && std::fabs(max1 - 51.0f) < 1.0e-3f;

    std::cout << "PidProcessCapabilityMetrics smoke mean0=" << mean0 << " cpk0=" << metrics[6]
              << " out_count0=" << out_count0 << " mean1=" << mean1 << " min1=" << min1 << " max1=" << max1 << std::endl;
    std::cout << (passed ? "PASSED" : "FAILED") << std::endl;

    return passed ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv)
{
    return pid_bench::RunSmokeMain(argc, argv, RunSmoke);
}
