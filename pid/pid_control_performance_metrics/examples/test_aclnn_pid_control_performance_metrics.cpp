/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "../../common/pid_acl_bench_utils.h"
#include "pid_control_performance_metrics_host.h"

namespace {

#define CHECK_ACL(expr) pid_bench::CheckAcl((expr), #expr)

int ReportSmoke(const std::vector<float>& metrics)
{
    const float mean0 = metrics[0];
    const float iae0 = metrics[8];
    const float ise0 = metrics[9];
    const float settling0 = metrics[18];
    const float out_count1 = metrics[PID_CONTROL_PERFORMANCE_METRIC_COUNT + 15];
    const bool passed = std::fabs(mean0 - 50.75f) < 1.0e-3f && std::fabs(iae0 - 3.0f) < 1.0e-3f &&
                        std::fabs(ise0 - 5.0f) < 1.0e-3f && std::fabs(settling0 - 3.0f) < 1.0e-3f &&
                        std::fabs(out_count1 - 0.0f) < 1.0e-3f;

    std::cout << "PidControlPerformanceMetrics smoke mean0=" << mean0 << " iae0=" << iae0
              << " ise0=" << ise0 << " settling0=" << settling0 << " out_count1=" << out_count1 << std::endl;
    std::cout << (passed ? "PASSED" : "FAILED") << std::endl;

    return passed ? 0 : 2;
}

int RunSmoke(int device_id)
{
    const int64_t batch = 2;
    const int64_t sample_count = 4;
    const float sample_interval = 1.0f;
    const float settle_band = 0.1f;
    const std::vector<float> pv = {
        50.0f, 51.0f, 52.0f, 50.0f,
        48.0f, 49.0f, 50.0f, 51.0f,
    };
    const std::vector<float> sp = {
        50.0f, 50.0f, 50.0f, 50.0f,
        50.0f, 50.0f, 50.0f, 50.0f,
    };
    const std::vector<float> lsl = {47.0f, 47.0f};
    const std::vector<float> usl = {53.0f, 53.0f};
    const std::vector<float> mv_variance = {0.25f, 0.25f};
    std::vector<float> metrics(static_cast<size_t>(batch * PID_CONTROL_PERFORMANCE_METRIC_COUNT), 0.0f);

    const pid_bench::AclSession acl(device_id);
    const auto stream = acl.stream();

    const auto d_pv = pid_bench::AllocateDevice(pv.size() * sizeof(float));
    const auto d_sp = pid_bench::AllocateDevice(sp.size() * sizeof(float));
    const auto d_lsl = pid_bench::AllocateDevice(lsl.size() * sizeof(float));
    const auto d_usl = pid_bench::AllocateDevice(usl.size() * sizeof(float));
    const auto d_mv_variance = pid_bench::AllocateDevice(mv_variance.size() * sizeof(float));
    const auto d_metrics = pid_bench::AllocateDevice(metrics.size() * sizeof(float));
    const uint64_t workspace_size = aclnnPidControlPerformanceMetricsGetWorkspaceSize(batch, sample_count);
    const auto workspace = pid_bench::AllocateDevice(workspace_size);

    pid_bench::CopyToDevice(d_pv.get(), pv);
    pid_bench::CopyToDevice(d_sp.get(), sp);
    pid_bench::CopyToDevice(d_lsl.get(), lsl);
    pid_bench::CopyToDevice(d_usl.get(), usl);
    pid_bench::CopyToDevice(d_mv_variance.get(), mv_variance);

    const int32_t ret = aclnnPidControlPerformanceMetrics(
        d_pv.get(), d_sp.get(), d_lsl.get(), d_usl.get(), d_mv_variance.get(), d_metrics.get(), batch, sample_count, sample_interval, settle_band,
        workspace.get(), workspace_size, stream);
    CHECK_ACL(static_cast<aclError>(ret));
    CHECK_ACL(aclrtSynchronizeStream(stream));
    pid_bench::CopyFromDevice(metrics, d_metrics.get());

    return ReportSmoke(metrics);
}

}  // namespace

int main(int argc, char** argv)
{
    return pid_bench::RunSmokeMain(argc, argv, RunSmoke);
}
