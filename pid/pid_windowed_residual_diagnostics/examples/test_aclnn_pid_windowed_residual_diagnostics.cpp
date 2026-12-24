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
#include "pid_windowed_residual_diagnostics_host.h"

namespace {

#define CHECK_ACL(expr) pid_bench::CheckAcl((expr), #expr)

int RunSmoke(int device_id)
{
    const int64_t batch = 1;
    const int64_t sample_count = 6;
    const int64_t window_size = 4;
    const int64_t stride = 2;
    const int64_t max_lag = 2;
    const int64_t window_count =
        aclnnPidWindowedResidualDiagnosticsGetWindowCount(sample_count, window_size, stride);
    if (window_count != 2) {
        std::cerr << "FAILED: expected 2 windows, got " << window_count << std::endl;
        return 2;
    }
    const std::vector<float> actual = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<float> predicted = {1.0f, 1.0f, 3.0f, 5.0f, 5.0f, 4.0f};
    std::vector<float> metrics(
        static_cast<size_t>(batch * window_count * PID_WINDOWED_RESIDUAL_DIAGNOSTICS_METRIC_COUNT), 0.0f);
    std::vector<float> autocorr(static_cast<size_t>(batch * window_count * max_lag), 0.0f);

    const pid_bench::AclSession acl(device_id);
    const auto stream = acl.stream();

    const auto d_actual = pid_bench::AllocateDevice(actual.size() * sizeof(float));
    const auto d_predicted = pid_bench::AllocateDevice(predicted.size() * sizeof(float));
    const auto d_metrics = pid_bench::AllocateDevice(metrics.size() * sizeof(float));
    const auto d_autocorr = pid_bench::AllocateDevice(autocorr.size() * sizeof(float));
    const uint64_t workspace_size =
        aclnnPidWindowedResidualDiagnosticsGetWorkspaceSize(batch, sample_count, window_size, stride, max_lag);
    const auto workspace = pid_bench::AllocateDevice(workspace_size);

    pid_bench::CopyToDevice(d_actual.get(), actual);
    pid_bench::CopyToDevice(d_predicted.get(), predicted);

    const int32_t ret = aclnnPidWindowedResidualDiagnostics(
        d_actual.get(), d_predicted.get(), d_metrics.get(), d_autocorr.get(), batch, sample_count, window_size, stride, max_lag, workspace.get(),
        workspace_size, stream);
    CHECK_ACL(static_cast<aclError>(ret));
    CHECK_ACL(aclrtSynchronizeStream(stream));
    pid_bench::CopyFromDevice(metrics, d_metrics.get());
    pid_bench::CopyFromDevice(autocorr, d_autocorr.get());

    // Window 1 residuals [0, -1, 0, 2] have centered energy 19/4.
    const float rmse1 = metrics[PID_WINDOWED_RESIDUAL_DIAGNOSTICS_METRIC_COUNT + 3];
    const bool passed =
        std::fabs(metrics[0] - 0.0f) < 1.0e-3f &&
        std::fabs(metrics[2] - 0.5f) < 1.0e-3f && std::fabs(metrics[3] - 0.70710678f) < 1.0e-3f &&
        std::fabs(metrics[4] - 1.0f) < 1.0e-3f && std::fabs(metrics[6] - 1.5f) < 1.0e-3f &&
        std::fabs(autocorr[0]) < 1.0e-3f && std::fabs(autocorr[1] + 0.5f) < 1.0e-3f &&
        std::isfinite(rmse1) && std::fabs(rmse1 - std::sqrt(1.25f)) < 1.0e-3f &&
        std::fabs(autocorr[2] - 3.0f / 76.0f) < 1.0e-3f && std::fabs(autocorr[3] + 17.0f / 38.0f) < 1.0e-3f;

    std::cout << "PidWindowedResidualDiagnostics smoke windows=" << window_count << " w0_mean=" << metrics[0]
              << " w0_mae=" << metrics[2] << " w0_rmse=" << metrics[3] << " w0_dw=" << metrics[6]
              << " w0_autocorr=[" << autocorr[0] << ", " << autocorr[1] << "] w1_rmse=" << rmse1
              << " w1_autocorr=[" << autocorr[2] << ", " << autocorr[3] << "]" << std::endl;
    std::cout << (passed ? "PASSED" : "FAILED") << std::endl;

    return passed ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv)
{
    return pid_bench::RunSmokeMain(argc, argv, RunSmoke);
}
