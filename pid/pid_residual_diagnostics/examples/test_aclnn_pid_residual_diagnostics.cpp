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
#include "pid_residual_diagnostics_host.h"

namespace {

#define CHECK_ACL(expr) pid_bench::CheckAcl((expr), #expr)

int RunSmoke(int device_id)
{
    const int64_t batch = 2;
    const int64_t sample_count = 4;
    const int64_t max_lag = 2;
    const std::vector<float> actual = {1.0f, 2.0f, 3.0f, 4.0f, 3.0f, 1.0f, 2.0f, 4.0f};
    const std::vector<float> predicted = {1.0f, 1.0f, 3.0f, 5.0f, 2.0f, 2.0f, 2.0f, 2.0f};
    std::vector<float> metrics(static_cast<size_t>(batch * PID_RESIDUAL_DIAGNOSTICS_METRIC_COUNT), -999.0f);
    std::vector<float> autocorr(static_cast<size_t>(batch * max_lag), -999.0f);

    const pid_bench::AclSession acl(device_id);
    const auto stream = acl.stream();

    const auto d_actual = pid_bench::AllocateDevice(actual.size() * sizeof(float));
    const auto d_predicted = pid_bench::AllocateDevice(predicted.size() * sizeof(float));
    const auto d_metrics = pid_bench::AllocateDevice(metrics.size() * sizeof(float));
    const auto d_autocorr = pid_bench::AllocateDevice(autocorr.size() * sizeof(float));
    const uint64_t workspace_size = aclnnPidResidualDiagnosticsGetWorkspaceSize(batch, sample_count, max_lag);
    const auto workspace = pid_bench::AllocateDevice(workspace_size);

    pid_bench::CopyToDevice(d_actual.get(), actual);
    pid_bench::CopyToDevice(d_predicted.get(), predicted);
    pid_bench::CopyToDevice(d_metrics.get(), metrics);
    pid_bench::CopyToDevice(d_autocorr.get(), autocorr);

    const int32_t ret = aclnnPidResidualDiagnostics(
        d_actual.get(), d_predicted.get(), d_metrics.get(), d_autocorr.get(), batch, sample_count, max_lag, workspace.get(), workspace_size, stream);
    CHECK_ACL(static_cast<aclError>(ret));
    CHECK_ACL(aclrtSynchronizeStream(stream));
    pid_bench::CopyFromDevice(metrics, d_metrics.get());
    pid_bench::CopyFromDevice(autocorr, d_autocorr.get());

    // Reference: residual_diagnostics for residuals [0, 1, 0, -1] and [1, -1, 0, 2].
    const std::vector<float> expected_metrics = {
        0.0f, 0.8164966f, 0.5f, 0.7071068f, 1.0f, 36.754448f, 1.5f, 3.0f,
        0.5f, 1.2909944f, 1.0f, 1.2247449f, 2.0f, -9.544516f, 1.5f, 3.18f};
    const std::vector<float> expected_autocorr = {0.0f, -0.5f, -0.15f, -0.5f};
    const auto matches = [](const std::vector<float>& values, const std::vector<float>& expected, const char* name) {
        if (values.size() != expected.size()) return false;
        for (size_t i = 0; i < values.size(); ++i) {
            if (!std::isfinite(values[i]) || std::fabs(values[i] - expected[i]) >= 1.0e-3f) {
                std::cerr << name << "[" << i << "]=" << values[i] << ", expected " << expected[i] << std::endl;
                return false;
            }
        }
        return true;
    };
    const bool passed = matches(metrics, expected_metrics, "metrics") &&
                        matches(autocorr, expected_autocorr, "autocorr");

    std::cout << "PidResidualDiagnostics smoke mean=" << metrics[0] << " mae=" << metrics[2]
              << " rmse=" << metrics[3] << " max_abs=" << metrics[4] << " dw=" << metrics[6]
              << " autocorr=[" << autocorr[0] << ", " << autocorr[1] << "]" << std::endl;
    std::cout << (passed ? "PASSED" : "FAILED") << std::endl;

    return passed ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv)
{
    return pid_bench::RunSmokeMain(argc, argv, RunSmoke);
}
