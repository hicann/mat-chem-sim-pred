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
#include "pid_step_response_features_host.h"

namespace {

#define CHECK_ACL(expr) pid_bench::CheckAcl((expr), #expr)

int RunSmoke(int device_id)
{
    const int64_t batch = 1;
    const int64_t candidates = 2;
    const int64_t sample_count = 6;
    const float sample_interval = 1.0f;
    const float settle_band_ratio = 0.05f;
    const std::vector<float> pv = {0.0f, 2.0f, 5.0f, 9.0f, 11.0f, 10.0f,
                                   2.0f, 3.0f, 6.0f, 8.0f, 9.0f, 9.0f};
    const std::vector<float> sp = {0.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f};
    std::vector<float> features(static_cast<size_t>(batch * candidates * PID_STEP_RESPONSE_FEATURE_COUNT), -999.0f);

    const pid_bench::AclSession acl(device_id);
    const auto stream = acl.stream();

    const auto d_pv = pid_bench::AllocateDevice(pv.size() * sizeof(float));
    const auto d_sp = pid_bench::AllocateDevice(sp.size() * sizeof(float));
    const auto d_features = pid_bench::AllocateDevice(features.size() * sizeof(float));
    const uint64_t workspace_size = aclnnPidStepResponseFeaturesGetWorkspaceSize(batch, candidates, sample_count);
    const auto workspace = pid_bench::AllocateDevice(workspace_size);

    pid_bench::CopyToDevice(d_pv.get(), pv);
    pid_bench::CopyToDevice(d_sp.get(), sp);
    pid_bench::CopyToDevice(d_features.get(), features);

    const int32_t ret = aclnnPidStepResponseFeatures(
        d_pv.get(), d_sp.get(), d_features.get(), batch, candidates, sample_count, sample_interval, settle_band_ratio, workspace.get(),
        workspace_size, stream);
    CHECK_ACL(static_cast<aclError>(ret));
    CHECK_ACL(aclrtSynchronizeStream(stream));
    pid_bench::CopyFromDevice(features, d_features.get());

    // Reference: step_response_features. Only the first candidate reaches 90% of the step.
    const std::vector<float> expected = {
        0.0f, 10.0f, 0.0f, 11.0f, 0.0f, 0.1f, 1.0f, 2.0f, 4.0f, 5.0f, 15.0f, 91.0f,
        2.0f, 9.0f, 1.0f, 9.0f, 2.0f, 0.0f, 1.0f, 4.0f, 4.0f, 6.0f, 17.0f, 75.0f};
    bool passed = features.size() == expected.size();
    for (size_t i = 0; passed && i < features.size(); ++i) {
        if (!std::isfinite(features[i]) || std::fabs(features[i] - expected[i]) >= 1.0e-3f) {
            std::cerr << "features[" << i << "]=" << features[i] << ", expected " << expected[i] << std::endl;
            passed = false;
        }
    }

    std::cout << "PidStepResponseFeatures smoke initial=" << features[0] << " final=" << features[1]
              << " peak=" << features[3] << " overshoot=" << features[5] << " rise_time=" << features[7]
              << " peak_time=" << features[8] << " settling_time=" << features[9] << " iae=" << features[10]
              << " ise=" << features[11] << std::endl;
    std::cout << (passed ? "PASSED" : "FAILED") << std::endl;

    return passed ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv)
{
    return pid_bench::RunSmokeMain(argc, argv, RunSmoke);
}
