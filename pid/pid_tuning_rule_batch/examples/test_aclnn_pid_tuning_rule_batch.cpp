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
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../common/pid_tuning_acl_sample.h"
#include "pid_tuning_rule_batch_host.h"

namespace {

#define CHECK_ACL(expr) pid_bench::CheckAcl((expr), #expr)

bool Near(float lhs, float rhs, float tol = 1.0e-4f)
{
    return std::fabs(lhs - rhs) <= tol;
}

bool CheckSmokeResult(const std::vector<float>& pid, const std::vector<float>& diag)
{
    if (!Near(pid[0], 3.0f) || !Near(pid[1], 0.75f) || !Near(pid[2], 3.0f)) {
        std::cerr << "ZN expected Kp/Ki/Kd=3/0.75/3, got " << pid[0] << ", " << pid[1] << ", " << pid[2]
                  << std::endl;
        return false;
    }
    if (!Near(diag[0], 1.0f) || !Near(diag[1], 0.2f)) {
        std::cerr << "warning: unexpected diagnostics[0:2]: " << diag[0] << ", " << diag[1] << std::endl;
    }
    const size_t invalid_base = static_cast<size_t>(2 * PID_TUNING_RULE_BATCH_RULE_COUNT *
                                                    PID_TUNING_RULE_BATCH_DIAGNOSTIC_COUNT);
    if (!Near(diag[invalid_base], 0.0f)) {
        std::cerr << "warning: invalid diagnostic row was not filtered" << std::endl;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv)
{
    const int32_t device_id = argc > 1 ? static_cast<int32_t>(std::strtol(argv[1], nullptr, 10)) : 0;
    constexpr int64_t batch = 8;
    std::vector<float> gain = {2.0f, 1.0f, 0.0f, 1.5f, 2.5f, 1.2f, 0.8f, 3.0f};
    std::vector<float> tau = {10.0f, 20.0f, 10.0f, 0.0f, 40.0f, 30.0f, 18.0f, 12.0f};
    std::vector<float> theta = {2.0f, 5.0f, 2.0f, 4.0f, 8.0f, 6.0f, 3.0f, 2.5f};
    std::vector<float> lambda = {4.0f, 10.0f, 4.0f, 8.0f, 24.0f, 12.0f, 6.0f, 5.0f};
    std::vector<float> pid(
        static_cast<size_t>(batch * PID_TUNING_RULE_BATCH_RULE_COUNT * PID_TUNING_RULE_BATCH_PARAM_COUNT), 0.0f);
    std::vector<float> diag(
        static_cast<size_t>(batch * PID_TUNING_RULE_BATCH_RULE_COUNT * PID_TUNING_RULE_BATCH_DIAGNOSTIC_COUNT), 0.0f);

    pid_bench::AclRuntime acl;
    pid_bench::DeviceSelection device(device_id);
    pid_bench::StreamHandle stream_handle("aclrtCreateStream(&stream)");
    const auto stream = stream_handle.get();

    const size_t input_bytes = gain.size() * sizeof(float);
    const size_t pid_bytes = pid.size() * sizeof(float);
    const size_t diag_bytes = diag.size() * sizeof(float);
    const uint64_t workspace_size = aclnnPidTuningRuleBatchGetWorkspaceSize(batch);

    auto buffers = pid_bench::MakeTuningBuffers(input_bytes, pid_bytes, diag_bytes, workspace_size);
    CHECK_ACL(aclrtMemcpy(buffers.gain.get(), input_bytes, gain.data(), input_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(buffers.tau.get(), input_bytes, tau.data(), input_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(buffers.theta.get(), input_bytes, theta.data(), input_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(buffers.lambda.get(), input_bytes, lambda.data(), input_bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    const int32_t ret =
        aclnnPidTuningRuleBatch(
            buffers.gain.get(), buffers.tau.get(), buffers.theta.get(), buffers.lambda.get(), buffers.pid.get(),
            buffers.diag.get(), batch, buffers.workspace.get(), workspace_size, stream);
    if (ret != ACL_SUCCESS) {
        throw std::runtime_error("aclnnPidTuningRuleBatch failed, ret=" + std::to_string(ret));
    }
    CHECK_ACL(aclrtSynchronizeStream(stream));
    CHECK_ACL(aclrtMemcpy(pid.data(), pid_bytes, buffers.pid.get(), pid_bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(diag.data(), diag_bytes, buffers.diag.get(), diag_bytes, ACL_MEMCPY_DEVICE_TO_HOST));

    if (!CheckSmokeResult(pid, diag)) {
        return 1;
    }

    buffers.Close();
    stream_handle.Close("aclrtDestroyStream(stream)");
    device.Close();
    acl.Finalize();
    std::cout << "PidTuningRuleBatch smoke passed." << std::endl;
    return 0;
}
