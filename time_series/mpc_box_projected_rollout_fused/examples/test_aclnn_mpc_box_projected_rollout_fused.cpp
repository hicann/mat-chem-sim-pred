/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <charconv>
#include <cstdint>
#include <cstring>
#include "aclnn_mpc_box_projected_rollout_fused.h"
#include "../../common/aclnn_example_utils.h"

namespace {
bool Run(aclrtStream stream)
{
    using timeseries_examples::DeviceBuffer;
    using timeseries_examples::Tensor;
    // Scalar A=B=Q=R=1, initial state 2 and refs [0,1] give gradients [2,1].
    const std::vector<float> values[] = {{2}, {0, 0}, {1}, {1}, {0, 1}, {1}, {1}, {-0.375F}, {1}, {0, 0}, {0}};
    DeviceBuffer buffers[11];
    for (size_t i = 0; i < 11; ++i) {
        if (!buffers[i].CopyFrom(values[i])) {
            return false;
        }
    }
    Tensor x({1, 1}, ACL_FLOAT, buffers[0].Get()), u({1, 2, 1}, ACL_FLOAT, buffers[1].Get());
    Tensor a({1, 1, 1}, ACL_FLOAT, buffers[2].Get()), b({1, 1, 1}, ACL_FLOAT, buffers[3].Get());
    Tensor target({1, 2, 1}, ACL_FLOAT, buffers[4].Get());
    Tensor q({1}, ACL_FLOAT, buffers[5].Get()), r({1}, ACL_FLOAT, buffers[6].Get());
    Tensor low({1}, ACL_FLOAT, buffers[7].Get()), high({1}, ACL_FLOAT, buffers[8].Get());
    Tensor out({1, 2, 1}, ACL_FLOAT, buffers[9].Get()), cmd({1, 1}, ACL_FLOAT, buffers[10].Get());
    for (const auto* tensor : {&x, &u, &a, &b, &target, &q, &r, &low, &high, &out, &cmd}) {
        if (!tensor->IsValid()) {
            return false;
        }
    }
    uint64_t size = 0;
    aclOpExecutor* executor = nullptr;
    auto status = aclnnMpcBoxProjectedRolloutFusedGetWorkspaceSize(
        x.Get(), u.Get(), a.Get(), b.Get(), target.Get(), q.Get(), r.Get(), low.Get(), high.Get(),
        1, 0.25F, out.Get(), cmd.Get(), &size, &executor);
    DeviceBuffer workspace;
    if (status != 0 || executor == nullptr || !workspace.Allocate(size)) {
        std::cerr << "MPC preparation failed, status=" << status << '\n';
        return false;
    }
    status = aclnnMpcBoxProjectedRolloutFused(workspace.Get(), size, executor, stream);
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
        for (auto& buffer : buffers) {
            buffer.Detach(); // Keep in-flight allocations until device reset.
        }
        workspace.Detach();
        return false;
    }
    std::vector<float> plan(2), first(1);
    return status == 0 && buffers[9].CopyTo(plan) && buffers[10].CopyTo(first) &&
           plan[0] == -0.375F && plan[1] == -0.25F && first[0] == plan[0];
}
} // namespace

int main(int argc, char** argv)
{
    int32_t device = 0;
    if (argc > 1) {
        const char* end = argv[1] + std::strlen(argv[1]);
        const auto parsed = std::from_chars(argv[1], end, device);
        if (argc != 2 || argv[1][0] == '-' || parsed.ec != std::errc{} || parsed.ptr != end) {
            std::cerr << "Expected a nonnegative logical device ID\n";
            return 1;
        }
    }
    if (aclInit(nullptr) != ACL_SUCCESS) {
        return 1;
    }
    bool ok = aclrtSetDevice(device) == ACL_SUCCESS;
    if (ok) {
        aclrtStream stream = nullptr;
        ok = aclrtCreateStream(&stream) == ACL_SUCCESS;
        if (ok) {
            ok = Run(stream);
            ok = aclrtDestroyStream(stream) == ACL_SUCCESS && ok;
        }
        ok = aclrtResetDevice(device) == ACL_SUCCESS && ok;
    }
    ok = aclFinalize() == ACL_SUCCESS && ok;
    std::cout << (ok ? "MPC ACLNN passed\n" : "MPC ACLNN failed\n");
    return ok ? 0 : 1;
}
