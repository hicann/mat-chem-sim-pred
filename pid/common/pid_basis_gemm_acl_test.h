/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_BASIS_GEMM_ACL_TEST_H_
#define PID_BASIS_GEMM_ACL_TEST_H_

#include <cstdint>
#include <vector>

#include "pid_acl_bench_utils.h"

namespace pid_basis_gemm {

using GetWorkspaceSizeFn = uint64_t (*)(int64_t batch, int64_t candidates);
using LaunchFn = int32_t (*)(
    void* dot, void* basis_norm, void* y_energy, void* best_sse, void* best_k, void* best_idx, int64_t batch,
    int64_t candidates, void* workspace, uint64_t workspace_size, void* stream);

struct FitOutput {
    explicit FitOutput(int64_t batch)
        : best_sse(static_cast<size_t>(batch), 0.0f), best_k(static_cast<size_t>(batch), 0.0f),
          best_idx(static_cast<size_t>(batch), 0)
    {}

    std::vector<float> best_sse;
    std::vector<float> best_k;
    std::vector<int32_t> best_idx;
};

struct BasisDeviceBuffers {
    BasisDeviceBuffers(size_t dot_count, size_t norm_count, size_t energy_count, const FitOutput& output,
                       uint64_t workspace_bytes)
        : dot(pid_bench::AllocateDevice(dot_count * sizeof(float))),
          norm(pid_bench::AllocateDevice(norm_count * sizeof(float))),
          energy(pid_bench::AllocateDevice(energy_count * sizeof(float))),
          sse(pid_bench::AllocateDevice(output.best_sse.size() * sizeof(float))),
          gain(pid_bench::AllocateDevice(output.best_k.size() * sizeof(float))),
          index(pid_bench::AllocateDevice(output.best_idx.size() * sizeof(int32_t))),
          workspace(pid_bench::AllocateDevice(workspace_bytes)), workspace_size(workspace_bytes)
    {}

    void CopyInputs(const std::vector<float>& basis_norm, const std::vector<float>& y_energy) const
    {
        pid_bench::CopyToDevice(norm.get(), basis_norm);
        pid_bench::CopyToDevice(energy.get(), y_energy);
    }

    void CopyOutput(FitOutput& output) const
    {
        pid_bench::CopyFromDevice(output.best_sse, sse.get());
        pid_bench::CopyFromDevice(output.best_k, gain.get());
        pid_bench::CopyFromDevice(output.best_idx, index.get());
    }

    int32_t Launch(LaunchFn launch, int64_t batch, int64_t candidates, aclrtStream stream) const
    {
        return launch(dot.get(), norm.get(), energy.get(), sse.get(), gain.get(), index.get(), batch, candidates,
                      workspace.get(), workspace_size, stream);
    }

    pid_bench::DeviceBuffer dot;
    pid_bench::DeviceBuffer norm;
    pid_bench::DeviceBuffer energy;
    pid_bench::DeviceBuffer sse;
    pid_bench::DeviceBuffer gain;
    pid_bench::DeviceBuffer index;
    pid_bench::DeviceBuffer workspace;
    uint64_t workspace_size;
};

}  // namespace pid_basis_gemm

#endif  // PID_BASIS_GEMM_ACL_TEST_H_
