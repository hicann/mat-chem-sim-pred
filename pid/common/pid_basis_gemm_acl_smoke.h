/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_BASIS_GEMM_ACL_SMOKE_H_
#define PID_BASIS_GEMM_ACL_SMOKE_H_

#include <cmath>
#include <cstdlib>
#include <exception>
#include <iostream>

#include "pid_basis_gemm_acl_test.h"

namespace pid_basis_gemm {

inline int CheckSmokeOutput(const char* op_name, const FitOutput& output, bool launch_passed)
{
    const std::vector<float> expected_sse = {1.0f, 12.0f};
    const std::vector<float> expected_k = {1.5f, 2.0f};
    const std::vector<int32_t> expected_idx = {2, 1};
    bool passed = launch_passed;
    for (size_t i = 0; i < expected_idx.size(); ++i) {
        passed = passed && std::fabs(output.best_sse[i] - expected_sse[i]) < 1.0e-5f;
        passed = passed && std::fabs(output.best_k[i] - expected_k[i]) < 1.0e-5f;
        passed = passed && output.best_idx[i] == expected_idx[i];
    }
    std::cout << op_name << " smoke best_sse=[" << output.best_sse[0] << ", " << output.best_sse[1]
              << "] best_k=[" << output.best_k[0] << ", " << output.best_k[1] << "] best_idx=["
              << output.best_idx[0] << ", " << output.best_idx[1] << "]" << std::endl;
    std::cout << (passed ? "PASSED" : "FAILED") << std::endl;
    return passed ? 0 : 2;
}

template <typename T>
void CopySmokeInput(void* dst, const std::vector<T>& src, aclrtStream stream)
{
    const size_t bytes = src.size() * sizeof(T);
    pid_bench::CheckAcl(aclrtMemcpyAsync(dst, bytes, src.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream),
                       "aclrtMemcpyAsync");
}

inline int RunAclSmoke(int argc, char** argv, const char* op_name, GetWorkspaceSizeFn get_workspace_size, LaunchFn launch)
{
    const int device_id = argc > 1 ? std::atoi(argv[1]) : 0;
    const int64_t batch = 2;
    const int64_t candidates = 4;
    const std::vector<float> dot = {1.0f, 3.0f, 6.0f, 2.0f, 1.0f, 4.0f, 2.0f, 8.0f};
    const std::vector<float> basis_norm = {1.0f, 2.0f, 4.0f, 8.0f};
    const std::vector<float> y_energy = {10.0f, 20.0f};
    FitOutput output(batch);

    try {
        pid_bench::AclSession acl(device_id);
        const BasisDeviceBuffers buffers(dot.size(), basis_norm.size(), y_energy.size(), output,
                                         get_workspace_size(batch, candidates));
        CopySmokeInput(buffers.dot.get(), dot, acl.stream());
        CopySmokeInput(buffers.norm.get(), basis_norm, acl.stream());
        CopySmokeInput(buffers.energy.get(), y_energy, acl.stream());
        const int32_t ret = buffers.Launch(launch, batch, candidates, acl.stream());
        pid_bench::CheckAcl(aclrtSynchronizeStream(acl.stream()), "aclrtSynchronizeStream(stream)");
        buffers.CopyOutput(output);
        return CheckSmokeOutput(op_name, output, ret == ACL_SUCCESS);
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << std::endl;
        return 1;
    }
}

}  // namespace pid_basis_gemm

#endif  // PID_BASIS_GEMM_ACL_SMOKE_H_
