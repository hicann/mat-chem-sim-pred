/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_COMMON_PID_TUNING_ACL_SAMPLE_H
#define PID_COMMON_PID_TUNING_ACL_SAMPLE_H

#include <utility>

#include "pid_acl_bench_utils.h"

namespace pid_bench {

struct TuningBuffers {
    DeviceBuffer gain;
    DeviceBuffer tau;
    DeviceBuffer theta;
    DeviceBuffer lambda;
    DeviceBuffer pid;
    DeviceBuffer diag;
    DeviceBuffer workspace;

    void Close()
    {
        CheckAcl(aclrtFree(workspace.release()), "aclrtFree(workspace)");
        CheckAcl(aclrtFree(diag.release()), "aclrtFree(d_diag)");
        CheckAcl(aclrtFree(pid.release()), "aclrtFree(d_pid)");
        CheckAcl(aclrtFree(lambda.release()), "aclrtFree(d_lambda)");
        CheckAcl(aclrtFree(theta.release()), "aclrtFree(d_theta)");
        CheckAcl(aclrtFree(tau.release()), "aclrtFree(d_tau)");
        CheckAcl(aclrtFree(gain.release()), "aclrtFree(d_gain)");
    }
};

inline TuningBuffers MakeTuningBuffers(size_t input_bytes, size_t pid_bytes, size_t diag_bytes, size_t workspace_size)
{
    auto d_gain = AllocateDevice(
        input_bytes, "aclrtMalloc(&d_gain, input_bytes, ACL_MEM_MALLOC_HUGE_FIRST)");
    auto d_tau = AllocateDevice(
        input_bytes, "aclrtMalloc(&d_tau, input_bytes, ACL_MEM_MALLOC_HUGE_FIRST)");
    auto d_theta = AllocateDevice(
        input_bytes, "aclrtMalloc(&d_theta, input_bytes, ACL_MEM_MALLOC_HUGE_FIRST)");
    auto d_lambda = AllocateDevice(
        input_bytes, "aclrtMalloc(&d_lambda, input_bytes, ACL_MEM_MALLOC_HUGE_FIRST)");
    auto d_pid = AllocateDevice(
        pid_bytes, "aclrtMalloc(&d_pid, pid_bytes, ACL_MEM_MALLOC_HUGE_FIRST)");
    auto d_diag = AllocateDevice(
        diag_bytes, "aclrtMalloc(&d_diag, diag_bytes, ACL_MEM_MALLOC_HUGE_FIRST)");
    auto workspace = AllocateDevice(
        workspace_size, "aclrtMalloc(&workspace, workspace_size, ACL_MEM_MALLOC_HUGE_FIRST)");
    return {std::move(d_gain), std::move(d_tau), std::move(d_theta), std::move(d_lambda), std::move(d_pid),
            std::move(d_diag), std::move(workspace)};
}

}  // namespace pid_bench

#endif  // PID_COMMON_PID_TUNING_ACL_SAMPLE_H
