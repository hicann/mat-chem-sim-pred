/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_BATCH_ROLLOUT_ACL_TEST_H_
#define PID_BATCH_ROLLOUT_ACL_TEST_H_

#include <cstdint>
#include <vector>

#include "pid_acl_bench_utils.h"

namespace pid_rollout {

enum class Plant { Fopdt, Ipdt, Sopdt };

constexpr int64_t kResultCount = 8;
using WorkspaceFn = uint64_t (*)(int64_t batch, int64_t candidates, int64_t sim_steps, int64_t candidate_tile);

struct ClosedLoopCase {
    std::vector<float> a1;
    std::vector<float> a2;
    std::vector<float> b;
    std::vector<int32_t> delay;
    std::vector<float> y0;
    std::vector<float> sp;
    std::vector<float> kp;
    std::vector<float> ki;
    std::vector<float> kd;
    int64_t batch = 0;
    int64_t candidates = 0;
    int64_t sim_steps = 0;
    int64_t candidate_tile = 64;
    float sample_interval = 1.0f;
    float settle_band = 0.02f;
    float overshoot_weight = 50.0f;
    float settling_weight = 0.02f;
    float control_weight = 0.001f;
};

struct RolloutOutput {
    explicit RolloutOutput(int64_t batch, int32_t initial_idx = 0)
        : best_result(static_cast<size_t>(batch * kResultCount), 0.0f),
          best_idx(static_cast<size_t>(batch), initial_idx)
    {}

    std::vector<float> best_result;
    std::vector<int32_t> best_idx;
};

struct DeviceRollout {
    DeviceRollout(const ClosedLoopCase& data, const RolloutOutput& output, WorkspaceFn get_workspace)
        : a1(data.a1.empty() ? pid_bench::DeviceBuffer{} : pid_bench::AllocateDevice(data.a1.size() * sizeof(float))),
          a2(data.a2.empty() ? pid_bench::DeviceBuffer{} : pid_bench::AllocateDevice(data.a2.size() * sizeof(float))),
          b(pid_bench::AllocateDevice(data.b.size() * sizeof(float))),
          delay(pid_bench::AllocateDevice(data.delay.size() * sizeof(int32_t))),
          y0(pid_bench::AllocateDevice(data.y0.size() * sizeof(float))),
          sp(pid_bench::AllocateDevice(data.sp.size() * sizeof(float))),
          kp(pid_bench::AllocateDevice(data.kp.size() * sizeof(float))),
          ki(pid_bench::AllocateDevice(data.ki.size() * sizeof(float))),
          kd(pid_bench::AllocateDevice(data.kd.size() * sizeof(float))),
          best_result(pid_bench::AllocateDevice(output.best_result.size() * sizeof(float))),
          best_idx(pid_bench::AllocateDevice(output.best_idx.size() * sizeof(int32_t))),
          workspace_size(get_workspace(data.batch, data.candidates, data.sim_steps, data.candidate_tile)),
          workspace(pid_bench::AllocateDevice(workspace_size))
    {}

    void CopyInputs(const ClosedLoopCase& data) const
    {
        if (a1) {
            pid_bench::CopyToDevice(a1.get(), data.a1);
        }
        if (a2) {
            pid_bench::CopyToDevice(a2.get(), data.a2);
        }
        pid_bench::CopyToDevice(b.get(), data.b);
        pid_bench::CopyToDevice(delay.get(), data.delay);
        pid_bench::CopyToDevice(y0.get(), data.y0);
        pid_bench::CopyToDevice(sp.get(), data.sp);
        pid_bench::CopyToDevice(kp.get(), data.kp);
        pid_bench::CopyToDevice(ki.get(), data.ki);
        pid_bench::CopyToDevice(kd.get(), data.kd);
    }

    void CopyOutputs(RolloutOutput& output) const
    {
        pid_bench::CopyFromDevice(output.best_result, best_result.get());
        pid_bench::CopyFromDevice(output.best_idx, best_idx.get());
    }

    template <typename Launch, typename... Coefficients>
    int32_t LaunchWith(const ClosedLoopCase& data, aclrtStream stream, Launch launch, Coefficients... coefficients) const
    {
        return launch(coefficients..., b.get(), delay.get(), y0.get(), sp.get(), kp.get(), ki.get(), kd.get(),
                      best_result.get(), best_idx.get(), data.batch, data.candidates, data.sim_steps, data.candidate_tile,
                      data.sample_interval, data.settle_band, data.overshoot_weight, data.settling_weight,
                      data.control_weight, workspace.get(), workspace_size, stream);
    }

    template <Plant plant, typename Launch>
    void Run(const ClosedLoopCase& data, aclrtStream stream, Launch launch) const
    {
        int32_t ret;
        if constexpr (plant == Plant::Fopdt) {
            ret = LaunchWith(data, stream, launch, a1.get());
        } else if constexpr (plant == Plant::Sopdt) {
            ret = LaunchWith(data, stream, launch, a1.get(), a2.get());
        } else {
            ret = LaunchWith(data, stream, launch);
        }
        pid_bench::CheckAcl(static_cast<aclError>(ret), "static_cast<aclError>(ret)");
    }

    pid_bench::DeviceBuffer a1;
    pid_bench::DeviceBuffer a2;
    pid_bench::DeviceBuffer b;
    pid_bench::DeviceBuffer delay;
    pid_bench::DeviceBuffer y0;
    pid_bench::DeviceBuffer sp;
    pid_bench::DeviceBuffer kp;
    pid_bench::DeviceBuffer ki;
    pid_bench::DeviceBuffer kd;
    pid_bench::DeviceBuffer best_result;
    pid_bench::DeviceBuffer best_idx;
    uint64_t workspace_size;
    pid_bench::DeviceBuffer workspace;
};

}  // namespace pid_rollout

#endif  // PID_BATCH_ROLLOUT_ACL_TEST_H_
