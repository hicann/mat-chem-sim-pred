/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_BATCH_ROLLOUT_ACL_SMOKE_H_
#define PID_BATCH_ROLLOUT_ACL_SMOKE_H_

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <iostream>

#include "pid_batch_rollout_acl_test.h"

namespace pid_rollout {

template <Plant plant>
ClosedLoopCase MakeSmokeCase(int argc, char** argv)
{
    ClosedLoopCase data;
    data.batch = 1;
    data.sim_steps = argc > 2 ? std::atoll(argv[2]) : 64;
    data.candidates = argc > 3 ? std::atoll(argv[3]) : 3;
    data.candidate_tile = argc > 4 ? std::atoll(argv[4]) : 2;
    data.settle_band = 0.05f;
    if constexpr (plant == Plant::Sopdt) {
        data.a1 = {1.7f};
        data.a2 = {-0.72f};
        data.b = {0.02f};
    } else {
        if constexpr (plant == Plant::Fopdt) {
            data.a1 = {0.92f};
        }
        data.b = {0.08f};
    }
    data.delay = {2};
    data.y0 = {0.0f};
    data.sp = {1.0f};
    data.kp.resize(static_cast<size_t>(data.candidates));
    data.ki.resize(static_cast<size_t>(data.candidates));
    data.kd.resize(static_cast<size_t>(data.candidates), 0.0f);
    for (int64_t i = 0; i < data.candidates; ++i) {
        const float ratio = static_cast<float>(i) / static_cast<float>(std::max<int64_t>(1, data.candidates - 1));
        data.kp[static_cast<size_t>(i)] = 0.05f + 0.75f * ratio;
        data.ki[static_cast<size_t>(i)] = 0.08f * ratio;
    }
    return data;
}

template <Plant plant, typename Launch>
int RunSmoke(int argc, char** argv, const char* op_name, WorkspaceFn get_workspace, Launch launch)
{
    const int device_id = argc > 1 ? std::atoi(argv[1]) : 0;
    const auto data = MakeSmokeCase<plant>(argc, argv);
    RolloutOutput output(data.batch, -1);
    try {
        pid_bench::AclSession acl(device_id);
        const DeviceRollout device(data, output, get_workspace);
        device.CopyInputs(data);
        device.Run<plant>(data, acl.stream(), launch);
        pid_bench::CheckAcl(aclrtSynchronizeStream(acl.stream()), "aclrtSynchronizeStream(stream)");
        device.CopyOutputs(output);
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << std::endl;
        return 1;
    }

    const auto& indices = output.best_idx;
    const auto& result = output.best_result;
    const bool passed = indices[0] > 0 && std::isfinite(result[0]) && result[0] > 0.0f &&
                        result[4] > 0.0f && result[5] > 0.0f;
    std::cout << op_name << " smoke best_idx=" << indices[0] << " best_score=" << result[0]
              << " best_kp=" << result[1] << " best_ki=" << result[2] << " best_iae=" << result[4]
              << " best_settling=" << result[7] << std::endl;
    std::cout << (passed ? "PASSED" : "FAILED") << std::endl;
    return passed ? 0 : 2;
}

}  // namespace pid_rollout

#endif  // PID_BATCH_ROLLOUT_ACL_SMOKE_H_
