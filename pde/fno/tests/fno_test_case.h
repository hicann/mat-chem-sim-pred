/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PDE_FNO_TEST_CASE_H
#define PDE_FNO_TEST_CASE_H

#include "../op_host/fno_host.h"
#include "../../pde_common/pde_acl_test.h"

namespace pde {

struct FnoTest {
    static constexpr int32_t batchSize = 1, gridDim = 8;
    static constexpr int32_t inChannels = 1, hiddenChannels = 2, outChannels = 1, modes = 2;
    static constexpr size_t totalWeights = (inChannels + 1) * hiddenChannels +
        static_cast<size_t>(modes) * hiddenChannels * hiddenChannels * 2 + (hiddenChannels + 1) * outChannels;
    const std::vector<float> input = std::vector<float>(batchSize * gridDim * inChannels, 1.0f);
    const std::vector<float> weights = std::vector<float>(totalWeights, 0.0f);
    std::vector<float> output = std::vector<float>(batchSize * gridDim * outChannels, 0.0f);

    bool Run()
    {
        const auto wsSize = aclnnFNOForwardGetWorkspaceSize(
            batchSize, gridDim, inChannels, outChannels, hiddenChannels, modes);
        return RunAclTest(
            {&input, &weights}, {CopyTestOutput(output)}, wsSize, [&](const AclTestRun& run) {
                return aclnnFNOForward(run.inputs[0], run.inputs[1], run.outputs[0], batchSize,
                                       gridDim, inChannels, outChannels, hiddenChannels, modes,
                                       run.workspace, wsSize, run.stream);
            });
    }
};

}  // namespace pde

#endif
