/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PDE_DEEPONET_TEST_CASE_H
#define PDE_DEEPONET_TEST_CASE_H

#include "../op_host/deeponet_host.h"
#include "../../pde_common/pde_acl_test.h"

namespace pde {

struct DeepOnetTest {
    explicit DeepOnetTest(float trunkInputValue) : trunkInput(querySize * trunkDim, trunkInputValue) {}

    static constexpr int32_t batchSize = 2, branchDim = 4, trunkDim = 2;
    static constexpr int32_t latentDim = 8, querySize = 3;
    const std::vector<float> branchInput = std::vector<float>(batchSize * branchDim, 1.0f);
    const std::vector<float> trunkInput;
    const std::vector<float> branchWeights = std::vector<float>((branchDim + 1) * latentDim, 0.1f);
    const std::vector<float> trunkWeights = std::vector<float>((trunkDim + 1) * latentDim, 0.1f);
    std::vector<float> output = std::vector<float>(batchSize * querySize, 0.0f);

    bool Run()
    {
        const auto wsSize = aclnnDeepOnetForwardGetWorkspaceSize(
            batchSize, branchDim, trunkDim, latentDim, querySize);
        return RunAclTest(
            {&branchInput, &trunkInput, &branchWeights, &trunkWeights}, {CopyTestOutput(output)}, wsSize,
            [&](const AclTestRun& run) {
                return aclnnDeepOnetForward(run.inputs[0], run.inputs[1], run.inputs[2], run.inputs[3],
                                            run.outputs[0], batchSize, branchDim, trunkDim, latentDim,
                                            querySize, run.workspace, wsSize, run.stream);
            });
    }
};

}  // namespace pde

#endif
