/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PDE_PINN_TEST_CASE_H
#define PDE_PINN_TEST_CASE_H

#include "../op_host/pinn_host.h"
#include "../../pde_common/pde_acl_test.h"

#include <cstdlib>

namespace pde {

struct PinnTestShape {
    int32_t batchSize;
    int32_t inputDim;
    int32_t hiddenDim;
    int32_t outputDim;
    int32_t numLayers;
    int32_t activationType;

    size_t WeightCount() const
    {
        size_t total = 0;
        size_t in = inputDim;
        for (int32_t layer = 0; layer < numLayers; ++layer) {
            const size_t out = (layer == numLayers - 1) ? outputDim : hiddenDim;
            total += in * out + out;
            in = out;
        }
        return total;
    }
};

inline void FillPinnTestInput(std::vector<float>& values)
{
    for (auto& value : values) {
        value = (std::rand() % 100) / 100.0f - 0.5f;
    }
}

inline bool RunPinnTest(const PinnTestShape& shape, const std::vector<float>& input,
                        const std::vector<float>& weights, std::vector<float>& output, TestOutput gradient)
{
    const auto wsSize = aclnnPinnFCGetWorkspaceSize(shape.batchSize, shape.inputDim, shape.hiddenDim,
                                                   shape.outputDim, shape.numLayers);
    return RunAclTest(
        {&input, &weights}, {CopyTestOutput(output), gradient}, wsSize, [&](const AclTestRun& run) {
            return aclnnPinnFC(run.inputs[0], run.inputs[1], run.outputs[0], run.outputs[1],
                               shape.batchSize, shape.inputDim, shape.hiddenDim, shape.outputDim,
                               shape.numLayers, shape.activationType, run.workspace, wsSize, run.stream);
        });
}

}  // namespace pde

#endif
