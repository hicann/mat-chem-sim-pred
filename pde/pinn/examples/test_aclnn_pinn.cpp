/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../tests/pinn_test_case.h"

#include <cmath>
#include <iostream>
#include <vector>

static float Relu(float x) { return x > 0 ? x : 0; }
static float Tanh(float x) { return tanhf(x); }

void CpuFCForward(const float* input, const float* weights, float* output,
                   int32_t batchSize, int32_t inputDim,
                   int32_t hiddenDim, int32_t outputDim, int32_t numLayers,
                   int32_t activationType) {
    auto act = activationType == 0 ? Tanh : Relu;
    int32_t dims[8];
    dims[0] = inputDim;
    for (int l = 1; l < numLayers; l++) dims[l] = hiddenDim;
    dims[numLayers] = outputDim;

    int32_t wOffsets[8];
    wOffsets[0] = 0;
    for (int l = 0; l < numLayers; l++) {
        wOffsets[l+1] = wOffsets[l] + dims[l] * dims[l+1] + dims[l+1];
    }

    for (int b = 0; b < batchSize; b++) {
        float actv[8][256];
        for (int d = 0; d < inputDim; d++) actv[0][d] = input[b * inputDim + d];

        for (int l = 0; l < numLayers; l++) {
            int inD = dims[l], outD = dims[l+1];
            int wOff = wOffsets[l];
            for (int j = 0; j < outD; j++) {
                float sum = 0;
                for (int k = 0; k < inD; k++)
                    sum += actv[l][k] * weights[wOff + j * inD + k];
                float bias = weights[wOff + inD * outD + j];
                actv[l+1][j] = act(sum + bias);
            }
        }

        for (int o = 0; o < outputDim; o++)
            output[b * outputDim + o] = actv[numLayers][o];
    }
}

int main() {
    const pde::PinnTestShape shape{16, 3, 64, 1, 3, 0};
    std::vector<float> hInput(static_cast<size_t>(shape.batchSize) * shape.inputDim);
    std::vector<float> hWeights(shape.WeightCount());
    std::vector<float> hOutput(static_cast<size_t>(shape.batchSize) * shape.outputDim);
    std::vector<float> hGradient(hOutput.size() * shape.inputDim);
    pde::FillPinnTestInput(hInput);
    pde::FillPinnTestInput(hWeights);

    CpuFCForward(hInput.data(), hWeights.data(), hOutput.data(),
                   shape.batchSize, shape.inputDim, shape.hiddenDim, shape.outputDim, shape.numLayers, shape.activationType);

    std::vector<float> npuOutput(hOutput.size());
    const pde::TestOutput gradient = {hGradient.size() * sizeof(float), nullptr};
    if (!pde::RunPinnTest(shape, hInput, hWeights, npuOutput, gradient)) {
        return 1;
    }

    float maxErr = 0;
    for (size_t i = 0; i < hOutput.size(); ++i) {
        float err = std::abs(npuOutput[i] - hOutput[i]);
        if (err > maxErr) maxErr = err;
    }

    std::cout << "PINN FC test: max error = " << maxErr << std::endl;
    std::cout << (maxErr < 1e-4 ? "PASSED" : "FAILED") << std::endl;

    return 0;
}
