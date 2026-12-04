/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../pinn_test_case.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

static float Tanh(float x) { return tanhf(x); }
static float TanhDeriv(float x) { float t = tanhf(x); return 1.0f - t * t; }

static void PropagateCpuGradient(const float* weights, const float pre[][256], const int32_t* dims,
                                 const int32_t* wOffsets, int32_t numLayers, float* grad)
{
    for (int l = numLayers - 1; l >= 0; l--) {
        int inD = dims[l], outD = dims[l+1], wOff = wOffsets[l];
        float delta[256];
        for (int j = 0; j < outD; j++)
            delta[j] = grad[l+1] * TanhDeriv(pre[l][j]);

        for (int k = 0; k < inD; k++) {
            float sum = 0;
            for (int j = 0; j < outD; j++)
                sum += weights[wOff + j * inD + k] * delta[j];
            grad[l] = sum;
        }
    }
}

void CpuFCWithGrad(const float* input, const float* weights, float* output, float* gradient,
                    int32_t batchSize, int32_t inputDim,
                    int32_t hiddenDim, int32_t outputDim, int32_t numLayers) {
    int32_t dims[8], wOffsets[8];
    dims[0] = inputDim;
    for (int l = 1; l < numLayers; l++) dims[l] = hiddenDim;
    dims[numLayers] = outputDim;
    wOffsets[0] = 0;
    for (int l = 0; l < numLayers; l++)
        wOffsets[l+1] = wOffsets[l] + dims[l] * dims[l+1] + dims[l+1];

    for (int b = 0; b < batchSize; b++) {
        float actv[8][256], pre[8][256];
        for (int d = 0; d < inputDim; d++) actv[0][d] = input[b * inputDim + d];

        for (int l = 0; l < numLayers; l++) {
            int inD = dims[l], outD = dims[l+1], wOff = wOffsets[l];
            for (int j = 0; j < outD; j++) {
                float sum = 0;
                for (int k = 0; k < inD; k++)
                    sum += actv[l][k] * weights[wOff + j * inD + k];
                float bias = weights[wOff + inD * outD + j];
                pre[l][j] = sum + bias;
                actv[l+1][j] = Tanh(sum + bias);
            }
        }

        for (int o = 0; o < outputDim; o++)
            output[b * outputDim + o] = actv[numLayers][o];

        for (int o = 0; o < outputDim; o++) {
            float grad[256];
            for (int d = 0; d < outputDim; d++)
                grad[numLayers] = (d == o) ? 1.0f : 0.0f;

            PropagateCpuGradient(weights, pre, dims, wOffsets, numLayers, grad);

            for (int d = 0; d < inputDim; d++)
                gradient[(b * outputDim + o) * inputDim + d] = grad[0];
        }
    }
}

int TestSmallScale() {
    const pde::PinnTestShape shape{8, 3, 16, 1, 2, 0};
    std::vector<float> hInput(static_cast<size_t>(shape.batchSize) * shape.inputDim);
    std::vector<float> hWeights(shape.WeightCount());
    std::vector<float> hOutput(static_cast<size_t>(shape.batchSize) * shape.outputDim);
    std::vector<float> hGradient(hOutput.size() * shape.inputDim);
    pde::FillPinnTestInput(hInput);
    pde::FillPinnTestInput(hWeights);

    CpuFCWithGrad(hInput.data(), hWeights.data(), hOutput.data(), hGradient.data(),
                   shape.batchSize, shape.inputDim, shape.hiddenDim, shape.outputDim, shape.numLayers);

    std::vector<float> npuOutput(hOutput.size());
    std::vector<float> npuGradient(hGradient.size());
    const pde::TestOutput gradient = pde::CopyTestOutput(npuGradient);
    if (!pde::RunPinnTest(shape, hInput, hWeights, npuOutput, gradient)) {
        return 1;
    }

    float maxErr = 0;
    for (size_t i = 0; i < hOutput.size(); ++i)
        maxErr = std::max(maxErr, std::abs(npuOutput[i] - hOutput[i]));

    float maxGradErr = 0;
    for (size_t i = 0; i < hGradient.size(); ++i)
        maxGradErr = std::max(maxGradErr, std::abs(npuGradient[i] - hGradient[i]));

    std::cout << "PINN UT: output max err = " << maxErr
              << ", gradient max err = " << maxGradErr << std::endl;
    std::cout << (maxErr < 1e-3 && maxGradErr < 1e-3 ? "PASSED" : "FAILED") << std::endl;
    return 0;
}

int main() {
    return TestSmallScale();
}
