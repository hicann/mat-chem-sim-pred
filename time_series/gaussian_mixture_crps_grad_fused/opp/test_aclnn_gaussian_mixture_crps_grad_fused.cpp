/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "acl/acl.h"
#include "aclnn_gaussian_mixture_crps_grad_fused.h"
#include "../../../common/inc/opp_smoke.h"

namespace {
void Test(opp_smoke::Session& s)
{
    auto* yTarget = s.Tensor<float>({1}, {1});
    auto* weights = s.Tensor<float>({1, 2}, {0.25F, 0.75F});
    auto* means = s.Tensor<float>({1, 2}, {1, 2});
    auto* stds = s.Tensor<float>({1, 2}, {1, 0.5F});
    auto* crpsOut = s.Tensor<float>({1});
    auto* gradWeightOut = s.Tensor<float>({1, 2});
    auto* gradMeanOut = s.Tensor<float>({1, 2});
    auto* gradStdOut = s.Tensor<float>({1, 2});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnGaussianMixtureCrpsGradFusedGetWorkspaceSize(
        yTarget, weights, means, stds, 1, 2, 0.01F, crpsOut, gradWeightOut, gradMeanOut, gradStdOut, &bytes,
        &executor), "GetWorkspaceSize");
    s.Execute(aclnnGaussianMixtureCrpsGradFused, bytes, executor);

    // Golden values from the independent NumPy reference in reference/reference.py.
    s.Expect<float>(crpsOut, {0.531860173F}, 5e-5);
    s.Expect<float>(gradWeightOut, {-0.40436551F, 0.278630078F}, 5e-5);
    s.Expect<float>(gradMeanOut, {0.117919996F, 0.59795481F}, 5e-5);
    s.Expect<float>(gradStdOut, {0.0745142326F, -0.281217724F}, 5e-5);
}
} // namespace

int main() { return opp_smoke::Run(Test); }
