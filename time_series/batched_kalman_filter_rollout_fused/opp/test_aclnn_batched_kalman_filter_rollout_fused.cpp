/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_batched_kalman_filter_rollout_fused.h"
#include "../../../common/inc/opp_smoke.h"

static void Test(opp_smoke::Session& s)
{
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    auto* z = s.Tensor<float>({1, 2, 1}, {3, 0});
    auto* u = s.Tensor<float>({1, 2, 1}, {1, -1});
    auto* x0 = s.Tensor<float>({1, 1}, {0});
    auto* p0 = s.Tensor<float>({1, 1, 1}, {1});
    auto* f = s.Tensor<float>({1, 1}, {1});
    auto* b = s.Tensor<float>({1, 1}, {1});
    auto* h = s.Tensor<float>({1, 1}, {1});
    auto* q = s.Tensor<float>({1, 1}, {0});
    auto* r = s.Tensor<float>({1, 1}, {1});
    auto* state = s.Tensor<float>({1, 2, 1});
    auto* covariance = s.Tensor<float>({1, 2, 1, 1});
    opp_smoke::Check(aclnnBatchedKalmanFilterRolloutFusedGetWorkspaceSize(
        z, u, x0, p0, f, b, h, q, r, 1, 2, 1, 1, 1, state, covariance, &bytes, &executor),
        "aclnnBatchedKalmanFilterRolloutFusedGetWorkspaceSize");
    s.Execute(aclnnBatchedKalmanFilterRolloutFused, bytes, executor);
    // Scalar information filter: each observation adds 1 / (R + epsilon) to precision.
    constexpr double noise = 1.0 + 1e-6;
    constexpr double p1 = noise / (noise + 1.0), p2 = noise / (noise + 2.0);
    constexpr double x1 = 1.0 + 2.0 / (noise + 1.0), x2 = (x1 - 1.0) * p2 / p1;
    s.Expect<float>(state, {static_cast<float>(x1), static_cast<float>(x2)}, 2e-6);
    s.Expect<float>(covariance, {static_cast<float>(p1), static_cast<float>(p2)}, 2e-6);
}

int main()
{
    return opp_smoke::Run(Test);
}
