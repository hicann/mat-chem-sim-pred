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
#include "aclnn_quantile_huber_monotonic_rearrange_grad_fused.h"
#include "../../../common/inc/opp_smoke.h"

namespace {
void Test(opp_smoke::Session& s)
{
    auto* rawQuantiles = s.Tensor<float>({2, 2}, {4, 2, 1, 3});
    auto* targets = s.Tensor<float>({2}, {2, 2.5F});
    auto* quantileLevels = s.Tensor<float>({2}, {0.25F, 0.75F});
    auto* rearrangedOut = s.Tensor<float>({2, 2});
    auto* gradRawOut = s.Tensor<float>({2, 2});
    auto* rowLossOut = s.Tensor<float>({2});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnQuantileHuberMonotonicRearrangeGradFusedGetWorkspaceSize(
        rawQuantiles, targets, quantileLevels, 2, 2, 1, rearrangedOut, gradRawOut, rowLossOut, &bytes,
        &executor), "GetWorkspaceSize");
    s.Execute(aclnnQuantileHuberMonotonicRearrangeGradFused, bytes, executor);

    // Golden values from the independent NumPy reference in reference/reference.py.
    s.Expect<float>(rearrangedOut, {1, 2, 4, 3}, 1e-5);
    s.Expect<float>(gradRawOut, {0.125F, -0.0625F, -0.125F, 0.0625F}, 1e-5);
    s.Expect<float>(rowLossOut, {0.25F, 0.03125F}, 1e-5);
}
} // namespace

int main() { return opp_smoke::Run(Test); }
