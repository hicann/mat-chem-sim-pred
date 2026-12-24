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
#include "aclnn_hierarchical_forecast_mint_reconcile_fused.h"
#include "../../../common/inc/opp_smoke.h"

namespace {
void Test(opp_smoke::Session& s)
{
    auto* yHat = s.Tensor<float>({1, 2}, {4, 5});
    auto* wInv = s.Tensor<float>({1, 2}, {1, 2});
    auto* sumMat = s.Tensor<float>({2, 1}, {1, 1});
    auto* yRecOut = s.Tensor<float>({1, 2});
    auto* bBottomOut = s.Tensor<float>({1, 1});
    auto* wlsLossOut = s.Tensor<float>({1});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnHierarchicalForecastMintReconcileFusedGetWorkspaceSize(
        yHat, wInv, sumMat, 1, 2, 1, 2, 0.5F, yRecOut, bBottomOut, wlsLossOut, &bytes, &executor),
        "GetWorkspaceSize");
    s.Execute(aclnnHierarchicalForecastMintReconcileFused, bytes, executor);

    // Golden values from the independent NumPy reference in reference/reference.py.
    s.Expect<float>(yRecOut, {4, 4}, 1e-4);
    s.Expect<float>(bBottomOut, {4}, 1e-4);
    s.Expect<float>(wlsLossOut, {2}, 1e-4);
}
} // namespace

int main() { return opp_smoke::Run(Test); }
