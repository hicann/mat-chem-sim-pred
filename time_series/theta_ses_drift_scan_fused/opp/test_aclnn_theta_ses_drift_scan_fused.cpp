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
#include "aclnn_theta_ses_drift_scan_fused.h"
#include "../../../common/inc/opp_smoke.h"

namespace {
void Test(opp_smoke::Session& s)
{
    auto* ySeq = s.Tensor<float>({3, 1}, {4, 5, 8});
    auto* lInit = s.Tensor<float>({1}, {1});
    auto* alpha = s.Tensor<float>({1}, {0.5F});
    auto* driftSlope = s.Tensor<float>({1}, {2});
    auto* fittedOut = s.Tensor<float>({3, 1});
    auto* forecastOut = s.Tensor<float>({2, 1});
    auto* mseOut = s.Tensor<float>({1});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnThetaSesDriftScanFusedGetWorkspaceSize(
        ySeq, lInit, alpha, driftSlope, 3, 1, 2, 0.5F, 0.75F, fittedOut, forecastOut, mseOut, &bytes,
        &executor), "GetWorkspaceSize");
    s.Execute(aclnnThetaSesDriftScanFused, bytes, executor);

    // Golden values from the independent NumPy reference in reference/reference.py.
    s.Expect<float>(fittedOut, {1, 2.5F, 3.75F}, 1e-5);
    s.Expect<float>(forecastOut, {6.625F, 7}, 1e-5);
    s.Expect<float>(mseOut, {11.104167F}, 1e-5);
}
} // namespace

int main() { return opp_smoke::Run(Test); }
