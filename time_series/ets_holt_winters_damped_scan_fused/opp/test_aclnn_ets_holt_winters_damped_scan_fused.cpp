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
#include "aclnn_ets_holt_winters_damped_scan_fused.h"
#include "../../../common/inc/opp_smoke.h"

namespace {
void Test(opp_smoke::Session& s)
{
    auto* seriesY = s.Tensor<float>({3, 1}, {4, 5, 7});
    auto* initLevel = s.Tensor<float>({1}, {1});
    auto* initTrend = s.Tensor<float>({1}, {2});
    auto* initSeason = s.Tensor<float>({2, 1}, {1, -1});
    auto* alphaParam = s.Tensor<float>({1}, {0.5F});
    auto* betaParam = s.Tensor<float>({1}, {0.25F});
    auto* gammaParam = s.Tensor<float>({1}, {0.125F});
    auto* phiParam = s.Tensor<float>({1}, {0.5F});
    auto* fittedOut = s.Tensor<float>({3, 1});
    auto* forecastOut = s.Tensor<float>({2, 1});
    auto* sseOut = s.Tensor<float>({1});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnEtsHoltWintersDampedScanFusedGetWorkspaceSize(
        seriesY, initLevel, initTrend, initSeason, alphaParam, betaParam, gammaParam, phiParam, 3, 1, 2, 2,
        fittedOut, forecastOut, sseOut, &bytes, &executor), "GetWorkspaceSize");
    s.Execute(aclnnEtsHoltWintersDampedScanFused, bytes, executor);

    // Golden values from the independent NumPy reference in reference/reference.py.
    s.Expect<float>(fittedOut, {3, 2.125F, 6.359375F}, 1e-5);
    s.Expect<float>(forecastOut, {5.33007812F, 7.38378906F}, 1e-5);
    s.Expect<float>(sseOut, {3.2253418F}, 1e-5);
}
} // namespace

int main() { return opp_smoke::Run(Test); }
