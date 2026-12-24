/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "acl/acl.h"
#include "aclnn_pid_windowed_residual_diagnostics.h"
#include "../../../common/inc/opp_smoke.h"

namespace {
void Test(opp_smoke::Session& s)
{
    auto* actual = s.Tensor<float>({1, 6}, {0, 2, 0, 2, 3, 4});
    auto* predicted = s.Tensor<float>({1, 6}, {1, 1, 1, 1, 2, 2});
    auto* metrics = s.Tensor<float>({1, 2, 8});
    auto* autocorr = s.Tensor<float>({1, 2, 2});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnPidWindowedResidualDiagnosticsGetWorkspaceSize(
        actual, predicted, 1, 6, 4, 2, 2, metrics, autocorr, &bytes, &executor), "GetWorkspaceSize");
    s.Execute(aclnnPidWindowedResidualDiagnostics, bytes, executor);
    // Golden: pid/common/pid_windowed_residual_diagnostics_reference.py::windowed_residual_diagnostics.
    s.Expect<float>(metrics, {
        0, 1.1547005F, 1, 1, 1, 0, 3, 7.5F, 0.75F, 1.2583058F, 1.25F, 1.3228756F, 2, 10.557288F, 0.71428573F,
        0.0096952915F}, 2e-4);
    s.Expect<float>(autocorr, {
        -0.75F, 0.5F, -0.013157895F, -0.02631579F}, 2e-4);
}
}  // namespace

int main() { return opp_smoke::Run(Test); }
