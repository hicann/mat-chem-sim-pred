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
#include "aclnn_pid_control_performance_metrics.h"
#include "../../../common/inc/opp_smoke.h"

namespace {
void Test(opp_smoke::Session& s)
{
    auto* pv = s.Tensor<float>({2, 4}, {0, 2, 0, 2, 3, 1, 2, 4});
    auto* sp = s.Tensor<float>({2, 4}, {1, 1, 1, 1, 2, 2, 2, 2});
    auto* lsl = s.Tensor<float>({2}, {-1, 1});
    auto* usl = s.Tensor<float>({2}, {3, 3});
    auto* mv_variance = s.Tensor<float>({2}, {0.5F, 0.25F});
    auto* metrics = s.Tensor<float>({2, 20});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnPidControlPerformanceMetricsGetWorkspaceSize(
        pv, sp, lsl, usl, mv_variance, 2, 4, 0.5F, 0.2F, metrics, &bytes, &executor), "GetWorkspaceSize");
    s.Execute(aclnnPidControlPerformanceMetrics, bytes, executor);
    // Golden: pid/common/pid_control_performance_reference.py::control_performance_metrics.
    s.Expect<float>(metrics, {
        1, 1.1547005F, 1, 0.57735026F, 0.57735026F, 0.66666669F, 0.66666669F, 0.5F, 2, 2, 1.5F, 1, 1, 1, 0, 0,
        0.25F, 0.25F, 2, 1, 2.5F, 1.2909944F, 1.118034F, 0.25819889F, 0.12909944F, 0.29814237F,
        0.14907119F, 0.2F, 2, 3, 1.75F, 1, 1.2247449F, 2, 0.25F, 1, 1, 0.5F, 2, 2}, 2e-4);
}
}  // namespace

int main() { return opp_smoke::Run(Test); }
