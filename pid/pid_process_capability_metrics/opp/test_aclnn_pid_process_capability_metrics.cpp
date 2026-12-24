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
#include "aclnn_pid_process_capability_metrics.h"
#include "../../../common/inc/opp_smoke.h"

namespace {
void Test(opp_smoke::Session& s)
{
    auto* values = s.Tensor<float>({2, 4}, {0, 2, 0, 2, 3, 1, 2, 4});
    auto* lsl = s.Tensor<float>({2}, {-1, 1});
    auto* usl = s.Tensor<float>({2}, {3, 3});
    auto* metrics = s.Tensor<float>({2, 13});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnPidProcessCapabilityMetricsGetWorkspaceSize(
        values, lsl, usl, 2, 4, metrics, &bytes, &executor), "GetWorkspaceSize");
    s.Execute(aclnnPidProcessCapabilityMetrics, bytes, executor);
    // Golden: pid/common/pid_process_capability_reference.py::capability_metrics.
    s.Expect<float>(metrics, {
        1, 1.1547005F, 1, 0.57735026F, 0.57735026F, 0.57735026F, 0.57735026F, 0.66666669F, 0.66666669F, 0, 0, 0,
        2, 2.5F, 1.2909944F, 1.118034F, 0.25819889F, 0.12909944F, 0.38729835F, 0.12909944F, 0.29814237F,
        0.14907119F, 0.25F, 1, 1, 4}, 2e-4);
}
}  // namespace

int main() { return opp_smoke::Run(Test); }
