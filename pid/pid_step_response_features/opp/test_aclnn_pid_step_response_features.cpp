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
#include "aclnn_pid_step_response_features.h"
#include "../../../common/inc/opp_smoke.h"

namespace {
void Test(opp_smoke::Session& s)
{
    auto* pv_candidates = s.Tensor<float>({1, 2, 4}, {0, 1, 3, 2, 0, 1, 2, 2});
    auto* sp = s.Tensor<float>({1, 4}, {2, 2, 2, 2});
    auto* features = s.Tensor<float>({1, 2, 12});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnPidStepResponseFeaturesGetWorkspaceSize(
        pv_candidates, sp, 1, 2, 4, 0.5F, 0.02F, features, &bytes, &executor), "GetWorkspaceSize");
    s.Execute(aclnnPidStepResponseFeatures, bytes, executor);
    // Golden: pid/common/pid_step_response_features_reference.py::step_response_features.
    s.Expect<float>(features, {
        0, 2, 0, 3, 0, 0.5F, 1, 0.5F, 1, 1.5F, 2, 3, 0, 2, 0, 2, 0, 0, 1, 0.5F, 1, 1, 1.5F, 2.5F}, 2e-4);
}
}  // namespace

int main() { return opp_smoke::Run(Test); }
