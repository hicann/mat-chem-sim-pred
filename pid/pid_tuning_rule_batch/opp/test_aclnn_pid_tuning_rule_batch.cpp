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
#include "aclnn_pid_tuning_rule_batch.h"
#include "../../../common/inc/opp_smoke.h"

namespace {
void Test(opp_smoke::Session& s)
{
    auto* process_gain = s.Tensor<float>({1}, {2});
    auto* time_constant = s.Tensor<float>({1}, {4});
    auto* dead_time = s.Tensor<float>({1}, {1});
    auto* lambda_value = s.Tensor<float>({1}, {2});
    auto* pid_params = s.Tensor<float>({1, 3, 3});
    auto* diagnostics = s.Tensor<float>({1, 3, 4});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnPidTuningRuleBatchGetWorkspaceSize(
        process_gain, time_constant, dead_time, lambda_value, 1, pid_params, diagnostics, &bytes, &executor), "GetWorkspaceSize");
    s.Execute(aclnnPidTuningRuleBatch, bytes, executor);
    // Golden: pid/common/pid_tuning_rule_batch_reference.py::tuning_rule_batch.
    s.Expect<float>(pid_params, {
        2.4000001F, 1.2F, 1.2F, 0.89999998F, 0.19999999F, 0.40000001F, 2.7916667F, 1.25F, 0.97101456F}, 2e-4);
    s.Expect<float>(diagnostics, {
        1, 0.25F, 7.5000005F, 2, 1, 0.25F, 1.8F, 2, 1, 0.25F, 8.034421F, 2}, 2e-4);
}
}  // namespace

int main() { return opp_smoke::Run(Test); }
