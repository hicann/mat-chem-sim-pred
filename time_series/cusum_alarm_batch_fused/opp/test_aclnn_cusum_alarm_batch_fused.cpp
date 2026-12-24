/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_cusum_alarm_batch_fused.h"
#include "../../../common/inc/opp_smoke.h"

static void Test(opp_smoke::Session& s)
{
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    auto* x = s.Tensor<float>({2, 4}, {1, 2, -2, 1, 2, 0, -1, 3});
    auto* mu = s.Tensor<float>({2}, {0, 1});
    auto* drift = s.Tensor<float>({2}, {0, 0.5F});
    auto* threshold = s.Tensor<float>({2}, {2, 1});
    auto* pos = s.Tensor<float>({2, 4});
    auto* neg = s.Tensor<float>({2, 4});
    auto* alarms = s.Tensor<float>({2, 4});
    opp_smoke::Check(aclnnCusumAlarmBatchFusedGetWorkspaceSize(
        x, mu, drift, threshold, 2, 4, 1, pos, neg, alarms, &bytes, &executor),
        "aclnnCusumAlarmBatchFusedGetWorkspaceSize");
    s.Execute(aclnnCusumAlarmBatchFused, bytes, executor);
    // A threshold tie is not an alarm; reset only after recording the triggering step.
    s.Expect<float>(pos, {1, 3, 0, 1, 0.5F, 0, 0, 1.5F});
    s.Expect<float>(neg, {0, 0, 2, 1, 0, 0.5F, 2, 0});
    s.Expect<float>(alarms, {0, 1, 0, 0, 0, 0, 1, 1});
}

int main()
{
    return opp_smoke::Run(Test);
}
