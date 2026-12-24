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
#include "aclnn_pid_sopdt_batch_rollout_score.h"
#include "../../common/pid_model_opp_smoke.h"

namespace {
void Test(opp_smoke::Session& s)
{
    auto* a1 = s.Tensor<float>({2}, {1, 1.125F});
    auto* a2 = s.Tensor<float>({2}, {-0.25F, -0.25F});
    // Golden: pid/common/pid_sopdt_batch_rollout_reference.py::sopdt_batch_rollout_score.
    pid_smoke::BatchRollout(s, aclnnPidSopdtBatchRolloutScoreGetWorkspaceSize,
                            aclnnPidSopdtBatchRolloutScore, {768, 768}, {
        1.9198653F, 2, 0.25F, 0.125F, 1.5931487F, 0.95179069F, 0.23925781F, 4,
        1.6076717F, 2, 0.25F, 0.125F, 1.4897931F, 0.9645521F, 0.030565143F, 4}, a1, a2);
}
}  // namespace

int main() { return opp_smoke::Run(Test); }
