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
#include "aclnn_pid_fopdt_batch_rollout_score.h"
#include "../../common/pid_model_opp_smoke.h"

namespace {
void Test(opp_smoke::Session& s)
{
    auto* a = s.Tensor<float>({2}, {0.75F, 0.875F});
    // Golden: pid/common/pid_fopdt_batch_rollout_reference.py::fopdt_batch_rollout_score.
    pid_smoke::BatchRollout(s, aclnnPidFopdtBatchRolloutScoreGetWorkspaceSize,
                            aclnnPidFopdtBatchRolloutScore, {768, 768}, {
        1.3414F, 2, 0.25F, 0.125F, 1.2546058F, 0.74153435F, 0, 4,
        1.7705692F, 2, 0.25F, 0.125F, 1.6827047F, 1.0068412F, 0, 4}, a);
}
}  // namespace

int main() { return opp_smoke::Run(Test); }
