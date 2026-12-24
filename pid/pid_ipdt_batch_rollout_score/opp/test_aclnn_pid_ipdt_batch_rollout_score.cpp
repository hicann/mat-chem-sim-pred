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
#include "aclnn_pid_ipdt_batch_rollout_score.h"
#include "../../common/pid_model_opp_smoke.h"

namespace {
void Test(opp_smoke::Session& s)
{
    // Golden: pid/common/pid_ipdt_batch_rollout_reference.py::ipdt_batch_rollout_score.
    pid_smoke::BatchRollout(s, aclnnPidIpdtBatchRolloutScoreGetWorkspaceSize,
                            aclnnPidIpdtBatchRolloutScore, {1, 768}, {
        1.5677676F, 1, 0.125F, 0.125F, 1.3640443F, 0.91689682F, 0.12185687F, 4,
        1.8497468F, 2, 0.25F, 0.125F, 1.5050354F, 0.83115053F, 0.25872803F, 4});
}
}  // namespace

int main() { return opp_smoke::Run(Test); }
