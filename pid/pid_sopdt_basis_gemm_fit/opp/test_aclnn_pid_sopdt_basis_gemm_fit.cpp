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
#include "aclnn_pid_sopdt_basis_gemm_fit.h"
#include "../../common/pid_model_opp_smoke.h"

namespace {
void Test(opp_smoke::Session& s)
{
    pid_smoke::BasisGemmFit(s, aclnnPidSopdtBasisGemmFitGetWorkspaceSize, aclnnPidSopdtBasisGemmFit);
}
}  // namespace

int main() { return opp_smoke::Run(Test); }
