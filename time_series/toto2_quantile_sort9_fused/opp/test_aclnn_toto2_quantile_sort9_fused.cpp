/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_toto2_quantile_sort9_fused.h"
#include "../../../common/inc/opp_smoke.h"

static void Test(opp_smoke::Session& s)
{
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    auto* input = s.Tensor<float>({9, 2}, {8, -1, 7, 2, 6, 3, 5, -4, 4, 2, 3, 0, 2, -3, 1, 1, 0, -2});
    auto* output = s.Tensor<float>({9, 2});
    opp_smoke::Check(aclnnToto2QuantileSort9FusedGetWorkspaceSize(input, 2, output, &bytes, &executor),
                     "aclnnToto2QuantileSort9FusedGetWorkspaceSize");
    s.Execute(aclnnToto2QuantileSort9Fused, bytes, executor);
    s.Expect<float>(output, {0, -4, 1, -3, 2, -2, 3, -1, 4, 0, 5, 1, 6, 2, 7, 2, 8, 3});
}

int main()
{
    return opp_smoke::Run(Test);
}
