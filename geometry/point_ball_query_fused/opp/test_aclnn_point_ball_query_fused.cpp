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
#include "aclnn_point_ball_query_fused.h"
#include "../../../common/inc/opp_smoke.h"

namespace
{
void Test(opp_smoke::Session& s)
{
    auto* points = s.Tensor<float>({1, 4, 3}, {0, 0, 0, 0.5F, 0, 0, 1, 0, 0, 3, 0, 0});
    auto* queries = s.Tensor<float>({1, 3, 3}, {0.5F, 0, 0, 3, 0, 0, 5, 0, 0});
    auto* indices = s.Tensor<int32_t>({1, 3, 2});
    auto* counts = s.Tensor<int32_t>({1, 3});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnPointBallQueryFusedGetWorkspaceSize(
                              points, queries, 2, 0.5F, indices, counts, &bytes, &executor),
                          "GetWorkspaceSize");
    s.Execute(aclnnPointBallQueryFused, bytes, executor);
    // Inclusive radius, capped selection in source order, and -1 padding.
    s.Expect<int32_t>(indices, {0, 1, 3, -1, -1, -1});
    s.Expect<int32_t>(counts, {2, 1, 0});
}
}  // namespace

int main() { return opp_smoke::Run(Test); }
