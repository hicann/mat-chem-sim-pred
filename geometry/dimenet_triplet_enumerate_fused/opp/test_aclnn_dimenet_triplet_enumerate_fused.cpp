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
#include "aclnn_dime_net_triplet_enumerate_fused.h"
#include "../../../common/inc/opp_smoke.h"

namespace
{
void Test(opp_smoke::Session& s)
{
    auto* rows = s.Tensor<int32_t>({4}, {0, 0, 2, 3});
    auto* sources = s.Tensor<int32_t>({3}, {0, 2, 1});
    auto* i = s.Tensor<int32_t>({1});
    auto* j = s.Tensor<int32_t>({1});
    auto* k = s.Tensor<int32_t>({1});
    auto* kj = s.Tensor<int32_t>({1});
    auto* ji = s.Tensor<int32_t>({1});
    auto* counts = s.Tensor<int32_t>({2});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnDimeNetTripletEnumerateFusedGetWorkspaceSize(
                              rows, sources, 1, i, j, k, kj, ji, counts, &bytes, &executor),
                          "GetWorkspaceSize");
    s.Execute(aclnnDimeNetTripletEnumerateFused, bytes, executor);
    // Only 0 -> 1 -> 2 survives removal of immediate backtracking.
    s.Expect<int32_t>(counts, {1, 0});
    s.Expect<int32_t>(i, {2});
    s.Expect<int32_t>(j, {1});
    s.Expect<int32_t>(k, {0});
    s.Expect<int32_t>(kj, {0});
    s.Expect<int32_t>(ji, {2});
}
}  // namespace

int main() { return opp_smoke::Run(Test); }
