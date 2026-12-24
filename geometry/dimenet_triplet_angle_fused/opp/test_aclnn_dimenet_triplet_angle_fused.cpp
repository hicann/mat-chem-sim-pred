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
#include "aclnn_dime_net_triplet_angle_fused.h"
#include "../../../common/inc/opp_smoke.h"

namespace
{
void Test(opp_smoke::Session& s)
{
    auto* position = s.Tensor<float>({5, 3}, {0, 0, 0, 1, 0, 0, 1, 1, 0, 2, 0, 0, -1, 0, 0});
    auto* i = s.Tensor<int32_t>({3}, {0, 0, 0});
    auto* j = s.Tensor<int32_t>({3}, {1, 1, 1});
    auto* k = s.Tensor<int32_t>({3}, {2, 3, 4});
    auto* angle = s.Tensor<float>({3});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnDimeNetTripletAngleFusedGetWorkspaceSize(
                              position, i, j, k, angle, &bytes, &executor),
                          "GetWorkspaceSize");
    s.Execute(aclnnDimeNetTripletAngleFused, bytes, executor);
    // Orthogonal, parallel and antiparallel directed displacements.
    s.Expect<float>(angle, {1.570796327F, 0.0F, 3.141592654F}, 1.0e-6);
}
}  // namespace

int main() { return opp_smoke::Run(Test); }
