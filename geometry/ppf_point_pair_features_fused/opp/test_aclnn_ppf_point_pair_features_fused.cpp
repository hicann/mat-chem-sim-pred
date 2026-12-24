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
#include "aclnn_ppf_point_pair_features_fused.h"
#include "../../../common/inc/opp_smoke.h"

namespace
{
void Test(opp_smoke::Session& s)
{
    auto* position = s.Tensor<float>({2, 3}, {0, 0, 0, 2, 0, 0});
    auto* normal = s.Tensor<float>({2, 3}, {1, 0, 0, 0, 1, 0});
    auto* source = s.Tensor<int32_t>({2}, {1, 0});
    auto* target = s.Tensor<int32_t>({2}, {0, 1});
    auto* features = s.Tensor<float>({2, 4});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnPpfPointPairFeaturesFusedGetWorkspaceSize(
                              position, normal, source, target, features, &bytes, &executor),
                          "GetWorkspaceSize");
    s.Execute(aclnnPpfPointPairFeaturesFused, bytes, executor);
    // Reversing the edge changes both offset direction and normal order.
    constexpr float halfPi = 1.570796327F;
    s.Expect<float>(features, {2, 0, halfPi, halfPi, 2, halfPi, 3.141592654F, halfPi}, 1.0e-6);
}
}  // namespace

int main() { return opp_smoke::Run(Test); }
