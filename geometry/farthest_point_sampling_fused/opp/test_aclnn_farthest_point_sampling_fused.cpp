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
#include "aclnn_farthest_point_sampling_fused.h"
#include "../../../common/inc/opp_smoke.h"

namespace
{
void CheckBatches(opp_smoke::Session& s, int64_t batch, const std::vector<float>& coords,
                  const std::vector<int32_t>& expected)
{
    auto* points = s.Tensor<float>({batch, 4, 3}, coords);
    auto* indices = s.Tensor<int32_t>({batch, 3});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnFarthestPointSamplingFusedGetWorkspaceSize(
                              points, 3, indices, &bytes, &executor),
                          "GetWorkspaceSize");
    s.Execute(aclnnFarthestPointSamplingFused, bytes, executor);
    s.Expect<int32_t>(indices, expected);
}

void Test(opp_smoke::Session& s)
{
    // Batch two: points 1 and 2 tie for farthest from 0; the first wins.
    CheckBatches(s, 2, {0, 0, 0, 1, 0, 0, 4, 0, 0, 2, 0, 0,
                        0, 0, 0, 0, 2, 0, 0, -2, 0, 0, 0, 1}, {0, 2, 3, 0, 1, 2});

    // With 40 blocks, batches 0, 40 and 80 reuse one buffer with three distinct index rows.
    constexpr int32_t batches = 81;
    std::vector<float> coords(batches * 12, 0.0F);
    std::vector<int32_t> expected;
    for (int32_t b = 0; b < batches; ++b) {
        const int32_t farthest = 1 + b % 3;
        const int32_t midpoint = 1 + (b + 1) % 3;
        coords[b * 12 + farthest * 3] = 4.0F;
        coords[b * 12 + midpoint * 3] = 2.0F;
        expected.insert(expected.end(), {0, farthest, midpoint});
    }
    CheckBatches(s, batches, coords, expected);
}
}  // namespace

int main() { return opp_smoke::Run(Test); }
