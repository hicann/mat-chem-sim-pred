/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_sort_aggregation_topk_fused.h"
#include "../../../common/inc/opp_smoke.h"

int main()
{
    return opp_smoke::Run([](opp_smoke::Session& s) {
        auto* graphPtr = s.Tensor<int32_t>({6}, {0, 0, 3, 3, 4, 4});
        auto* features = s.Tensor<float>({4, 2}, {1, 2, 3, 4, 2, 3, 6, 5});
        auto* out = s.Tensor<float>({5, 4});
        uint64_t bytes = 0;
        aclOpExecutor* executor = nullptr;
        opp_smoke::Check(aclnnSortAggregationTopkFusedGetWorkspaceSize(
            graphPtr, features, 2, out, &bytes, &executor),
            "aclnnSortAggregationTopkFusedGetWorkspaceSize");
        s.Execute(aclnnSortAggregationTopkFused, bytes, executor);
        s.Expect<float>(out, {0, 0, 0, 0, 3, 4, 2, 3, 0, 0, 0, 0, 6, 5, 0, 0, 0, 0, 0, 0}, 1e-5);
    });
}
