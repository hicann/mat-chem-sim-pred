/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_csr_transformer_dot_attention_aggregate_fused.h"
#include "../../../common/inc/opp_smoke.h"

int main()
{
    return opp_smoke::Run([](opp_smoke::Session& s) {
        auto* rowPtr = s.Tensor<int32_t>({3}, {0, 2, 3});
        auto* sourceIndex = s.Tensor<int32_t>({3}, {0, 1, 0});
        auto* query = s.Tensor<float>({2, 1, 2}, {1, 2, 3, 4});
        auto* key = s.Tensor<float>({2, 1, 2}, {-1, 0, -1, 1});
        auto* value = s.Tensor<float>({2, 1, 2}, {1, 2, 3, 4});
        auto* out = s.Tensor<float>({2, 1, 2});
        uint64_t bytes = 0;
        aclOpExecutor* executor = nullptr;
        opp_smoke::Check(aclnnCsrTransformerDotAttentionAggregateFusedGetWorkspaceSize(
            rowPtr, sourceIndex, query, key, value, out, &bytes, &executor),
            "aclnnCsrTransformerDotAttentionAggregateFusedGetWorkspaceSize");
        s.Execute(aclnnCsrTransformerDotAttentionAggregateFused, bytes, executor);
        // Row 0: query-key scores [-1, 1] / sqrt(2).
        const float p = 1.0F / (1.0F + std::exp(-std::sqrt(2.0F)));
        s.Expect<float>(out, {1 + 2 * p, 2 + 2 * p, 1, 2}, 1e-5);
    });
}
