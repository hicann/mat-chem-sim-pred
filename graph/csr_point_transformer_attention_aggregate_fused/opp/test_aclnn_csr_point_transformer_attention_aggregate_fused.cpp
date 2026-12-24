/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_csr_point_transformer_attention_aggregate_fused.h"
#include "../../../common/inc/opp_smoke.h"

int main()
{
    return opp_smoke::Run([](opp_smoke::Session& s) {
        auto* rowPtr = s.Tensor<int32_t>({3}, {0, 2, 3});
        auto* sourceIndex = s.Tensor<int32_t>({3}, {0, 1, 0});
        auto* alphaSource = s.Tensor<float>({2, 2}, {1, 2, 3, 4});
        auto* alphaTarget = s.Tensor<float>({2, 2}, {1, -5, -3, 1});
        auto* value = s.Tensor<float>({2, 2}, {1, 2, 3, 4});
        auto* delta = s.Tensor<float>({3, 2}, {1, -2, 2, 1, 3, -4});
        auto* out = s.Tensor<float>({2, 2});
        uint64_t bytes = 0;
        aclOpExecutor* executor = nullptr;
        auto query = [&](int64_t maxSegment) {
            bytes = 0;
            executor = nullptr;
            return aclnnCsrPointTransformerAttentionAggregateFusedGetWorkspaceSize(
                rowPtr, sourceIndex, alphaSource, alphaTarget, value, delta, maxSegment, out, &bytes, &executor);
        };
        if (query(513) == ACL_SUCCESS || query(0) == ACL_SUCCESS || query(1) == ACL_SUCCESS) {
            throw std::runtime_error("invalid Point Transformer segment bound accepted");
        }
        opp_smoke::Check(query(2), "aclnnCsrPointTransformerAttentionAggregateFusedGetWorkspaceSize");
        s.Execute(aclnnCsrPointTransformerAttentionAggregateFused, bytes, executor);
        // Row 0: score differences [-1, 1], messages [2, 0] and [5, 5].
        const float p = 1.0F / (1.0F + std::exp(1.0F));
        s.Expect<float>(out, {2 + 3 * p, 5 * (1 - p), 4, -2}, 1e-5);
    });
}
