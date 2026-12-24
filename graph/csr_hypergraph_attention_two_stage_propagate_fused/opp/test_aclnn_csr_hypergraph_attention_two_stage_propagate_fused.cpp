/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_csr_hypergraph_attention_two_stage_propagate_fused.h"
#include "../../../common/inc/opp_smoke.h"

int main()
{
    return opp_smoke::Run([](opp_smoke::Session& s) {
        auto* edgeRowPtr = s.Tensor<int32_t>({2}, {0, 2});
        auto* nodeIndex = s.Tensor<int32_t>({2}, {0, 1});
        auto* edgeScale = s.Tensor<float>({1}, {1});
        auto* nodeRowPtr = s.Tensor<int32_t>({3}, {0, 1, 2});
        auto* edgeIndex = s.Tensor<int32_t>({2}, {0, 0});
        auto* incidencePosition = s.Tensor<int32_t>({2}, {0, 1});
        auto* nodeScale = s.Tensor<float>({2}, {1, 2});
        auto* features = s.Tensor<float>({2, 1, 2}, {1, 2, 3, 4});
        auto* attentionLogits = s.Tensor<float>({2, 1}, {-2, 1});
        auto* out = s.Tensor<float>({2, 1, 2});
        uint64_t bytes = 0;
        aclOpExecutor* executor = nullptr;
        auto query = [&](int64_t edgeSize, int64_t nodeDegree) {
            bytes = 0;
            executor = nullptr;
            return aclnnCsrHypergraphAttentionTwoStagePropagateFusedGetWorkspaceSize(
                edgeRowPtr, nodeIndex, edgeScale, nodeRowPtr, edgeIndex, incidencePosition, nodeScale, features,
                attentionLogits, 0.5, edgeSize, nodeDegree, out, &bytes, &executor);
        };
        if (query(513, 1) == ACL_SUCCESS || query(2, 513) == ACL_SUCCESS || query(1, 1) == ACL_SUCCESS) {
            throw std::runtime_error("invalid hypergraph segment bounds accepted");
        }
        opp_smoke::Check(query(2, 1), "aclnnCsrHypergraphAttentionTwoStagePropagateFusedGetWorkspaceSize");
        s.Execute(aclnnCsrHypergraphAttentionTwoStagePropagateFused, bytes, executor);
        // Softmax([-1, 1]) weights are applied in both propagation stages.
        const float p = 1.0F / (1.0F + std::exp(-2.0F));
        const float x = 1 + 2 * p, y = 2 + 2 * p;
        s.Expect<float>(out, {(1 - p) * x, (1 - p) * y, 2 * p * x, 2 * p * y}, 1e-5);
    });
}
