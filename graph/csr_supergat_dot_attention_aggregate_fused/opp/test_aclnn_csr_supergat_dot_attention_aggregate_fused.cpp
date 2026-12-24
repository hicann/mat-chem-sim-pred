/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_csr_super_gat_dot_attention_aggregate_fused.h"
#include "../../../common/inc/opp_smoke.h"

int main()
{
    return opp_smoke::Run([](opp_smoke::Session& s) {
        auto* rowPtr = s.Tensor<int32_t>({3}, {0, 2, 3});
        auto* sourceIndex = s.Tensor<int32_t>({3}, {0, 1, 0});
        auto* projected = s.Tensor<float>({2, 1, 2}, {1, 1, -2, 1});
        auto* out = s.Tensor<float>({2, 1, 2});
        uint64_t bytes = 0;
        aclOpExecutor* executor = nullptr;
        opp_smoke::Check(aclnnCsrSuperGatDotAttentionAggregateFusedGetWorkspaceSize(
            rowPtr, sourceIndex, projected, 0.5, out, &bytes, &executor),
            "aclnnCsrSuperGatDotAttentionAggregateFusedGetWorkspaceSize");
        s.Execute(aclnnCsrSuperGatDotAttentionAggregateFused, bytes, executor);
        // Row 0: scaled, activated dot products [2, -0.5] / sqrt(2).
        const float p = 1.0F / (1.0F + std::exp(2.5F / std::sqrt(2.0F)));
        s.Expect<float>(out, {1 - 3 * p, 1, 1, 1}, 1e-5);
    });
}
