/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_csr_gcn2_residual_propagate_fused.h"
#include "../../../common/inc/opp_smoke.h"

int main()
{
    return opp_smoke::Run([](opp_smoke::Session& s) {
        auto* rowPtr = s.Tensor<int32_t>({3}, {0, 1, 2});
        auto* sourceIndex = s.Tensor<int32_t>({2}, {1, 0});
        auto* edgeWeight = s.Tensor<float>({2}, {1, 1});
        auto* current = s.Tensor<float>({2, 2}, {1, 2, 3, 4});
        auto* initial = s.Tensor<float>({2, 2}, {1, -5, -3, 1});
        auto* out = s.Tensor<float>({2, 2});
        uint64_t bytes = 0;
        aclOpExecutor* executor = nullptr;
        opp_smoke::Check(aclnnCsrGcn2ResidualPropagateFusedGetWorkspaceSize(
            rowPtr, sourceIndex, edgeWeight, current, initial, 0.25, out, &bytes, &executor),
            "aclnnCsrGcn2ResidualPropagateFusedGetWorkspaceSize");
        s.Execute(aclnnCsrGcn2ResidualPropagateFused, bytes, executor);
        s.Expect<float>(out, {2.5F, 1.75F, 0, 1.75F}, 1e-5);
    });
}
