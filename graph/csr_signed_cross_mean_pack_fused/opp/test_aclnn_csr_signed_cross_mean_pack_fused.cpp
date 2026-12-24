/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_csr_signed_cross_mean_pack_fused.h"
#include "../../../common/inc/opp_smoke.h"

int main()
{
    return opp_smoke::Run([](opp_smoke::Session& s) {
        auto* positiveRowPtr = s.Tensor<int32_t>({3}, {0, 1, 2});
        auto* positiveSourceIndex = s.Tensor<int32_t>({2}, {1, 0});
        auto* negativeRowPtr = s.Tensor<int32_t>({3}, {0, 1, 2});
        auto* negativeSourceIndex = s.Tensor<int32_t>({2}, {0, 1});
        auto* features = s.Tensor<float>({2, 16}, {1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2,
            3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4});
        auto* positiveInverseDegree = s.Tensor<float>({2}, {1, 1});
        auto* negativeInverseDegree = s.Tensor<float>({2}, {1, 1});
        auto* out = s.Tensor<float>({2, 32});
        uint64_t bytes = 0;
        aclOpExecutor* executor = nullptr;
        opp_smoke::Check(aclnnCsrSignedCrossMeanPackFusedGetWorkspaceSize(
            positiveRowPtr, positiveSourceIndex, negativeRowPtr, negativeSourceIndex, features,
            positiveInverseDegree, negativeInverseDegree, out, &bytes, &executor),
            "aclnnCsrSignedCrossMeanPackFusedGetWorkspaceSize");
        s.Execute(aclnnCsrSignedCrossMeanPackFused, bytes, executor);
        s.Expect<float>(out, {3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2,
            4, 4, 4, 4, 4, 4, 4, 4, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 4, 4, 4, 4, 4, 4, 4, 4,
            2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3}, 1e-5);
    });
}
