/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_csr_film_modulated_mean_fused.h"
#include "../../../common/inc/opp_smoke.h"

int main()
{
    return opp_smoke::Run([](opp_smoke::Session& s) {
        auto* rowPtr = s.Tensor<int32_t>({3}, {0, 1, 2});
        auto* sourceIndex = s.Tensor<int32_t>({2}, {1, 0});
        auto* projected = s.Tensor<float>({2, 2}, {1, 2, 3, 4});
        auto* beta = s.Tensor<float>({2, 2}, {1, -5, -3, 1});
        auto* gamma = s.Tensor<float>({2, 2}, {2, 2, 2, 2});
        auto* out = s.Tensor<float>({2, 2});
        uint64_t bytes = 0;
        aclOpExecutor* executor = nullptr;
        opp_smoke::Check(aclnnCsrFilmModulatedMeanFusedGetWorkspaceSize(
            rowPtr, sourceIndex, projected, beta, gamma, true, out, &bytes, &executor),
            "aclnnCsrFilmModulatedMeanFusedGetWorkspaceSize");
        s.Execute(aclnnCsrFilmModulatedMeanFused, bytes, executor);
        s.Expect<float>(out, {7, 3, 0, 5}, 1e-5);
    });
}
